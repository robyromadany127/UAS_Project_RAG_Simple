package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"sort"
	"strings"
	"time"
)

// cosineSimilarity computes cosine similarity between two equal-length vectors.
func cosineSimilarity(a, b []float64) float64 {
	if len(a) == 0 || len(a) != len(b) {
		return 0
	}
	var dot, normA, normB float64
	for i := range a {
		dot += a[i] * b[i]
		normA += a[i] * a[i]
		normB += b[i] * b[i]
	}
	if normA == 0 || normB == 0 {
		return 0
	}
	return dot / (math.Sqrt(normA) * math.Sqrt(normB))
}

// fuseSemanticCandidates combines lexical candidates with dense embedding similarities via RRF.
func fuseSemanticCandidates(candidates []SearchResult, queryVec []float64, docVecs [][]float64, topK int) []SearchResult {
	type rankedItem struct {
		doc SearchResult
		rrf float64
	}

	semScores := make([]float64, len(candidates))
	semOrder := make([]int, len(candidates))
	for i := range candidates {
		if i < len(docVecs) {
			s := cosineSimilarity(queryVec, docVecs[i])
			if s < 0 {
				s = 0
			}
			semScores[i] = s
		}
		semOrder[i] = i
	}

	sort.Slice(semOrder, func(a, b int) bool {
		return semScores[semOrder[a]] > semScores[semOrder[b]]
	})
	semRank := make([]int, len(candidates))
	for r, idx := range semOrder {
		semRank[idx] = r + 1
	}

	const rrfK = 60.0
	items := make([]rankedItem, 0, len(candidates))
	for i, c := range candidates {
		lexRank := i + 1
		semPct := round2(semScores[i] * 100.0)
		c.SemanticScore = semPct
		c.Score = round2(0.45*c.Score + 0.55*semPct)
		rrf := (1.0 / (rrfK + float64(lexRank))) + (1.0 / (rrfK + float64(semRank[i])))
		items = append(items, rankedItem{doc: c, rrf: rrf})
	}

	sort.Slice(items, func(a, b int) bool {
		if items[a].rrf != items[b].rrf {
			return items[a].rrf > items[b].rrf
		}
		return items[a].doc.Score > items[b].doc.Score
	})

	limit := topK
	if limit > len(items) {
		limit = len(items)
	}
	out := make([]SearchResult, 0, limit)
	for i := 0; i < limit; i++ {
		doc := items[i].doc
		doc.Rank = i + 1
		out = append(out, doc)
	}
	return out
}

// SemanticRerank calls Ollama /api/embed on the query + candidate docs and reranks via RRF.
func SemanticRerank(
	ctx context.Context,
	client *http.Client,
	ollamaURL string,
	embedModel string,
	query string,
	candidates []SearchResult,
	topK int,
) ([]SearchResult, bool, float64, error) {
	t0 := time.Now()
	if len(candidates) == 0 || strings.TrimSpace(embedModel) == "" {
		return trimTopK(candidates, topK), false, 0, nil
	}

	inputs := make([]string, 0, len(candidates)+1)
	inputs = append(inputs, query)
	for _, c := range candidates {
		inputs = append(inputs, c.Text)
	}

	reqBody, _ := json.Marshal(map[string]any{
		"model": embedModel,
		"input": inputs,
	})

	rerankCtx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()

	req, err := http.NewRequestWithContext(
		rerankCtx,
		http.MethodPost,
		strings.TrimRight(ollamaURL, "/")+"/api/embed",
		bytes.NewReader(reqBody),
	)
	if err != nil {
		return trimTopK(candidates, topK), false, roundMS(time.Since(t0)), err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := client.Do(req)
	if err != nil {
		return trimTopK(candidates, topK), false, roundMS(time.Since(t0)), err
	}
	defer resp.Body.Close()

	body, _ := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if resp.StatusCode >= 400 {
		return trimTopK(candidates, topK), false, roundMS(time.Since(t0)), fmt.Errorf("HTTP %d: %s", resp.StatusCode, string(body))
	}

	var parsed struct {
		Embeddings [][]float64 `json:"embeddings"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		return trimTopK(candidates, topK), false, roundMS(time.Since(t0)), err
	}
	if len(parsed.Embeddings) != len(inputs) {
		return trimTopK(candidates, topK), false, roundMS(time.Since(t0)), fmt.Errorf("jumlah embedding tidak cocok (%d != %d)", len(parsed.Embeddings), len(inputs))
	}

	reranked := fuseSemanticCandidates(candidates, parsed.Embeddings[0], parsed.Embeddings[1:], topK)
	return reranked, true, roundMS(time.Since(t0)), nil
}

func trimTopK(docs []SearchResult, topK int) []SearchResult {
	if topK <= 0 || len(docs) <= topK {
		out := make([]SearchResult, len(docs))
		copy(out, docs)
		for i := range out {
			out[i].Rank = i + 1
		}
		return out
	}
	out := make([]SearchResult, topK)
	copy(out, docs[:topK])
	for i := range out {
		out[i].Rank = i + 1
	}
	return out
}

func round2(v float64) float64 {
	return float64(int(v*100+0.5)) / 100
}
