package main

import (
	"context"
	"regexp"
	"strings"
	"time"
)

type EvalCase struct {
	Query            string   `json:"query"`
	ExpectedKeywords []string `json:"expected_keywords"`
}

type EvalRequest struct {
	Cases         []EvalCase `json:"cases"`
	TopK          int        `json:"top_k"`
	CompareOllama bool       `json:"compare_ollama"`
}

type EvalCaseResult struct {
	Query           string  `json:"query"`
	Hit             bool    `json:"hit"`
	ReciprocalRank  float64 `json:"reciprocal_rank"`
	TopScore        float64 `json:"top_score"`
	TopDocSnippet   string  `json:"top_doc_snippet"`
	CitedCorrectly  bool    `json:"cited_correctly"`
	RetrievalMS     float64 `json:"retrieval_ms"`
	ExtractiveMS    float64 `json:"extractive_ms"`
	OllamaMS        float64 `json:"ollama_ms,omitempty"`
	OllamaCited     *bool   `json:"ollama_cited,omitempty"`
	OllamaSnippet   string  `json:"ollama_snippet,omitempty"`
}

type EvalReport struct {
	TotalCases        int              `json:"total_cases"`
	TopK              int              `json:"top_k"`
	ContextHitRatePct float64          `json:"context_hit_rate_pct"`
	MRR               float64          `json:"mrr"`
	CitationRatePct   float64          `json:"citation_rate_pct"`
	AvgRetrievalMS    float64          `json:"avg_retrieval_ms"`
	AvgExtractiveMS   float64          `json:"avg_extractive_ms"`
	AvgOllamaMS       float64          `json:"avg_ollama_ms,omitempty"`
	SemanticRerank    bool             `json:"semantic_rerank"`
	Cases             []EvalCaseResult `json:"cases"`
}

var citationPattern = regexp.MustCompile(`\[Doc #\d+`)

func defaultEvalCases() []EvalCase {
	return []EvalCase{
		{
			Query:            "gmn perkembangan kecerdasan buatan di indonesia?",
			ExpectedKeywords: []string{"kecerdasan", "buatan", "indonesia", "ai", "teknologi"},
		},
		{
			Query:            "kenaikan harga bbm dan inflasi daerah",
			ExpectedKeywords: []string{"bbm", "harga", "inflasi", "daerah"},
		},
		{
			Query:            "pertumbuhan ekonomi digital dan umkm",
			ExpectedKeywords: []string{"ekonomi", "digital", "umkm"},
		},
		{
			Query:            "kebijakan pendidikan dan teknologi informasi",
			ExpectedKeywords: []string{"pendidikan", "teknologi", "informasi"},
		},
		{
			Query:            "ketahanan pangan harga beras sembako",
			ExpectedKeywords: []string{"pangan", "beras", "sembako", "harga"},
		},
	}
}

func docMatchesKeywords(text string, keywords []string) bool {
	if len(keywords) == 0 {
		return strings.TrimSpace(text) != ""
	}
	lower := strings.ToLower(text)
	for _, kw := range keywords {
		k := strings.ToLower(strings.TrimSpace(kw))
		if k != "" && strings.Contains(lower, k) {
			return true
		}
	}
	return false
}

func evaluateCaseRetrieval(docs []SearchResult, keywords []string) (hit bool, rr float64) {
	for i, d := range docs {
		if docMatchesKeywords(d.Text, keywords) {
			return true, 1.0 / float64(i+1)
		}
	}
	return false, 0.0
}

func hasValidCitation(answerText string) bool {
	return citationPattern.MatchString(answerText)
}

func snippet(s string, maxLen int) string {
	s = strings.TrimSpace(s)
	runes := []rune(s)
	if len(runes) <= maxLen {
		return s
	}
	return string(runes[:maxLen]) + "..."
}

func (s *Server) runEvaluation(ctx context.Context, req EvalRequest) EvalReport {
	cases := req.Cases
	if len(cases) == 0 {
		cases = defaultEvalCases()
	}
	topK := req.TopK
	if topK <= 0 {
		topK = 5
	}
	if topK > 20 {
		topK = 20
	}

	settings := s.orchestrator.GetSettings(ctx)
	results := make([]EvalCaseResult, 0, len(cases))

	var hitCount, citedCount int
	var sumRR, sumRetMS, sumExtMS, sumOlMS float64
	var olCount int

	for _, c := range cases {
		tRet := time.Now()
		retrieved, err := s.retrieveWithPipeline(ctx, RAGQueryRequest{
			Text: c.Query,
			TopK: topK,
		})
		retMS := roundMS(time.Since(tRet))

		var docs []SearchResult
		if err == nil {
			docs = retrieved.Retrieved.IR.SearchResults
		}

		hit, rr := evaluateCaseRetrieval(docs, c.ExpectedKeywords)
		if hit {
			hitCount++
		}
		sumRR += rr
		sumRetMS += retMS

		useOllamaFalse := false
		tExt := time.Now()
		extAns := s.orchestrator.Generate(ctx, c.Query, docs, &useOllamaFalse)
		extMS := roundMS(time.Since(tExt))
		sumExtMS += extMS

		cited := len(docs) == 0 || hasValidCitation(extAns.Text)
		if cited {
			citedCount++
		}

		topScore := 0.0
		topDoc := "-"
		if len(docs) > 0 {
			topScore = docs[0].Score
			topDoc = snippet(docs[0].Text, 120)
		}

		cr := EvalCaseResult{
			Query:          c.Query,
			Hit:            hit,
			ReciprocalRank: float64(int(rr*1000)) / 1000,
			TopScore:       topScore,
			TopDocSnippet:  topDoc,
			CitedCorrectly: cited,
			RetrievalMS:    retMS,
			ExtractiveMS:   extMS,
		}

		if req.CompareOllama && len(docs) > 0 {
			useOllamaTrue := true
			tOl := time.Now()
			olAns := s.orchestrator.Generate(ctx, c.Query, docs, &useOllamaTrue)
			olMS := roundMS(time.Since(tOl))
			olCited := hasValidCitation(olAns.Text)
			cr.OllamaMS = olMS
			cr.OllamaCited = &olCited
			cr.OllamaSnippet = snippet(olAns.Text, 140)
			sumOlMS += olMS
			olCount++
		}

		results = append(results, cr)
	}

	n := float64(len(cases))
	report := EvalReport{
		TotalCases:        len(cases),
		TopK:              topK,
		ContextHitRatePct: round2(float64(hitCount) * 100.0 / n),
		MRR:               float64(int((sumRR/n)*1000)) / 1000,
		CitationRatePct:   round2(float64(citedCount) * 100.0 / n),
		AvgRetrievalMS:    round2(sumRetMS / n),
		AvgExtractiveMS:   round2(sumExtMS / n),
		SemanticRerank:    settings.UseSemanticRerank,
		Cases:             results,
	}
	if olCount > 0 {
		report.AvgOllamaMS = round2(sumOlMS / float64(olCount))
	}
	return report
}
