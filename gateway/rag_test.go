package main

import (
	"context"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestQueryCacheHitMissExpiryAndClear(t *testing.T) {
	cache := NewQueryCache(80*time.Millisecond, 2)
	k1 := BuildCacheKey("bbm", "default.joblib", 5, true, true, "extractive", "v1")
	k2 := BuildCacheKey("inflasi", "default.joblib", 5, true, true, "extractive", "v1")
	k3 := BuildCacheKey("sembako", "default.joblib", 5, true, true, "extractive", "v1")

	if _, ok := cache.Get(k1); ok {
		t.Fatal("expected cache miss on empty cache")
	}

	cache.Set(k1, []byte(`{"ok":1}`))
	val, ok := cache.Get(k1)
	if !ok || string(val) != `{"ok":1}` {
		t.Fatalf("expected cache hit with payload, got ok=%v val=%s", ok, string(val))
	}

	cache.Set(k2, []byte(`{"ok":2}`))
	time.Sleep(10 * time.Millisecond)
	cache.Set(k3, []byte(`{"ok":3}`))
	if stats := cache.Stats(); stats.Entries > 2 {
		t.Fatalf("expected at most 2 entries, got %d", stats.Entries)
	}

	time.Sleep(100 * time.Millisecond)
	if _, ok := cache.Get(k3); ok {
		t.Fatal("expected cache miss after TTL expiry")
	}

	cache.Set(k1, []byte(`{"ok":1}`))
	cache.Clear()
	if stats := cache.Stats(); stats.Entries != 0 {
		t.Fatalf("expected 0 entries after Clear(), got %d", stats.Entries)
	}
}

func TestRateLimiterAllowAndBlock(t *testing.T) {
	limiter := NewRateLimiter(2)
	if !limiter.Allow("10.0.0.1") {
		t.Fatal("1st request should be allowed")
	}
	if !limiter.Allow("10.0.0.1") {
		t.Fatal("2nd request should be allowed")
	}
	if limiter.Allow("10.0.0.1") {
		t.Fatal("3rd immediate request should be rate limited")
	}
	if !limiter.Allow("10.0.0.2") {
		t.Fatal("separate IP should have its own bucket")
	}
}

func TestRAGOrchestratorExtractiveGroundingAndMetadataCitations(t *testing.T) {
	orch := &RAGOrchestrator{
		Provider: "extractive",
		Model:    "extractive-grounding-v1",
	}

	emptyAns := orch.Generate(context.Background(), "tes kosong", nil, nil)
	if !strings.Contains(emptyAns.Text, "Tidak ditemukan dokumen pendukung") {
		t.Fatalf("expected refusal message when docs empty, got: %s", emptyAns.Text)
	}

	page4 := 4
	docs := []SearchResult{
		{
			Rank: 1, DocID: 42, Score: 58.4,
			Text:     "Kenaikan BBM memicu kenaikan ongkos distribusi bahan pokok.",
			Metadata: DocMetadata{Source: "laporan_ekonomi.pdf", Page: &page4},
		},
		{
			Rank: 2, DocID: 77, Score: 34.1,
			Text: "BPS mencatat inflasi daerah dipengaruhi harga beras dan cabai.",
		},
	}
	ans := orch.Generate(context.Background(), "dampak bbm", docs, nil)
	if ans.Confidence != "Tinggi" {
		t.Fatalf("expected confidence Tinggi, got %s", ans.Confidence)
	}
	if !strings.Contains(ans.Text, "[Doc #42 | laporan_ekonomi.pdf Hal. 4]") {
		t.Fatalf("expected rich PDF citation in answer, got: %s", ans.Text)
	}
	if !strings.Contains(ans.Text, "[Doc #77]") {
		t.Fatalf("expected Doc #77 citation in answer, got: %s", ans.Text)
	}
	if len(ans.Citations) != 2 {
		t.Fatalf("expected 2 citations, got %d", len(ans.Citations))
	}
}

func TestRAGOrchestratorSettingsToggleAndPersistence(t *testing.T) {
	tmpDir := t.TempDir()
	settingsPath := filepath.Join(tmpDir, "gateway_settings.json")

	orch := &RAGOrchestrator{
		settingsFile:      settingsPath,
		UseOllama:         false,
		OllamaURL:         "http://ollama:11434",
		OllamaModel:       "qwen2.5:1.5b",
		UseSemanticRerank: true,
		EmbedModel:        "nomic-embed-text",
		MinScore:          12.0,
		Provider:          "extractive",
		Model:             "extractive-grounding-v1",
	}

	p1, m1 := orch.EffectiveProvider(nil)
	if p1 != "extractive" || m1 != "extractive-grounding-v1" {
		t.Fatalf("expected extractive fallback, got %s/%s", p1, m1)
	}

	useOl := true
	newModel := "llama3.2:1b"
	minScore := 18.5
	orch.UpdateSettings(SettingsUpdateRequest{
		UseOllama:   &useOl,
		OllamaModel: &newModel,
		MinScore:    &minScore,
	})

	// Reload into a fresh orchestrator to verify persistence
	orchReloaded := &RAGOrchestrator{
		settingsFile: settingsPath,
		Provider:     "extractive",
		Model:        "extractive-grounding-v1",
	}
	orchReloaded.loadPersistedSettings()

	p2, m2 := orchReloaded.EffectiveProvider(nil)
	if p2 != "ollama" || m2 != "llama3.2:1b" {
		t.Fatalf("expected persisted ollama/llama3.2:1b, got %s/%s", p2, m2)
	}
	if orchReloaded.MinScore != 18.5 {
		t.Fatalf("expected persisted MinScore 18.5, got %v", orchReloaded.MinScore)
	}
}

func TestSemanticFusionAndEvalMetrics(t *testing.T) {
	candidates := []SearchResult{
		{Rank: 1, DocID: 10, Score: 40.0, LexicalScore: 40.0, IndoBERTScore: 25.0, Text: "Bagaimana nasib mobil sport di Indonesia"},
		{Rank: 2, DocID: 20, Score: 32.0, LexicalScore: 32.0, IndoBERTScore: 68.5, Text: "Kecerdasan buatan dan AI berkembang pesat di Indonesia"},
	}
	qVec := []float64{1.0, 0.0}
	docVecs := [][]float64{
		{0.1, 0.9},   // low semantic similarity
		{0.98, 0.02}, // high semantic similarity
	}

	reranked := fuseSemanticCandidates(candidates, qVec, docVecs, 2)
	if reranked[0].DocID != 20 {
		t.Fatalf("expected Doc #20 to be boosted to rank 1 by semantic fusion, got Doc #%d", reranked[0].DocID)
	}
	if reranked[0].IndoBERTScore != 68.5 {
		t.Fatalf("expected IndoBERTScore 68.5 preserved after semantic fusion, got %v", reranked[0].IndoBERTScore)
	}

	hit, rr := evaluateCaseRetrieval(reranked, []string{"kecerdasan", "ai"})
	if !hit || rr != 1.0 {
		t.Fatalf("expected hit=true and rr=1.0, got hit=%v rr=%v", hit, rr)
	}
	if !hasValidCitation("Menurut laporan [Doc #20 | sop.pdf Hal. 1], AI berkembang.") {
		t.Fatal("expected valid citation detection")
	}
}
