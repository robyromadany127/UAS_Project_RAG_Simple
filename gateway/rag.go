package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

type PipelineStep struct {
	Stage       string `json:"stage"`
	Description string `json:"description"`
	Output      string `json:"output"`
}

type PostingItem struct {
	DocID  int     `json:"doc_id"`
	Weight float64 `json:"weight"`
}

type TermAnalysis struct {
	Term      string        `json:"term"`
	TF        int           `json:"tf"`
	DF        int           `json:"df"`
	DFPercent float64       `json:"df_percent"`
	IDF       float64       `json:"idf"`
	TFIDF     float64       `json:"tfidf"`
	Kategori  string        `json:"kategori"`
	Postings  []PostingItem `json:"postings"`
}

type DocMetadata struct {
	Source   string `json:"source,omitempty"`
	Page     *int   `json:"page,omitempty"`
	ChunkIdx int    `json:"chunk_idx,omitempty"`
	Date     string `json:"date,omitempty"`
	Category string `json:"category,omitempty"`
}

type SearchResult struct {
	Rank          int         `json:"rank"`
	DocID         int         `json:"doc_id"`
	Score         float64     `json:"score"`
	LexicalScore  float64     `json:"lexical_score"`
	CharScore     float64     `json:"char_score"`
	IndoBERTScore float64     `json:"indobert_score,omitempty"`
	DenseScore    float64     `json:"dense_score,omitempty"`
	SemanticScore float64     `json:"semantic_score,omitempty"`
	Text          string      `json:"text"`
	Metadata      DocMetadata `json:"metadata,omitempty"`
}

type IRResult struct {
	HasModel         bool           `json:"has_model"`
	Message          string         `json:"message,omitempty"`
	ModelName        string         `json:"model_name"`
	QueryUsed        string         `json:"query_used"`
	TotalDocs        int            `json:"total_docs"`
	VocabSize        int            `json:"vocab_size"`
	Table            []TermAnalysis `json:"table"`
	SearchResults    []SearchResult `json:"search_results"`
	AvailableSources []string       `json:"available_sources,omitempty"`
	QdrantUsed       bool           `json:"qdrant_used"`
	IndoBERTUsed     bool           `json:"indobert_used"`
	LatencyMS        float64        `json:"latency_ms"`
}

type RetrieveResponse struct {
	RawText            string         `json:"raw_text"`
	NormalizedText     string         `json:"normalized_text"`
	SearchQuery        string         `json:"search_query"`
	ExpandedQuery      string         `json:"expanded_query"`
	StemExpansionTerms []string       `json:"stem_expansion_terms"`
	StemmedText        string         `json:"stemmed_text"`
	UseNormalization   bool           `json:"use_normalization"`
	RemoveStopwords    bool           `json:"remove_stopwords"`
	UseStemExpansion   bool           `json:"use_stem_expansion"`
	HybridRerank       bool           `json:"hybrid_rerank"`
	IndoBERTUsed       bool           `json:"indobert_used"`
	PipelineSteps      []PipelineStep `json:"pipeline_steps"`
	IR                 IRResult       `json:"ir"`
}

type RAGQueryRequest struct {
	Text              string `json:"text"`
	TopK              int    `json:"top_k"`
	UseNormalization  *bool  `json:"use_normalization"`
	RemoveStopwords   *bool  `json:"remove_stopwords"`
	UseStemExpansion  *bool  `json:"use_stem_expansion"`
	HybridRerank      *bool  `json:"hybrid_rerank"`
	UseIndoBERTRerank *bool  `json:"use_indobert_rerank"`
	UseSemanticRerank *bool  `json:"use_semantic_rerank,omitempty"`
	UseOllama         *bool  `json:"use_ollama,omitempty"`
	SourceFilter      string `json:"source_filter,omitempty"`
	ModelName         string `json:"model_name,omitempty"`
}

type Citation struct {
	DocID  int     `json:"doc_id"`
	Score  float64 `json:"score"`
	Source string  `json:"source,omitempty"`
	Page   *int    `json:"page,omitempty"`
}

type RAGAnswer struct {
	Text       string     `json:"text"`
	Provider   string     `json:"provider"`
	Model      string     `json:"model"`
	Confidence string     `json:"confidence"`
	Citations  []Citation `json:"citations"`
	Warning    string     `json:"warning,omitempty"`
}

type RAGQueryResponse struct {
	RawText            string         `json:"raw_text"`
	NormalizedText     string         `json:"normalized_text"`
	SearchQuery        string         `json:"search_query"`
	ExpandedQuery      string         `json:"expanded_query"`
	StemExpansionTerms []string       `json:"stem_expansion_terms"`
	StemmedText        string         `json:"stemmed_text"`
	UseNormalization   bool           `json:"use_normalization"`
	RemoveStopwords    bool           `json:"remove_stopwords"`
	UseStemExpansion   bool           `json:"use_stem_expansion"`
	HybridRerank       bool           `json:"hybrid_rerank"`
	IndoBERTUsed       bool           `json:"indobert_used"`
	SemanticRerank     bool           `json:"semantic_rerank"`
	PipelineSteps      []PipelineStep `json:"pipeline_steps"`
	IR                 IRResult       `json:"ir"`
	Answer             RAGAnswer      `json:"answer"`
	CacheHit           bool           `json:"cache_hit"`
	RetrievalMS        float64        `json:"retrieval_ms"`
	SemanticMS         float64        `json:"semantic_ms"`
	GenerationMS       float64        `json:"generation_ms"`
	TotalMS            float64        `json:"total_ms"`
}

type OllamaStatus struct {
	Reachable bool     `json:"reachable"`
	Models    []string `json:"models"`
	Error     string   `json:"error,omitempty"`
}

type GatewaySettings struct {
	UseOllama         bool         `json:"use_ollama"`
	OllamaURL         string       `json:"ollama_url"`
	OllamaModel       string       `json:"ollama_model"`
	UseSemanticRerank bool         `json:"use_semantic_rerank"`
	EmbedModel        string       `json:"embed_model"`
	MinScore          float64      `json:"min_score"`
	FallbackProvider  string       `json:"fallback_provider"`
	FallbackModel     string       `json:"fallback_model"`
	ActiveProvider    string       `json:"active_provider"`
	ActiveModel       string       `json:"active_model"`
	OllamaStatus      OllamaStatus `json:"ollama_status"`
}

type persistedSettings struct {
	UseOllama         bool    `json:"use_ollama"`
	OllamaModel       string  `json:"ollama_model"`
	UseSemanticRerank bool    `json:"use_semantic_rerank"`
	EmbedModel        string  `json:"embed_model"`
	MinScore          float64 `json:"min_score"`
}

type SettingsUpdateRequest struct {
	UseOllama         *bool    `json:"use_ollama"`
	OllamaModel       *string  `json:"ollama_model"`
	UseSemanticRerank *bool    `json:"use_semantic_rerank"`
	EmbedModel        *string  `json:"embed_model"`
	MinScore          *float64 `json:"min_score"`
}

// RAGOrchestrator coordinates grounded answer synthesis across Ollama, extractive, Gemini, or OpenAI-compatible backends.
type RAGOrchestrator struct {
	mu                sync.RWMutex
	settingsFile      string
	UseOllama         bool
	OllamaURL         string
	OllamaModel       string
	UseSemanticRerank bool
	EmbedModel        string
	MinScore          float64
	Provider          string
	APIKey            string
	Model             string
	BaseURL           string
	HTTPClient        *http.Client
	OllamaClient      *http.Client
}

func envFloat(key string, fallback float64) float64 {
	raw := strings.TrimSpace(os.Getenv(key))
	if raw == "" {
		return fallback
	}
	v, err := strconv.ParseFloat(raw, 64)
	if err != nil {
		return fallback
	}
	return v
}

// NewRAGOrchestrator initializes the orchestrator from environment variables and persisted settings file.
func NewRAGOrchestrator() *RAGOrchestrator {
	provider := strings.ToLower(strings.TrimSpace(os.Getenv("LLM_PROVIDER")))
	if provider == "" {
		provider = "extractive"
	}

	model := strings.TrimSpace(os.Getenv("LLM_MODEL"))
	if model == "" {
		switch provider {
		case "gemini":
			model = "gemini-2.5-flash"
		case "openai":
			model = "gpt-4o-mini"
		default:
			model = "extractive-grounding-v1"
		}
	}

	baseURL := strings.TrimRight(strings.TrimSpace(os.Getenv("LLM_BASE_URL")), "/")
	if baseURL == "" && provider == "openai" {
		baseURL = "https://api.openai.com/v1"
	}

	useOllama := strings.EqualFold(strings.TrimSpace(os.Getenv("USE_OLLAMA")), "true")
	ollamaURL := strings.TrimRight(strings.TrimSpace(os.Getenv("OLLAMA_URL")), "/")
	if ollamaURL == "" {
		ollamaURL = "http://ollama:11434"
	}
	ollamaModel := strings.TrimSpace(os.Getenv("OLLAMA_MODEL"))
	if ollamaModel == "" {
		ollamaModel = "qwen2.5:1.5b"
	}

	useSemantic := !strings.EqualFold(strings.TrimSpace(os.Getenv("USE_SEMANTIC_RERANK")), "false")
	embedModel := strings.TrimSpace(os.Getenv("OLLAMA_EMBED_MODEL"))
	if embedModel == "" {
		embedModel = "nomic-embed-text"
	}
	minScore := envFloat("MIN_RELEVANCE_SCORE", 12.0)

	settingsFile := strings.TrimSpace(os.Getenv("SETTINGS_FILE"))
	if settingsFile == "" {
		settingsFile = "/app/data/gateway_settings.json"
	}

	orch := &RAGOrchestrator{
		settingsFile:      settingsFile,
		UseOllama:         useOllama,
		OllamaURL:         ollamaURL,
		OllamaModel:       ollamaModel,
		UseSemanticRerank: useSemantic,
		EmbedModel:        embedModel,
		MinScore:          minScore,
		Provider:          provider,
		APIKey:            strings.TrimSpace(os.Getenv("LLM_API_KEY")),
		Model:             model,
		BaseURL:           baseURL,
		HTTPClient:        &http.Client{Timeout: 30 * time.Second},
		OllamaClient:      &http.Client{Timeout: 120 * time.Second},
	}
	orch.loadPersistedSettings()
	return orch
}

func (o *RAGOrchestrator) loadPersistedSettings() {
	if o.settingsFile == "" {
		return
	}
	raw, err := os.ReadFile(o.settingsFile)
	if err != nil {
		return
	}
	var ps persistedSettings
	if json.Unmarshal(raw, &ps) != nil {
		return
	}
	o.UseOllama = ps.UseOllama
	if strings.TrimSpace(ps.OllamaModel) != "" {
		o.OllamaModel = strings.TrimSpace(ps.OllamaModel)
	}
	o.UseSemanticRerank = ps.UseSemanticRerank
	if strings.TrimSpace(ps.EmbedModel) != "" {
		o.EmbedModel = strings.TrimSpace(ps.EmbedModel)
	}
	if ps.MinScore >= 0 && ps.MinScore <= 100 {
		o.MinScore = ps.MinScore
	}
}

func (o *RAGOrchestrator) persistSettingsLocked() {
	if o.settingsFile == "" {
		return
	}
	dir := filepath.Dir(o.settingsFile)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return
	}
	payload, err := json.MarshalIndent(persistedSettings{
		UseOllama:         o.UseOllama,
		OllamaModel:       o.OllamaModel,
		UseSemanticRerank: o.UseSemanticRerank,
		EmbedModel:        o.EmbedModel,
		MinScore:          o.MinScore,
	}, "", "  ")
	if err != nil {
		return
	}
	_ = os.WriteFile(o.settingsFile, payload, 0o644)
}

type runtimeConfigSnapshot struct {
	useOllama         bool
	ollamaURL         string
	ollamaModel       string
	useSemanticRerank bool
	embedModel        string
	minScore          float64
	provider          string
	apiKey            string
	model             string
	baseURL           string
}

func (o *RAGOrchestrator) snapshot() runtimeConfigSnapshot {
	o.mu.RLock()
	defer o.mu.RUnlock()
	return runtimeConfigSnapshot{
		useOllama:         o.UseOllama,
		ollamaURL:         o.OllamaURL,
		ollamaModel:       o.OllamaModel,
		useSemanticRerank: o.UseSemanticRerank,
		embedModel:        o.EmbedModel,
		minScore:          o.MinScore,
		provider:          o.Provider,
		apiKey:            o.APIKey,
		model:             o.Model,
		baseURL:           o.BaseURL,
	}
}

// EffectiveProvider returns the active (provider, model) pair for an optional per-request override.
func (o *RAGOrchestrator) EffectiveProvider(useOllamaOverride *bool) (string, string) {
	cfg := o.snapshot()
	enabled := cfg.useOllama
	if useOllamaOverride != nil {
		enabled = *useOllamaOverride
	}
	if enabled {
		return "ollama", cfg.ollamaModel
	}
	return cfg.provider, cfg.model
}

// UpdateSettings updates runtime settings safely and persists them to disk.
func (o *RAGOrchestrator) UpdateSettings(req SettingsUpdateRequest) {
	o.mu.Lock()
	defer o.mu.Unlock()
	if req.UseOllama != nil {
		o.UseOllama = *req.UseOllama
	}
	if req.OllamaModel != nil {
		if trimmed := strings.TrimSpace(*req.OllamaModel); trimmed != "" {
			o.OllamaModel = trimmed
		}
	}
	if req.UseSemanticRerank != nil {
		o.UseSemanticRerank = *req.UseSemanticRerank
	}
	if req.EmbedModel != nil {
		if trimmed := strings.TrimSpace(*req.EmbedModel); trimmed != "" {
			o.EmbedModel = trimmed
		}
	}
	if req.MinScore != nil && *req.MinScore >= 0 && *req.MinScore <= 100 {
		o.MinScore = *req.MinScore
	}
	o.persistSettingsLocked()
}

// ProbeOllama checks if the Ollama container is reachable and lists downloaded models.
func (o *RAGOrchestrator) ProbeOllama(ctx context.Context) OllamaStatus {
	cfg := o.snapshot()
	probeCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()

	req, err := http.NewRequestWithContext(probeCtx, http.MethodGet, cfg.ollamaURL+"/api/tags", nil)
	if err != nil {
		return OllamaStatus{Reachable: false, Models: []string{}, Error: err.Error()}
	}

	resp, err := o.HTTPClient.Do(req)
	if err != nil {
		return OllamaStatus{Reachable: false, Models: []string{}, Error: err.Error()}
	}
	defer resp.Body.Close()

	if resp.StatusCode >= 400 {
		return OllamaStatus{Reachable: false, Models: []string{}, Error: fmt.Sprintf("HTTP %d", resp.StatusCode)}
	}

	var parsed struct {
		Models []struct {
			Name string `json:"name"`
		} `json:"models"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&parsed); err != nil {
		return OllamaStatus{Reachable: true, Models: []string{}, Error: err.Error()}
	}

	names := make([]string, 0, len(parsed.Models))
	for _, m := range parsed.Models {
		if m.Name != "" {
			names = append(names, m.Name)
		}
	}
	return OllamaStatus{Reachable: true, Models: names}
}

// GetSettings returns current runtime LLM settings and live Ollama probe status.
func (o *RAGOrchestrator) GetSettings(ctx context.Context) GatewaySettings {
	cfg := o.snapshot()
	effProv, effModel := o.EffectiveProvider(nil)
	return GatewaySettings{
		UseOllama:         cfg.useOllama,
		OllamaURL:         cfg.ollamaURL,
		OllamaModel:       cfg.ollamaModel,
		UseSemanticRerank: cfg.useSemanticRerank,
		EmbedModel:        cfg.embedModel,
		MinScore:          cfg.minScore,
		FallbackProvider:  cfg.provider,
		FallbackModel:     cfg.model,
		ActiveProvider:    effProv,
		ActiveModel:       effModel,
		OllamaStatus:      o.ProbeOllama(ctx),
	}
}

// PullOllamaModel triggers a model download inside the Ollama container.
func (o *RAGOrchestrator) PullOllamaModel(ctx context.Context, modelName string) error {
	cfg := o.snapshot()
	target := strings.TrimSpace(modelName)
	if target == "" {
		target = cfg.ollamaModel
	}

	body, _ := json.Marshal(map[string]any{
		"name":   target,
		"stream": false,
	})

	pullCtx, cancel := context.WithTimeout(ctx, 15*time.Minute)
	defer cancel()

	req, err := http.NewRequestWithContext(pullCtx, http.MethodPost, cfg.ollamaURL+"/api/pull", bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")

	pullClient := &http.Client{Timeout: 15 * time.Minute}
	resp, err := pullClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	respBytes, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode >= 400 {
		return fmt.Errorf("HTTP %d: %s", resp.StatusCode, string(respBytes))
	}
	return nil
}

// formatDocCitation builds a human-readable citation tag including source file & page when available.
func formatDocCitation(d SearchResult) string {
	if d.Metadata.Source != "" && d.Metadata.Page != nil && *d.Metadata.Page > 0 {
		return fmt.Sprintf("[Doc #%d | %s Hal. %d]", d.DocID, d.Metadata.Source, *d.Metadata.Page)
	}
	if d.Metadata.Source != "" && !strings.HasSuffix(d.Metadata.Source, ".joblib") {
		return fmt.Sprintf("[Doc #%d | %s]", d.DocID, d.Metadata.Source)
	}
	return fmt.Sprintf("[Doc #%d]", d.DocID)
}

func buildCitations(docs []SearchResult) []Citation {
	citations := make([]Citation, 0, len(docs))
	for _, d := range docs {
		citations = append(citations, Citation{
			DocID:  d.DocID,
			Score:  d.Score,
			Source: d.Metadata.Source,
			Page:   d.Metadata.Page,
		})
	}
	return citations
}

// StreamOllamaChat streams tokens from Ollama's native /api/chat NDJSON stream.
func (o *RAGOrchestrator) StreamOllamaChat(
	ctx context.Context,
	userQuery string,
	docs []SearchResult,
	onToken func(string) error,
) (string, error) {
	cfg := o.snapshot()
	systemPrompt, userPrompt := buildGroundedPrompt(userQuery, docs)

	payload, _ := json.Marshal(map[string]any{
		"model":  cfg.ollamaModel,
		"stream": true,
		"options": map[string]any{
			"temperature": 0.2,
			"num_predict": 600,
		},
		"messages": []map[string]string{
			{"role": "system", "content": systemPrompt},
			{"role": "user", "content": userPrompt},
		},
	})

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, cfg.ollamaURL+"/api/chat", bytes.NewReader(payload))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := o.OllamaClient.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	if resp.StatusCode >= 400 {
		errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return "", fmt.Errorf("HTTP %d: %s", resp.StatusCode, string(errBody))
	}

	var full strings.Builder
	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 64*1024), 1024*1024)

	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var chunk struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
			Done  bool   `json:"done"`
			Error string `json:"error"`
		}
		if err := json.Unmarshal([]byte(line), &chunk); err != nil {
			continue
		}
		if chunk.Error != "" {
			return full.String(), fmt.Errorf("%s", chunk.Error)
		}
		if chunk.Message.Content != "" {
			full.WriteString(chunk.Message.Content)
			if onToken != nil {
				if err := onToken(chunk.Message.Content); err != nil {
					return full.String(), err
				}
			}
		}
		if chunk.Done {
			break
		}
	}
	if err := scanner.Err(); err != nil {
		return full.String(), err
	}
	return strings.TrimSpace(full.String()), nil
}

// Generate produces a grounded RAG answer strictly constrained to retrieved documents.
func (o *RAGOrchestrator) Generate(ctx context.Context, userQuery string, docs []SearchResult, useOllamaOverride *bool) RAGAnswer {
	cfg := o.snapshot()
	effProvider, effModel := o.EffectiveProvider(useOllamaOverride)
	citations := buildCitations(docs)

	if len(docs) == 0 {
		return RAGAnswer{
			Text:       "Tidak ditemukan dokumen pendukung di atas ambang relevansi pada korpus aktif. Silakan coba kata kunci lain, turunkan Min Score, atau unggah dokumen terkait.",
			Provider:   effProvider,
			Model:      effModel,
			Confidence: "Rendah (0 dokumen memenuhi ambang)",
			Citations:  citations,
		}
	}

	confidence := computeConfidence(docs)

	if effProvider == "ollama" {
		text, err := o.callOpenAICompatible(ctx, o.OllamaClient, cfg.ollamaURL+"/v1", "", cfg.ollamaModel, userQuery, docs)
		if err != nil {
			ans := o.generateExtractive(userQuery, docs, confidence, citations)
			ans.Warning = fmt.Sprintf("Ollama (%s) belum siap atau gagal merespons (%v); otomatis fallback ke mode Extractive.", cfg.ollamaModel, err)
			return ans
		}
		return RAGAnswer{
			Text:       text,
			Provider:   "ollama",
			Model:      cfg.ollamaModel,
			Confidence: confidence,
			Citations:  citations,
		}
	}

	switch cfg.provider {
	case "gemini":
		if cfg.apiKey == "" {
			ans := o.generateExtractive(userQuery, docs, confidence, citations)
			ans.Warning = "LLM_API_KEY kosong; otomatis menggunakan mode Extractive Grounding (Rp 0)."
			return ans
		}
		text, err := o.callGemini(ctx, cfg, userQuery, docs)
		if err != nil {
			ans := o.generateExtractive(userQuery, docs, confidence, citations)
			ans.Warning = fmt.Sprintf("Gemini API fallback ke Extractive: %v", err)
			return ans
		}
		return RAGAnswer{
			Text:       text,
			Provider:   "gemini",
			Model:      cfg.model,
			Confidence: confidence,
			Citations:  citations,
		}

	case "openai":
		if cfg.apiKey == "" && !strings.Contains(cfg.baseURL, "11434") && !strings.Contains(cfg.baseURL, "ollama") {
			ans := o.generateExtractive(userQuery, docs, confidence, citations)
			ans.Warning = "LLM_API_KEY kosong untuk provider OpenAI-compatible; fallback ke Extractive."
			return ans
		}
		text, err := o.callOpenAICompatible(ctx, o.HTTPClient, cfg.baseURL, cfg.apiKey, cfg.model, userQuery, docs)
		if err != nil {
			ans := o.generateExtractive(userQuery, docs, confidence, citations)
			ans.Warning = fmt.Sprintf("LLM endpoint fallback ke Extractive: %v", err)
			return ans
		}
		return RAGAnswer{
			Text:       text,
			Provider:   "openai",
			Model:      cfg.model,
			Confidence: confidence,
			Citations:  citations,
		}

	default:
		return o.generateExtractive(userQuery, docs, confidence, citations)
	}
}

func computeConfidence(docs []SearchResult) string {
	top := docs[0].Score
	switch {
	case top >= 45.0:
		return "Tinggi"
	case top >= 20.0:
		return "Sedang"
	default:
		return "Rendah"
	}
}

func buildGroundedPrompt(userQuery string, docs []SearchResult) (string, string) {
	systemPrompt := strings.Join([]string{
		"Anda adalah asisten RAG Bahasa Indonesia yang presisi dan berbasis fakta.",
		"Jawab pertanyaan HANYA menggunakan konteks dokumen yang diberikan.",
		"Setiap klaim wajib menyertakan sitasi persis seperti tag [Doc #ID ...] yang tertera pada konteks.",
		"Jika konteks tidak cukup untuk menjawab sebagian atau seluruh pertanyaan, nyatakan secara jujur.",
		"Jangan mengarang fakta di luar konteks.",
	}, " ")

	var sb strings.Builder
	sb.WriteString("Konteks Korpus Terambil:\n")
	for _, d := range docs {
		cite := formatDocCitation(d)
		sb.WriteString(fmt.Sprintf("- %s (Relevansi %.2f%%): %s\n", cite, d.Score, d.Text))
	}
	sb.WriteString("\nPertanyaan Pengguna:\n")
	sb.WriteString(userQuery)
	sb.WriteString("\n\nJawaban Ringkas & Terverifikasi:")
	return systemPrompt, sb.String()
}

func (o *RAGOrchestrator) generateExtractive(userQuery string, docs []SearchResult, confidence string, citations []Citation) RAGAnswer {
	var sb strings.Builder
	sb.WriteString(fmt.Sprintf("Ringkasan berbasis %d dokumen paling relevan untuk \"%s\":\n\n", len(docs), userQuery))

	limit := len(docs)
	if limit > 3 {
		limit = 3
	}
	for i := 0; i < limit; i++ {
		d := docs[i]
		sb.WriteString(fmt.Sprintf("%d. %s %s (relevansi %.2f%%)\n", i+1, d.Text, formatDocCitation(d), d.Score))
	}

	if len(docs) > limit {
		sb.WriteString(fmt.Sprintf("\n(+%d dokumen pendukung lainnya tersedia pada daftar referensi di bawah.)", len(docs)-limit))
	}

	return RAGAnswer{
		Text:       strings.TrimSpace(sb.String()),
		Provider:   "extractive",
		Model:      "extractive-grounding-v1",
		Confidence: confidence,
		Citations:  citations,
	}
}

func (o *RAGOrchestrator) callGemini(ctx context.Context, cfg runtimeConfigSnapshot, userQuery string, docs []SearchResult) (string, error) {
	systemPrompt, userPrompt := buildGroundedPrompt(userQuery, docs)
	endpoint := fmt.Sprintf("https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent?key=%s", cfg.model, cfg.apiKey)

	reqBody := map[string]any{
		"systemInstruction": map[string]any{
			"parts": []map[string]string{{"text": systemPrompt}},
		},
		"contents": []map[string]any{
			{
				"role":  "user",
				"parts": []map[string]string{{"text": userPrompt}},
			},
		},
		"generationConfig": map[string]any{
			"temperature":     0.2,
			"maxOutputTokens": 600,
		},
	}

	raw, err := json.Marshal(reqBody)
	if err != nil {
		return "", err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(raw))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := o.HTTPClient.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode >= 400 {
		return "", fmt.Errorf("HTTP %d: %s", resp.StatusCode, string(body))
	}

	var parsed struct {
		Candidates []struct {
			Content struct {
				Parts []struct {
					Text string `json:"text"`
				} `json:"parts"`
			} `json:"content"`
		} `json:"candidates"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		return "", err
	}
	if len(parsed.Candidates) == 0 || len(parsed.Candidates[0].Content.Parts) == 0 {
		return "", fmt.Errorf("respons Gemini kosong")
	}
	return strings.TrimSpace(parsed.Candidates[0].Content.Parts[0].Text), nil
}

func (o *RAGOrchestrator) callOpenAICompatible(
	ctx context.Context,
	client *http.Client,
	baseURL string,
	apiKey string,
	model string,
	userQuery string,
	docs []SearchResult,
) (string, error) {
	systemPrompt, userPrompt := buildGroundedPrompt(userQuery, docs)
	endpoint := strings.TrimRight(baseURL, "/") + "/chat/completions"

	reqBody := map[string]any{
		"model":       model,
		"temperature": 0.2,
		"max_tokens":  600,
		"messages": []map[string]string{
			{"role": "system", "content": systemPrompt},
			{"role": "user", "content": userPrompt},
		},
	}

	raw, err := json.Marshal(reqBody)
	if err != nil {
		return "", err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(raw))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}

	resp, err := client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode >= 400 {
		return "", fmt.Errorf("HTTP %d: %s", resp.StatusCode, string(body))
	}

	var parsed struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		return "", err
	}
	if len(parsed.Choices) == 0 {
		return "", fmt.Errorf("respons LLM kosong")
	}
	return strings.TrimSpace(parsed.Choices[0].Message.Content), nil
}
