package main

import (
	"bytes"
	"context"
	"embed"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"log"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"
)

//go:embed static/*
var embeddedStatic embed.FS

type Server struct {
	nlpURL       *url.URL
	nlpClient    *http.Client
	proxy        *httputil.ReverseProxy
	cache        *QueryCache
	limiter      *RateLimiter
	orchestrator *RAGOrchestrator
	startedAt    time.Time
}

func envInt(key string, fallback int) int {
	val := strings.TrimSpace(os.Getenv(key))
	if val == "" {
		return fallback
	}
	n, err := strconv.Atoi(val)
	if err != nil || n <= 0 {
		return fallback
	}
	return n
}

func main() {
	port := strings.TrimSpace(os.Getenv("PORT"))
	if port == "" {
		port = "8080"
	}

	rawNLPURL := strings.TrimSpace(os.Getenv("NLP_ENGINE_URL"))
	if rawNLPURL == "" {
		rawNLPURL = "http://127.0.0.1:8000"
	}
	nlpURL, err := url.Parse(rawNLPURL)
	if err != nil {
		log.Fatalf("invalid NLP_ENGINE_URL: %v", err)
	}

	cacheTTL := time.Duration(envInt("CACHE_TTL_SECONDS", 300)) * time.Second
	cacheMax := envInt("CACHE_MAX_ENTRIES", 500)
	rateRPM := envInt("RATE_LIMIT_RPM", 60)

	proxy := httputil.NewSingleHostReverseProxy(nlpURL)
	proxy.ErrorHandler = func(w http.ResponseWriter, r *http.Request, err error) {
		writeJSONError(w, http.StatusBadGateway, "NLP engine sedang tidak terjangkau: "+err.Error())
	}

	srv := &Server{
		nlpURL:       nlpURL,
		nlpClient:    &http.Client{Timeout: 60 * time.Second},
		proxy:        proxy,
		cache:        NewQueryCache(cacheTTL, cacheMax),
		limiter:      NewRateLimiter(rateRPM),
		orchestrator: NewRAGOrchestrator(),
		startedAt:    time.Now(),
	}

	mux := http.NewServeMux()
	srv.registerRoutes(mux)

	httpServer := &http.Server{
		Addr:              ":" + port,
		Handler:           securityHeadersMiddleware(mux),
		ReadHeaderTimeout: 10 * time.Second,
	}

	go func() {
		effProv, effModel := srv.orchestrator.EffectiveProvider(nil)
		log.Printf("UAS Hybrid RAG Go Gateway listening on :%s (NLP=%s, ActiveLLM=%s/%s, OllamaURL=%s)",
			port, nlpURL.String(), effProv, effModel, srv.orchestrator.OllamaURL)
		if err := httpServer.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Fatalf("server error: %v", err)
		}
	}()

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGINT, syscall.SIGTERM)
	<-stop

	ctx, cancel := context.WithTimeout(context.Background(), 8*time.Second)
	defer cancel()
	if err := httpServer.Shutdown(ctx); err != nil {
		log.Printf("graceful shutdown error: %v", err)
	}
	log.Println("Gateway stopped cleanly.")
}

func (s *Server) registerRoutes(mux *http.ServeMux) {
	staticFS, err := fs.Sub(embeddedStatic, "static")
	if err != nil {
		log.Fatalf("embedded static fs error: %v", err)
	}
	fileServer := http.FileServer(http.FS(staticFS))

	mux.HandleFunc("GET /health", s.handleHealth)
	mux.HandleFunc("GET /api/settings", s.handleGetSettings)
	mux.HandleFunc("POST /api/settings", s.handleUpdateSettings)
	mux.HandleFunc("POST /api/ollama/pull", s.handlePullOllama)
	mux.HandleFunc("POST /api/rag/query", s.handleRAGQuery)
	mux.HandleFunc("POST /api/rag/stream", s.handleRAGStream)
	mux.HandleFunc("POST /api/eval/run", s.handleEvalRun)
	mux.HandleFunc("POST /api/cache/clear", s.handleCacheClear)

	mux.HandleFunc("GET /api/models", s.proxyTo("/internal/models", false))
	mux.HandleFunc("GET /api/model-history/{model}", s.handleModelHistory)
	mux.HandleFunc("GET /api/train-progress", s.proxyTo("/internal/train-progress", false))
	mux.HandleFunc("POST /api/train-start", s.proxyTo("/internal/train-start", true))
	mux.HandleFunc("POST /api/switch-model", s.proxyTo("/internal/switch-model", true))
	mux.HandleFunc("POST /api/delete-model", s.proxyTo("/internal/delete-model", true))
	mux.HandleFunc("GET /api/download-template/{fmt}", s.handleDownloadTemplate)

	mux.Handle("GET /", fileServer)
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), 3*time.Second)
	defer cancel()

	nlpHealth := map[string]any{"status": "unreachable"}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, s.nlpURL.String()+"/health", nil)
	if err == nil {
		resp, err := s.nlpClient.Do(req)
		if err == nil {
			defer resp.Body.Close()
			var decoded map[string]any
			if json.NewDecoder(resp.Body).Decode(&decoded) == nil {
				nlpHealth = decoded
			}
		}
	}

	settings := s.orchestrator.GetSettings(r.Context())

	writeJSON(w, http.StatusOK, map[string]any{
		"status":              "ok",
		"service":             "go-rag-gateway",
		"uptime_seconds":      int64(time.Since(s.startedAt).Seconds()),
		"llm_provider":        settings.ActiveProvider,
		"llm_model":           settings.ActiveModel,
		"use_ollama":          settings.UseOllama,
		"use_semantic_rerank": settings.UseSemanticRerank,
		"embed_model":         settings.EmbedModel,
		"min_score":           settings.MinScore,
		"ollama_status":       settings.OllamaStatus,
		"cache":               s.cache.Stats(),
		"nlp_engine":          nlpHealth,
	})
}

func (s *Server) handleGetSettings(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, s.orchestrator.GetSettings(r.Context()))
}

func (s *Server) handleUpdateSettings(w http.ResponseWriter, r *http.Request) {
	var body SettingsUpdateRequest
	if err := json.NewDecoder(io.LimitReader(r.Body, 1<<16)).Decode(&body); err != nil {
		writeJSONError(w, http.StatusBadRequest, "Format JSON pengaturan tidak valid.")
		return
	}
	s.orchestrator.UpdateSettings(body)
	writeJSON(w, http.StatusOK, map[string]any{
		"success":  true,
		"settings": s.orchestrator.GetSettings(r.Context()),
	})
}

func (s *Server) handlePullOllama(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Model string `json:"model"`
	}
	_ = json.NewDecoder(io.LimitReader(r.Body, 1<<16)).Decode(&body)
	if err := s.orchestrator.PullOllamaModel(r.Context(), body.Model); err != nil {
		writeJSONError(w, http.StatusBadGateway, "Gagal mengunduh model Ollama: "+err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"success":  true,
		"message":  "Model Ollama siap digunakan.",
		"settings": s.orchestrator.GetSettings(r.Context()),
	})
}

func (s *Server) handleCacheClear(w http.ResponseWriter, r *http.Request) {
	s.cache.Clear()
	writeJSON(w, http.StatusOK, map[string]any{
		"success": true,
		"message": "Cache query berhasil dikosongkan.",
		"cache":   s.cache.Stats(),
	})
}

func (s *Server) handleEvalRun(w http.ResponseWriter, r *http.Request) {
	var reqBody EvalRequest
	if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&reqBody); err != nil && err != io.EOF {
		writeJSONError(w, http.StatusBadRequest, "Format JSON evaluasi tidak valid.")
		return
	}
	report := s.runEvaluation(r.Context(), reqBody)
	writeJSON(w, http.StatusOK, report)
}

type retrievalBundle struct {
	Retrieved   RetrieveResponse
	RetrievalMS float64
	SemanticMS  float64
	SemanticOK  bool
}

func (s *Server) retrieveWithPipeline(ctx context.Context, reqBody RAGQueryRequest) (*retrievalBundle, error) {
	cfg := s.orchestrator.snapshot()

	topK := reqBody.TopK
	if topK <= 0 {
		topK = 5
	}
	if topK > 20 {
		topK = 20
	}

	useNorm := true
	if reqBody.UseNormalization != nil {
		useNorm = *reqBody.UseNormalization
	}
	removeStops := true
	if reqBody.RemoveStopwords != nil {
		removeStops = *reqBody.RemoveStopwords
	}
	useStemExp := true
	if reqBody.UseStemExpansion != nil {
		useStemExp = *reqBody.UseStemExpansion
	}
	hybridRerank := true
	if reqBody.HybridRerank != nil {
		hybridRerank = *reqBody.HybridRerank
	}
	useIndoBERT := true
	if reqBody.UseIndoBERTRerank != nil {
		useIndoBERT = *reqBody.UseIndoBERTRerank
	}
	useSemantic := cfg.useSemanticRerank
	if reqBody.UseSemanticRerank != nil {
		useSemantic = *reqBody.UseSemanticRerank
	}

	candidateK := topK
	if useSemantic {
		candidateK = maxInt(15, topK*3)
	}

	tRetrieve := time.Now()
	retrieveReq := map[string]any{
		"text":                reqBody.Text,
		"top_k":               topK,
		"candidate_k":         candidateK,
		"use_normalization":   useNorm,
		"remove_stopwords":    removeStops,
		"use_stem_expansion":  useStemExp,
		"hybrid_rerank":       hybridRerank,
		"use_indobert_rerank": useIndoBERT,
		"min_score":           0.0,
	}
	if reqBody.SourceFilter != "" {
		retrieveReq["source_filter"] = reqBody.SourceFilter
	}
	if reqBody.ModelName != "" {
		retrieveReq["model_name"] = reqBody.ModelName
	}

	rawRetrieveReq, _ := json.Marshal(retrieveReq)
	httpReq, err := http.NewRequestWithContext(
		ctx,
		http.MethodPost,
		s.nlpURL.String()+"/internal/retrieve",
		bytes.NewReader(rawRetrieveReq),
	)
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")

	httpResp, err := s.nlpClient.Do(httpReq)
	if err != nil {
		return nil, fmt.Errorf("gagal menghubungi NLP engine: %w", err)
	}
	defer httpResp.Body.Close()

	respBytes, err := io.ReadAll(io.LimitReader(httpResp.Body, 10<<20))
	if err != nil {
		return nil, fmt.Errorf("gagal membaca respons NLP engine: %w", err)
	}
	if httpResp.StatusCode >= 400 {
		return nil, fmt.Errorf("NLP engine HTTP %d: %s", httpResp.StatusCode, string(respBytes))
	}

	var retrieved RetrieveResponse
	if err := json.Unmarshal(respBytes, &retrieved); err != nil {
		return nil, fmt.Errorf("format respons NLP engine tidak valid: %w", err)
	}
	retrievalMS := roundMS(time.Since(tRetrieve))

	var semanticMS float64
	semanticOK := retrieved.IR.QdrantUsed
	if useSemantic && !retrieved.IR.QdrantUsed && len(retrieved.IR.SearchResults) > 0 {
		reranked, ok, semMS, _ := SemanticRerank(
			ctx,
			s.HTTPClientForEmbed(),
			cfg.ollamaURL,
			cfg.embedModel,
			reqBody.Text,
			retrieved.IR.SearchResults,
			topK,
		)
		retrieved.IR.SearchResults = reranked
		semanticMS = semMS
		if ok {
			semanticOK = true
		}
	} else {
		retrieved.IR.SearchResults = trimTopK(retrieved.IR.SearchResults, topK)
	}

	// Apply relevance threshold gate after semantic/lexical scoring
	if cfg.minScore > 0 {
		filtered := make([]SearchResult, 0, len(retrieved.IR.SearchResults))
		for _, d := range retrieved.IR.SearchResults {
			if d.Score >= cfg.minScore || d.DenseScore >= cfg.minScore || d.SemanticScore >= cfg.minScore {
				d.Rank = len(filtered) + 1
				filtered = append(filtered, d)
			}
		}
		retrieved.IR.SearchResults = filtered
	}

	return &retrievalBundle{
		Retrieved:   retrieved,
		RetrievalMS: retrievalMS,
		SemanticMS:  semanticMS,
		SemanticOK:  semanticOK,
	}, nil
}

func (s *Server) HTTPClientForEmbed() *http.Client {
	return s.orchestrator.HTTPClient
}

func (s *Server) buildRequestCacheKey(reqBody RAGQueryRequest) string {
	cfg := s.orchestrator.snapshot()
	effProvider, effModel := s.orchestrator.EffectiveProvider(reqBody.UseOllama)

	useNorm := true
	if reqBody.UseNormalization != nil {
		useNorm = *reqBody.UseNormalization
	}
	removeStops := true
	if reqBody.RemoveStopwords != nil {
		removeStops = *reqBody.RemoveStopwords
	}
	useStemExp := true
	if reqBody.UseStemExpansion != nil {
		useStemExp = *reqBody.UseStemExpansion
	}
	hybridRerank := true
	if reqBody.HybridRerank != nil {
		hybridRerank = *reqBody.HybridRerank
	}
	useIndoBERT := true
	if reqBody.UseIndoBERTRerank != nil {
		useIndoBERT = *reqBody.UseIndoBERTRerank
	}
	useSemantic := cfg.useSemanticRerank
	if reqBody.UseSemanticRerank != nil {
		useSemantic = *reqBody.UseSemanticRerank
	}

	topK := reqBody.TopK
	if topK <= 0 {
		topK = 5
	}

	compositeModel := fmt.Sprintf("%s|src=%s|sw=%t|st=%t|ib=%t|sem=%t|min=%.1f",
		reqBody.ModelName, reqBody.SourceFilter, removeStops, useStemExp, useIndoBERT, useSemantic, cfg.minScore)
	return BuildCacheKey(
		strings.ToLower(strings.TrimSpace(reqBody.Text)),
		compositeModel,
		topK,
		useNorm,
		hybridRerank,
		effProvider,
		effModel,
	)
}

func (s *Server) handleRAGQuery(w http.ResponseWriter, r *http.Request) {
	tStart := time.Now()
	if !s.limiter.Allow(extractClientIP(r)) {
		writeJSONError(w, http.StatusTooManyRequests, "Terlalu banyak permintaan dari IP Anda. Silakan tunggu sebentar.")
		return
	}

	var reqBody RAGQueryRequest
	if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&reqBody); err != nil {
		writeJSONError(w, http.StatusBadRequest, "Format JSON tidak valid.")
		return
	}
	if strings.TrimSpace(reqBody.Text) == "" {
		writeJSONError(w, http.StatusBadRequest, "Pertanyaan tidak boleh kosong.")
		return
	}

	cacheKey := s.buildRequestCacheKey(reqBody)
	if cachedBytes, hit := s.cache.Get(cacheKey); hit {
		var cachedResp RAGQueryResponse
		if json.Unmarshal(cachedBytes, &cachedResp) == nil {
			cachedResp.CacheHit = true
			cachedResp.TotalMS = roundMS(time.Since(tStart))
			writeJSON(w, http.StatusOK, cachedResp)
			return
		}
	}

	bundle, err := s.retrieveWithPipeline(r.Context(), reqBody)
	if err != nil {
		writeJSONError(w, http.StatusBadGateway, err.Error())
		return
	}

	tGen := time.Now()
	answer := s.orchestrator.Generate(r.Context(), strings.TrimSpace(reqBody.Text), bundle.Retrieved.IR.SearchResults, reqBody.UseOllama)
	generationMS := roundMS(time.Since(tGen))

	out := RAGQueryResponse{
		RawText:            bundle.Retrieved.RawText,
		NormalizedText:     bundle.Retrieved.NormalizedText,
		SearchQuery:        bundle.Retrieved.SearchQuery,
		ExpandedQuery:      bundle.Retrieved.ExpandedQuery,
		StemExpansionTerms: bundle.Retrieved.StemExpansionTerms,
		StemmedText:        bundle.Retrieved.StemmedText,
		UseNormalization:   bundle.Retrieved.UseNormalization,
		RemoveStopwords:    bundle.Retrieved.RemoveStopwords,
		UseStemExpansion:   bundle.Retrieved.UseStemExpansion,
		HybridRerank:       bundle.Retrieved.HybridRerank,
		IndoBERTUsed:       bundle.Retrieved.IndoBERTUsed,
		SemanticRerank:     bundle.SemanticOK,
		PipelineSteps:      bundle.Retrieved.PipelineSteps,
		IR:                 bundle.Retrieved.IR,
		Answer:             answer,
		CacheHit:           false,
		RetrievalMS:        bundle.RetrievalMS,
		SemanticMS:         bundle.SemanticMS,
		GenerationMS:       generationMS,
		TotalMS:            roundMS(time.Since(tStart)),
	}

	if serialized, err := json.Marshal(out); err == nil {
		s.cache.Set(cacheKey, serialized)
	}
	writeJSON(w, http.StatusOK, out)
}

func (s *Server) handleRAGStream(w http.ResponseWriter, r *http.Request) {
	tStart := time.Now()
	if !s.limiter.Allow(extractClientIP(r)) {
		writeJSONError(w, http.StatusTooManyRequests, "Terlalu banyak permintaan dari IP Anda. Silakan tunggu sebentar.")
		return
	}

	var reqBody RAGQueryRequest
	if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&reqBody); err != nil {
		writeJSONError(w, http.StatusBadRequest, "Format JSON tidak valid.")
		return
	}
	queryText := strings.TrimSpace(reqBody.Text)
	if queryText == "" {
		writeJSONError(w, http.StatusBadRequest, "Pertanyaan tidak boleh kosong.")
		return
	}

	flusher, canFlush := w.(http.Flusher)
	if !canFlush {
		s.handleRAGQuery(w, r)
		return
	}

	w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Accel-Buffering", "no")

	sendSSE := func(event string, payload any) {
		raw, _ := json.Marshal(payload)
		_, _ = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", event, string(raw))
		flusher.Flush()
	}

	cacheKey := s.buildRequestCacheKey(reqBody)
	if cachedBytes, hit := s.cache.Get(cacheKey); hit {
		var cachedResp RAGQueryResponse
		if json.Unmarshal(cachedBytes, &cachedResp) == nil {
			cachedResp.CacheHit = true
			cachedResp.TotalMS = roundMS(time.Since(tStart))
			sendSSE("context", cachedResp)
			sendSSE("done", cachedResp)
			return
		}
	}

	bundle, err := s.retrieveWithPipeline(r.Context(), reqBody)
	if err != nil {
		sendSSE("error", map[string]string{"message": err.Error()})
		return
	}

	effProv, effModel := s.orchestrator.EffectiveProvider(reqBody.UseOllama)
	docs := bundle.Retrieved.IR.SearchResults

	partial := RAGQueryResponse{
		RawText:            bundle.Retrieved.RawText,
		NormalizedText:     bundle.Retrieved.NormalizedText,
		SearchQuery:        bundle.Retrieved.SearchQuery,
		ExpandedQuery:      bundle.Retrieved.ExpandedQuery,
		StemExpansionTerms: bundle.Retrieved.StemExpansionTerms,
		StemmedText:        bundle.Retrieved.StemmedText,
		UseNormalization:   bundle.Retrieved.UseNormalization,
		RemoveStopwords:    bundle.Retrieved.RemoveStopwords,
		UseStemExpansion:   bundle.Retrieved.UseStemExpansion,
		HybridRerank:       bundle.Retrieved.HybridRerank,
		IndoBERTUsed:       bundle.Retrieved.IndoBERTUsed,
		SemanticRerank:     bundle.SemanticOK,
		PipelineSteps:      bundle.Retrieved.PipelineSteps,
		IR:                 bundle.Retrieved.IR,
		Answer: RAGAnswer{
			Provider:   effProv,
			Model:      effModel,
			Confidence: "Menunggu...",
			Citations:  buildCitations(docs),
		},
		RetrievalMS: bundle.RetrievalMS,
		SemanticMS:  bundle.SemanticMS,
	}
	sendSSE("context", partial)

	tGen := time.Now()
	var finalAnswer RAGAnswer
	if effProv == "ollama" && len(docs) > 0 {
		confidence := computeConfidence(docs)
		fullText, streamErr := s.orchestrator.StreamOllamaChat(r.Context(), queryText, docs, func(tok string) error {
			sendSSE("token", map[string]string{"token": tok})
			return nil
		})
		if streamErr != nil && fullText == "" {
			finalAnswer = s.orchestrator.generateExtractive(queryText, docs, confidence, buildCitations(docs))
			finalAnswer.Warning = fmt.Sprintf("Ollama (%s) gagal streaming (%v); fallback ke mode Extractive.", effModel, streamErr)
		} else {
			finalAnswer = RAGAnswer{
				Text:       fullText,
				Provider:   "ollama",
				Model:      effModel,
				Confidence: confidence,
				Citations:  buildCitations(docs),
			}
		}
	} else {
		finalAnswer = s.orchestrator.Generate(r.Context(), queryText, docs, reqBody.UseOllama)
	}

	partial.Answer = finalAnswer
	partial.GenerationMS = roundMS(time.Since(tGen))
	partial.TotalMS = roundMS(time.Since(tStart))

	if serialized, err := json.Marshal(partial); err == nil {
		s.cache.Set(cacheKey, serialized)
	}
	sendSSE("done", partial)
}

func (s *Server) proxyTo(targetPath string, invalidateCache bool) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if invalidateCache {
			s.cache.Clear()
		}
		r2 := r.Clone(r.Context())
		r2.URL.Path = targetPath
		r2.Host = s.nlpURL.Host
		s.proxy.ServeHTTP(w, r2)
	}
}

func (s *Server) handleDownloadTemplate(w http.ResponseWriter, r *http.Request) {
	fmtParam := r.PathValue("fmt")
	r2 := r.Clone(r.Context())
	r2.URL.Path = "/internal/download-template/" + fmtParam
	r2.Host = s.nlpURL.Host
	s.proxy.ServeHTTP(w, r2)
}

func (s *Server) handleModelHistory(w http.ResponseWriter, r *http.Request) {
	modelParam := url.PathEscape(r.PathValue("model"))
	r2 := r.Clone(r.Context())
	r2.URL.Path = "/internal/model-history/" + modelParam
	r2.Host = s.nlpURL.Host
	s.proxy.ServeHTTP(w, r2)
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func roundMS(d time.Duration) float64 {
	return float64(int(d.Seconds()*100000)) / 100
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

func writeJSONError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]any{
		"success": false,
		"message": msg,
	})
}

func securityHeadersMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("X-Frame-Options", "SAMEORIGIN")
		next.ServeHTTP(w, r)
	})
}
