(() => {
  const $ = (id) => document.getElementById(id);

  let trainPoll = null;

  const DEFAULT_EVAL_CASES = [
    { query: "gmn perkembangan kecerdasan buatan di indonesia?", expected_keywords: ["kecerdasan", "buatan", "indonesia", "teknologi"] },
    { query: "kenaikan harga bbm dan inflasi daerah", expected_keywords: ["bbm", "harga", "inflasi", "daerah"] },
    { query: "pertumbuhan ekonomi digital dan umkm", expected_keywords: ["ekonomi", "digital", "umkm"] },
    { query: "kebijakan pendidikan dan teknologi informasi", expected_keywords: ["pendidikan", "teknologi", "informasi"] },
    { query: "ketahanan pangan harga beras sembako", expected_keywords: ["pangan", "beras", "sembako", "harga"] }
  ];

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function highlightCitations(text) {
    const safe = escapeHtml(text);
    return safe.replace(/\[Doc #\d+[^\]]*\]/g, (m) => `<span class="cite-tag">${m}</span>`);
  }

  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(btn.dataset.tab).classList.add("active");
      if (btn.dataset.tab === "corpusTab") loadModels();
      if (btn.dataset.tab === "metricsTab") {
        loadHealth();
        loadSettings();
      }
    });
  });

  // Sample chips
  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      $("queryInput").value = chip.dataset.sample || "";
      $("queryInput").focus();
    });
  });

  function updateSourceDropdown(sources) {
    const select = $("sourceFilterSelect");
    const currentVal = select.value;
    const list = Array.isArray(sources) ? sources : [];
    select.innerHTML = `<option value="">Semua Sumber</option>` +
      list.map((s) => `<option value="${escapeHtml(s)}">${escapeHtml(s)}</option>`).join("");
    if (list.includes(currentVal)) {
      select.value = currentVal;
    }
  }

  async function loadSettings() {
    try {
      const res = await fetch("/api/settings");
      const s = await res.json();
      syncSettingsUI(s);
    } catch (_) {}
  }

  function syncSettingsUI(s) {
    if (!s) return;
    const useOllama = Boolean(s.use_ollama);
    const useSem = Boolean(s.use_semantic_rerank);

    $("useOllamaQuickCheck").checked = useOllama;
    $("useOllamaToggle").checked = useOllama;
    $("useSemanticCheck").checked = useSem;
    $("useSemanticToggle").checked = useSem;

    if (s.ollama_model && document.activeElement !== $("ollamaModelInput")) {
      $("ollamaModelInput").value = s.ollama_model;
    }
    if (s.embed_model && document.activeElement !== $("embedModelInput")) {
      $("embedModelInput").value = s.embed_model;
    }
    if (typeof s.min_score === "number" && document.activeElement !== $("minScoreInput")) {
      $("minScoreInput").value = s.min_score;
    }

    $("ollamaModeDesc").textContent = useOllama
      ? `Aktif (LLM Ollama: ${s.ollama_model || "-"})`
      : `Nonaktif (Mode ${s.fallback_provider || "extractive"} — cepat & hemat CPU)`;

    const st = s.ollama_status || {};
    const models = st.models || [];
    if (!st.reachable) {
      $("ollamaStatusBadge").textContent = "Ollama: Tidak terjangkau / starting";
      $("ollamaStatusBadge").className = "badge badge-muted";
    } else if (models.length === 0) {
      $("ollamaStatusBadge").textContent = "Ollama: Aktif (model sedang/belum diunduh)";
      $("ollamaStatusBadge").className = "badge badge-info";
    } else {
      $("ollamaStatusBadge").textContent = `Ollama: Siap (${models.length} model)`;
      $("ollamaStatusBadge").className = "badge badge-success";
    }

    if (models.length > 0) {
      $("ollamaInstalledChips").innerHTML =
        `<span class="chip-label">Model terpasang:</span>` +
        models.map((m) => `<button type="button" class="chip ollama-model-chip" data-model="${escapeHtml(m)}">${escapeHtml(m)}</button>`).join("");
      document.querySelectorAll(".ollama-model-chip").forEach((c) => {
        c.addEventListener("click", () => {
          const m = c.dataset.model || "";
          if (m.includes("embed")) {
            $("embedModelInput").value = m;
          } else {
            $("ollamaModelInput").value = m;
          }
        });
      });
    } else {
      $("ollamaInstalledChips").innerHTML = `<span class="muted-text">Belum ada model selesai diunduh di volume Ollama.</span>`;
    }
  }

  async function saveRuntimeSettings(payload) {
    const res = await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (data.settings) syncSettingsUI(data.settings);
    await loadHealth();
    return data;
  }

  $("useOllamaQuickCheck").addEventListener("change", async () => {
    await saveRuntimeSettings({ use_ollama: $("useOllamaQuickCheck").checked });
  });

  $("useSemanticCheck").addEventListener("change", async () => {
    await saveRuntimeSettings({ use_semantic_rerank: $("useSemanticCheck").checked });
  });

  $("useOllamaToggle").addEventListener("change", () => {
    const checked = $("useOllamaToggle").checked;
    $("ollamaModeDesc").textContent = checked
      ? `Aktif (klik Simpan Pengaturan untuk menerapkan)`
      : `Nonaktif (klik Simpan Pengaturan untuk menerapkan)`;
  });

  $("btnSaveSettings").addEventListener("click", async () => {
    $("btnSaveSettings").disabled = true;
    $("settingsFeedback").textContent = "Menyimpan pengaturan secara persisten...";
    try {
      const data = await saveRuntimeSettings({
        use_ollama: $("useOllamaToggle").checked,
        ollama_model: $("ollamaModelInput").value.trim(),
        use_semantic_rerank: $("useSemanticToggle").checked,
        embed_model: $("embedModelInput").value.trim(),
        min_score: Number($("minScoreInput").value || 0)
      });
      $("settingsFeedback").textContent = data.success
        ? "Pengaturan tersimpan (persisten di volume /app/data) dan langsung aktif."
        : (data.message || "Gagal menyimpan pengaturan.");
    } catch (err) {
      $("settingsFeedback").textContent = "Error: " + err.message;
    } finally {
      $("btnSaveSettings").disabled = false;
    }
  });

  async function pullModel(modelName, btnEl) {
    if (!modelName) {
      alert("Masukkan nama model terlebih dahulu.");
      return;
    }
    btnEl.disabled = true;
    $("settingsFeedback").textContent = `Mengunduh model '${modelName}' di container Ollama...`;
    try {
      const res = await fetch("/api/ollama/pull", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: modelName })
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.message || "Gagal pull model");
      if (data.settings) syncSettingsUI(data.settings);
      $("settingsFeedback").textContent = `Model '${modelName}' berhasil diunduh dan siap dipakai.`;
    } catch (err) {
      $("settingsFeedback").textContent = "Gagal mengunduh model: " + err.message;
    } finally {
      btnEl.disabled = false;
    }
  }

  $("btnPullOllama").addEventListener("click", () => pullModel($("ollamaModelInput").value.trim(), $("btnPullOllama")));
  $("btnPullEmbed").addEventListener("click", () => pullModel($("embedModelInput").value.trim(), $("btnPullEmbed")));

  document.querySelectorAll(".embed-preset").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("embedModelInput").value = btn.dataset.embed || "";
    });
  });

  async function loadHealth() {
    try {
      const res = await fetch("/health");
      const data = await res.json();
      const nlp = data.nlp_engine || {};
      const nlpOk = nlp.status === "ok";

      $("pillGateway").textContent = nlpOk ? "Gateway + NLP: Sehat" : "NLP Engine: Offline";
      $("pillGateway").className = "pill " + (nlpOk ? "pill-ok" : "pill-err");

      const activeInfo = nlp.active_model_info;
      if (activeInfo) {
        $("pillModel").textContent = `Korpus: ${activeInfo.filename} (${Number(activeInfo.total_docs).toLocaleString()} dok)`;
        $("pillModel").className = "pill pill-ok";
      } else {
        $("pillModel").textContent = "Korpus: Belum ada model";
        $("pillModel").className = "pill pill-muted";
      }

      $("pillQdrant").textContent = nlp.qdrant_ready ? "Qdrant: Ready" : "Qdrant: Offline";
      $("pillQdrant").className = "pill " + (nlp.qdrant_ready ? "pill-ok" : "pill-muted");
      $("pillProvider").textContent = `LLM: ${data.llm_provider} (${data.llm_model})`;

      updateSourceDropdown(nlp.sources || []);
      renderHealthMetrics(data);
    } catch (_) {
      $("pillGateway").textContent = "Gateway: Error";
      $("pillGateway").className = "pill pill-err";
    }
  }

  function renderHealthMetrics(data) {
    const cache = data.cache || {};
    const nlp = data.nlp_engine || {};
    const items = [
      ["Uptime Gateway", `${data.uptime_seconds ?? 0} detik`],
      ["LLM Aktif", `${data.llm_provider} (${data.llm_model})`],
      ["Semantic Rerank", `${data.use_semantic_rerank ? "Aktif" : "Nonaktif"} (${data.embed_model || "-"})`],
      ["Qdrant Vector DB", nlp.qdrant_ready ? "Siap" : "Offline"],
      ["Cache Entries", `${cache.entries ?? 0} / ${cache.max_entries ?? 0}`],
      ["Cache Hit Rate", `${cache.hit_rate_pct ?? 0}% (${cache.hits ?? 0} hit / ${cache.misses ?? 0} miss)`],
      ["Sastrawi & SymSpell", `${nlp.sastrawi_available ? "Aktif" : "Nonaktif"} / ${nlp.symspell_available ? "Aktif" : "Nonaktif"}`],
      ["IndoBERT Tokenizer", nlp.indobert_tokenizer || "-"]
    ];
    $("healthStatsGrid").innerHTML = items.map(([k, v]) => `
      <div class="stat-box">
        <div class="stat-label">${escapeHtml(k)}</div>
        <div class="stat-val">${escapeHtml(v)}</div>
      </div>
    `).join("");

    if (window.Charts) {
      window.Charts.renderCacheDonut($("chartCacheDonut"), cache);
      window.Charts.renderModelsBarChart($("chartModelsBar"), nlp.models_summary || []);
    }
  }

  // RAG Submit with SSE Streaming
  $("ragForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = $("queryInput").value.trim();
    if (!text) return;

    $("ragError").classList.add("hidden");
    $("ragResults").classList.add("hidden");
    $("ragLoading").classList.remove("hidden");
    $("ragLoadingText").textContent = "Menjalankan normalisasi NLP, temu balik hybrid, dan sintesis RAG...";
    $("btnAsk").disabled = true;

    let streamedText = "";

    try {
      const res = await fetch("/api/rag/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          top_k: Number($("topKSelect").value),
          source_filter: $("sourceFilterSelect").value,
          use_normalization: $("useNormCheck").checked,
          remove_stopwords: $("removeStopCheck").checked,
          use_stem_expansion: $("useStemExpCheck").checked,
          hybrid_rerank: $("hybridRerankCheck").checked,
          use_indobert_rerank: $("useIndoBERTCheck").checked,
          use_semantic_rerank: $("useSemanticCheck").checked,
          use_ollama: $("useOllamaQuickCheck").checked
        })
      });

      if (!res.ok) {
        const errJson = await res.json().catch(() => ({}));
        throw new Error(errJson.message || errJson.detail || `HTTP ${res.status}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        let sepIdx;
        while ((sepIdx = buffer.indexOf("\n\n")) !== -1) {
          const rawEvent = buffer.slice(0, sepIdx);
          buffer = buffer.slice(sepIdx + 2);
          handleSSEBlock(rawEvent);
        }
      }
      loadHealth();
    } catch (err) {
      $("ragError").textContent = err.message;
      $("ragError").classList.remove("hidden");
    } finally {
      $("ragLoading").classList.add("hidden");
      $("btnAsk").disabled = false;
    }

    function handleSSEBlock(block) {
      let eventName = "message";
      let dataStr = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataStr += line.slice(5).trim();
      }
      if (!dataStr) return;

      let payload;
      try {
        payload = JSON.parse(dataStr);
      } catch (_) {
        return;
      }

      if (eventName === "error") {
        throw new Error(payload.message || "Streaming error");
      } else if (eventName === "context") {
        $("ragLoading").classList.add("hidden");
        renderRAGContext(payload);
        $("answerBody").innerHTML = `<span class="muted-text">Sedang menghasilkan jawaban terverifikasi...</span>`;
      } else if (eventName === "token") {
        streamedText += payload.token || "";
        $("answerBody").innerHTML = highlightCitations(streamedText);
      } else if (eventName === "done") {
        renderRAGContext(payload);
        const finalText = (payload.answer && payload.answer.text) || streamedText;
        $("answerBody").innerHTML = highlightCitations(finalText);
      }
    }
  });

  function renderRAGContext(data) {
    const ans = data.answer || {};
    const ir = data.ir || {};

    $("badgeProvider").textContent = `${ans.provider || "-"} (${ans.model || "-"})`;
    $("badgeConfidence").textContent = `Keyakinan: ${ans.confidence || "-"}`;

    const rerankModes = [];
    if (ir.qdrant_used) rerankModes.push("Qdrant Hybrid");
    if (data.semantic_rerank && !ir.qdrant_used) rerankModes.push("Ollama Semantic");
    if (data.indobert_used) rerankModes.push("IndoBERT Subword");
    if (data.hybrid_rerank) rerankModes.push("Char N-gram");
    $("badgeRerank").textContent = rerankModes.length ? rerankModes.join(" + ") : "Lexical TF-IDF";

    $("badgeCache").textContent = data.cache_hit ? "Cache: HIT" : "Cache: MISS";
    $("badgeCache").className = "badge " + (data.cache_hit ? "badge-success" : "badge-muted");
    $("badgeLatency").textContent = `Total ${data.total_ms || 0} ms (Ret ${data.retrieval_ms || 0} ms | Sem ${data.semantic_ms || 0} ms)`;

    const stems = data.stem_expansion_terms || [];
    const contribChips = [
      { label: "1. Slang/SymSpell", on: Boolean(data.use_normalization) },
      { label: "2. Stopword Query", on: Boolean(data.remove_stopwords) },
      { label: stems.length ? `3. Sastrawi Stem (+${stems.join(", ")})` : "3. Sastrawi Stem", on: Boolean(data.use_stem_expansion) },
      { label: "4. TF-IDF Bigram", on: true },
      { label: "5. IndoBERT WordPiece", on: Boolean(data.indobert_used) },
      { label: "6. Char N-gram", on: Boolean(data.hybrid_rerank) },
      { label: ir.qdrant_used ? "7. Qdrant Vector" : "7. Ollama Semantic", on: Boolean(data.semantic_rerank || ir.qdrant_used) },
      { label: `8. Generator: ${ans.provider || "-"}`, on: true }
    ];
    $("pipelineContribBar").innerHTML = contribChips
      .map((c) => `<span class="contrib-chip ${c.on ? "contrib-chip-on" : ""}">${escapeHtml(c.label)}</span>`)
      .join("");

    if (ans.warning) {
      $("answerWarning").textContent = ans.warning;
      $("answerWarning").classList.remove("hidden");
    } else {
      $("answerWarning").classList.add("hidden");
    }

    $("queryMeta").innerHTML = `
      Model aktif: <strong>${escapeHtml(ir.model_name || "-")}</strong> (${Number(ir.total_docs || 0).toLocaleString()} chunk) &bull;
      Query final: <code>${escapeHtml(data.expanded_query || data.search_query || data.normalized_text || data.raw_text)}</code>
    `;

    const docs = ir.search_results || [];
    $("docsCountInfo").textContent = `${docs.length} dokumen lolos ambang relevansi`;
    if (docs.length === 0) {
      $("retrievedList").innerHTML = `<div class="muted-text">Tidak ada dokumen memenuhi ambang skor relevansi.</div>`;
    } else {
      $("retrievedList").innerHTML = docs.map((d) => {
        const meta = d.metadata || {};
        const srcTag = meta.source
          ? `<span class="source-chip">${escapeHtml(meta.source)}${meta.page ? ` • Hal. ${meta.page}` : ""}</span>`
          : "";
        return `
          <div class="doc-item">
            <div class="doc-item-head">
              <div><strong>Peringkat #${d.rank} &bull; Doc #${d.doc_id}</strong>${srcTag}</div>
              <span>Skor: <strong>${d.score}%</strong> (Lex: ${d.lexical_score}%${d.indobert_score ? ` | IndoBERT: ${d.indobert_score}%` : ""} | Char: ${d.char_score}%${d.semantic_score ? ` | Sem: ${d.semantic_score}%` : ""}${d.dense_score ? ` | Qdrant: ${d.dense_score}%` : ""})</span>
            </div>
            <p>${escapeHtml(d.text)}</p>
          </div>
        `;
      }).join("");
    }

    if (window.Charts) {
      window.Charts.renderScoreBreakdownChart($("chartScoreBreakdown"), docs);
      window.Charts.renderTfidfBarChart($("chartTfidf"), ir.table || []);
      window.Charts.renderLatencyChart($("chartLatency"), data);
    }

    const tableRows = ir.table || [];
    $("tfidfTableBody").innerHTML = tableRows.map((row) => `
      <tr>
        <td><strong>${escapeHtml(row.term)}</strong></td>
        <td>${row.tf}</td>
        <td>${Number(row.df).toLocaleString()}</td>
        <td>${row.df_percent}%</td>
        <td><code>${row.idf}</code></td>
        <td><strong>${row.tfidf}</strong></td>
        <td>${escapeHtml(row.kategori)}</td>
        <td>${(row.postings || []).map((p) => `<span class="posting-chip">D${p.doc_id}: ${p.weight}</span>`).join("") || "-"}</td>
      </tr>
    `).join("");

    const steps = data.pipeline_steps || [];
    $("pipelineTableBody").innerHTML = steps.map((s) => `
      <tr>
        <td><strong>${escapeHtml(s.stage)}</strong></td>
        <td>${escapeHtml(s.description)}</td>
        <td><code>${escapeHtml(s.output)}</code></td>
      </tr>
    `).join("");

    $("ragResults").classList.remove("hidden");
  }

  // Models & Corpus Management
  async function loadModels() {
    try {
      const res = await fetch("/api/models");
      const data = await res.json();
      const models = data.models || {};
      const active = data.active_model;

      updateSourceDropdown(data.sources || []);

      const entries = Object.entries(models);
      $("modelSelect").innerHTML = entries.map(([name, info]) => `
        <option value="${escapeHtml(name)}" ${name === active ? "selected" : ""}>
          ${escapeHtml(name)} (${Number(info.total_docs).toLocaleString()} dok)
        </option>
      `).join("");

      $("modelsTableBody").innerHTML = entries.map(([name, info]) => {
        const runs = Number(info.runs_count || (Array.isArray(info.training_history) ? info.training_history.length : 0));
        return `
        <tr>
          <td><code>${escapeHtml(name)}</code></td>
          <td>${Number(info.total_docs).toLocaleString()}</td>
          <td>${Number(info.vocab_size).toLocaleString()}</td>
          <td>${info.qdrant_indexed ? '<span class="badge badge-success">Terindeks</span>' : '<span class="badge badge-muted">Stage-2 Only</span>'}</td>
          <td>${info.file_size_mb} MB</td>
          <td>${escapeHtml(info.updated_at)}</td>
          <td>${name === active ? '<span class="badge badge-success">AKTIF</span>' : '<span class="badge badge-muted">Tersedia</span>'}</td>
          <td>
            <div class="action-cell">
              <button type="button" class="btn btn-secondary btn-sm" data-detail="${escapeHtml(name)}">Detail Proses (${runs})</button>
              <button type="button" class="btn btn-danger btn-sm" data-del="${escapeHtml(name)}">Hapus</button>
            </div>
          </td>
        </tr>
      `;
      }).join("");

      document.querySelectorAll("[data-detail]").forEach((btn) => {
        btn.addEventListener("click", () => openProcessDetailModal(btn.dataset.detail));
      });
      document.querySelectorAll("[data-del]").forEach((btn) => {
        btn.addEventListener("click", () => deleteModel(btn.dataset.del));
      });
    } catch (err) {
      console.error("Failed loading models:", err);
    }
  }

  $("btnSwitchModel").addEventListener("click", async () => {
    const target = $("modelSelect").value;
    if (!target) return;
    await fetch("/api/switch-model", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target_model: target })
    });
    loadModels();
    loadHealth();
  });

  async function deleteModel(name) {
    if (!confirm(`Hapus model '${name}'?`)) return;
    const res = await fetch("/api/delete-model", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target_model: name })
    });
    const data = await res.json();
    alert(data.message || "Selesai");
    loadModels();
    loadHealth();
  }

  document.querySelectorAll("input[name='train_mode']").forEach((r) => {
    r.addEventListener("change", () => {
      $("modelNameWrap").style.display = r.value === "append" && r.checked ? "none" : "block";
    });
  });

  function renderRunReportInto(kpisEl, stageChartEl, rowsChartEl, stageTableEl, rep) {
    if (!rep) return;
    const kpis = [
      ["Total Durasi Proses", `${Number(rep.total_duration_sec || 0).toFixed(2)} detik`],
      ["Baris Input -> Ditambahkan", `${Number(rep.input_rows || 0).toLocaleString()} -> +${Number(rep.added_rows || 0).toLocaleString()}`],
      ["Duplikat / Pendek", `${Number(rep.duplicate_skipped || 0).toLocaleString()} dup / ${Number(rep.short_skipped || 0).toLocaleString()} pendek`],
      ["Total Dokumen & Ukuran", `${Number(rep.total_docs_after || 0).toLocaleString()} dok (${rep.model_size_mb || 0} MB • ${rep.ngram_mode || "-"})`]
    ];
    kpisEl.innerHTML = kpis.map(([k, v]) => `
      <div class="stat-box">
        <div class="stat-label">${escapeHtml(k)}</div>
        <div class="stat-val">${escapeHtml(v)}</div>
      </div>
    `).join("");

    if (window.Charts) {
      window.Charts.renderTrainingStageChart(stageChartEl, rep.stages || []);
      window.Charts.renderTrainingRowsChart(rowsChartEl, rep);
    }

    stageTableEl.innerHTML = (rep.stages || []).map((s) => `
      <tr>
        <td><strong>${escapeHtml(s.stage)}</strong></td>
        <td>${Number(s.duration_sec || 0).toFixed(3)} detik</td>
        <td>${Number(s.percent || 0).toFixed(1)}%</td>
      </tr>
    `).join("");
  }

  function renderPostUploadReport(rep) {
    if (!rep) return;
    $("postUploadBadge").textContent = `Run #${rep.run_number || 1} • ${String(rep.mode || "new").toUpperCase()} • ${rep.source_file || "-"}`;
    renderRunReportInto(
      $("postUploadKpis"),
      $("chartUploadStages"),
      $("chartUploadRows"),
      $("postUploadStageTable"),
      rep
    );
    $("postUploadReportCard").classList.remove("hidden");
    $("postUploadReportCard").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  async function openProcessDetailModal(modelName) {
    $("modalModelTitle").textContent = `Detail Proses: ${modelName}`;
    $("modalModelSubtitle").textContent = "Memuat riwayat pelatihan & append...";
    $("modalEmptyHistory").classList.add("hidden");
    $("modalHistoryContent").classList.add("hidden");
    $("processDetailModal").classList.remove("hidden");

    try {
      const res = await fetch(`/api/model-history/${encodeURIComponent(modelName)}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || data.message || "Gagal memuat detail proses");

      const info = data.model_info || {};
      const history = Array.isArray(data.training_history) ? data.training_history : [];
      $("modalModelSubtitle").textContent = `${Number(info.total_docs || 0).toLocaleString()} dokumen • ${Number(info.vocab_size || 0).toLocaleString()} kosakata • ${info.file_size_mb || 0} MB • ${history.length} riwayat proses`;

      if (history.length === 0) {
        $("modalEmptyHistory").classList.remove("hidden");
        return;
      }

      $("modalHistoryContent").classList.remove("hidden");
      if (window.Charts) {
        window.Charts.renderTrainingHistoryChart($("chartModalHistory"), history);
      }

      const selectRun = (idx) => {
        const rep = history[idx];
        document.querySelectorAll("#modalRunPills button").forEach((b, bi) => {
          b.className = bi === idx ? "chip chip-active" : "chip";
        });
        renderRunReportInto(
          $("modalRunKpis"),
          $("chartModalStages"),
          $("chartModalRows"),
          $("modalStageTable"),
          rep
        );
      };

      $("modalRunPills").innerHTML = history.map((h, idx) => `
        <button type="button" class="chip" data-run-idx="${idx}">
          Run #${h.run_number || idx + 1} (${String(h.mode || "new").toUpperCase()}) • ${escapeHtml(h.source_file || "-")} • ${Number(h.total_duration_sec || 0).toFixed(1)}s
        </button>
      `).join("");

      document.querySelectorAll("#modalRunPills button").forEach((btn) => {
        btn.addEventListener("click", () => selectRun(Number(btn.dataset.runIdx)));
      });

      selectRun(history.length - 1);
    } catch (err) {
      $("modalModelSubtitle").textContent = "Gagal memuat: " + err.message;
      $("modalEmptyHistory").classList.remove("hidden");
    }
  }

  $("btnCloseDetailModal").addEventListener("click", () => {
    $("processDetailModal").classList.add("hidden");
  });
  $("processDetailModal").addEventListener("click", (e) => {
    if (e.target === $("processDetailModal")) {
      $("processDetailModal").classList.add("hidden");
    }
  });

  $("trainForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = $("corpusFile").files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append("corpus_file", file);
    const mode = document.querySelector("input[name='train_mode']:checked").value;
    formData.append("train_mode", mode);
    formData.append("model_name", $("modelNameInput").value.trim());
    formData.append("chunk_size", $("chunkSizeInput").value || "500");
    formData.append("chunk_overlap", $("chunkOverlapInput").value || "100");

    $("btnTrain").disabled = true;
    $("postUploadReportCard").classList.add("hidden");
    $("trainProgressBox").classList.remove("hidden");
    $("trainStatusText").textContent = "Mengunggah & memproses dokumen...";
    $("trainPercentText").textContent = "0%";
    $("trainProgressFill").style.width = "0%";

    try {
      const res = await fetch("/api/train-start", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || data.message || "Gagal memulai training");
      trainPoll = setInterval(pollTrainProgress, 700);
    } catch (err) {
      alert(err.message);
      $("btnTrain").disabled = false;
      $("trainProgressBox").classList.add("hidden");
    }
  });

  async function pollTrainProgress() {
    try {
      const res = await fetch("/api/train-progress");
      const data = await res.json();
      $("trainStatusText").textContent = data.status || "";
      $("trainPercentText").textContent = `${data.percent ?? 0}%`;
      $("trainProgressFill").style.width = `${data.percent ?? 0}%`;

      if (!data.is_training) {
        clearInterval(trainPoll);
        trainPoll = null;
        $("btnTrain").disabled = false;
        if (data.error) {
          alert("Training gagal: " + data.error);
        } else if (Number(data.percent || 0) < 100) {
          alert("Training terhenti sebelum selesai (kemungkinan engine restart / batas memori). Cek docker logs uas-nlp-engine.");
        } else {
          if (data.last_report) {
            renderPostUploadReport(data.last_report);
          }
          loadModels();
          loadHealth();
        }
      }
    } catch (err) {
      console.error("Polling error:", err);
    }
  }

  // Evaluation Tab
  $("evalCasesInput").value = JSON.stringify(DEFAULT_EVAL_CASES, null, 2);

  $("btnRunEval").addEventListener("click", async () => {
    let cases;
    try {
      cases = JSON.parse($("evalCasesInput").value);
      if (!Array.isArray(cases)) throw new Error("Harus berupa array JSON");
    } catch (err) {
      alert("Format JSON kasus uji tidak valid: " + err.message);
      return;
    }

    $("btnRunEval").disabled = true;
    $("evalResults").classList.add("hidden");
    $("evalLoading").classList.remove("hidden");

    try {
      const res = await fetch("/api/eval/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          cases,
          top_k: Number($("topKSelect").value || 5),
          compare_ollama: $("evalCompareOllama").checked
        })
      });
      const report = await res.json();
      if (!res.ok) throw new Error(report.message || "Gagal menjalankan evaluasi");
      renderEvalReport(report);
    } catch (err) {
      alert(err.message);
    } finally {
      $("evalLoading").classList.add("hidden");
      $("btnRunEval").disabled = false;
    }
  });

  function renderEvalReport(rep) {
    const kpis = [
      [`Context Hit@${rep.top_k}`, `${rep.context_hit_rate_pct}%`],
      ["Mean Reciprocal Rank (MRR)", `${rep.mrr}`],
      ["Citation Grounding Rate", `${rep.citation_rate_pct}%`],
      ["Avg Retrieval / Extractive", `${rep.avg_retrieval_ms} ms / ${rep.avg_extractive_ms} ms${rep.avg_ollama_ms ? ` (Ollama ${rep.avg_ollama_ms} ms)` : ""}`]
    ];
    $("evalKpiGrid").innerHTML = kpis.map(([k, v]) => `
      <div class="stat-box">
        <div class="stat-label">${escapeHtml(k)}</div>
        <div class="stat-val">${escapeHtml(v)}</div>
      </div>
    `).join("");

    $("evalTableBody").innerHTML = (rep.cases || []).map((c) => `
      <tr>
        <td>${escapeHtml(c.query)}</td>
        <td>${c.hit ? '<span class="badge badge-success">HIT</span>' : '<span class="badge badge-muted">MISS</span>'}</td>
        <td><strong>${c.reciprocal_rank}</strong></td>
        <td>${c.top_score}%</td>
        <td>${c.cited_correctly ? '<span class="badge badge-success">Valid</span>' : '<span class="badge badge-muted">-</span>'}</td>
        <td>Ret ${c.retrieval_ms} ms${c.ollama_ms ? `<br>Ollama ${c.ollama_ms} ms` : ""}</td>
        <td>${escapeHtml(c.top_doc_snippet)}${c.ollama_snippet ? `<br><small class="muted-text"><strong>Ollama:</strong> ${escapeHtml(c.ollama_snippet)}</small>` : ""}</td>
      </tr>
    `).join("");

    $("evalResults").classList.remove("hidden");
    if (window.Charts) {
      window.Charts.renderEvalCharts($("chartEvalQuality"), $("chartEvalCases"), rep);
    }
  }

  $("btnRefreshHealth").addEventListener("click", () => {
    loadHealth();
    loadSettings();
  });
  $("btnClearCache").addEventListener("click", async () => {
    await fetch("/api/cache/clear", { method: "POST" });
    loadHealth();
  });

  loadHealth();
  loadSettings();
})();
