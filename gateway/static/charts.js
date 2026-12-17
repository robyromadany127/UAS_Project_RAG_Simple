(() => {
  function esc(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function emptyState(container, msg) {
    if (!container) return;
    container.innerHTML = `<div class="chart-empty">${esc(msg)}</div>`;
  }

  function renderScoreBreakdownChart(container, docs) {
    if (!container) return;
    if (!Array.isArray(docs) || docs.length === 0) {
      emptyState(container, "Belum ada dokumen terambil untuk divisualisasikan.");
      return;
    }

    const rowH = 68;
    const width = 560;
    const padL = 82;
    const padR = 48;
    const barMaxW = width - padL - padR;
    const height = 38 + docs.length * rowH;

    const series = [
      { key: "score", label: "Skor Akhir", color: "#2563eb" },
      { key: "lexical_score", label: "Lexical TF-IDF", color: "#0ea5e9" },
      { key: "indobert_score", label: "IndoBERT Subword", color: "#8b5cf6" },
      { key: "char_score", label: "Char N-gram", color: "#f59e0b" },
      { key: "semantic_or_dense", label: "Semantic/Qdrant", color: "#10b981" }
    ];

    let rowsSvg = "";
    docs.forEach((d, idx) => {
      const y0 = 32 + idx * rowH;
      const semVal = Number(d.semantic_score || d.dense_score || 0);
      const vals = {
        score: Number(d.score || 0),
        lexical_score: Number(d.lexical_score || 0),
        indobert_score: Number(d.indobert_score || 0),
        char_score: Number(d.char_score || 0),
        semantic_or_dense: semVal
      };

      rowsSvg += `<text x="4" y="${y0 + 14}" class="svg-label-bold">#${d.rank} Doc ${d.doc_id}</text>`;
      rowsSvg += `<line x1="${padL}" y1="${y0 + rowH - 8}" x2="${width - 10}" y2="${y0 + rowH - 8}" stroke="#e2e8f0" stroke-width="1"/>`;

      series.forEach((s, si) => {
        const v = Math.max(0, Math.min(100, vals[s.key]));
        const w = Math.max(v > 0 ? 3 : 0, (v / 100) * barMaxW);
        const by = y0 + si * 11;
        rowsSvg += `
          <rect x="${padL}" y="${by}" width="${barMaxW}" height="8" rx="3" fill="#f1f5f9"/>
          <rect x="${padL}" y="${by}" width="${w.toFixed(1)}" height="8" rx="3" fill="${s.color}">
            <title>Doc #${d.doc_id} • ${s.label}: ${v.toFixed(2)}%</title>
          </rect>
          <text x="${padL + barMaxW + 6}" y="${by + 7}" class="svg-val-xs">${v.toFixed(1)}%</text>
        `;
      });
    });

    const legend = series.map((s) =>
      `<span class="legend-item"><i style="background:${s.color}"></i>${esc(s.label)}</span>`
    ).join("");

    container.innerHTML = `
      <div class="chart-legend">${legend}</div>
      <svg viewBox="0 0 ${width} ${height}" class="chart-svg">
        <text x="${padL}" y="16" class="svg-axis">0%</text>
        <text x="${padL + barMaxW / 2 - 12}" y="16" class="svg-axis">50%</text>
        <text x="${padL + barMaxW - 22}" y="16" class="svg-axis">100%</text>
        ${rowsSvg}
      </svg>
    `;
  }

  function renderTfidfBarChart(container, tableRows) {
    if (!container) return;
    if (!Array.isArray(tableRows) || tableRows.length === 0) {
      emptyState(container, "Belum ada term query untuk diplot.");
      return;
    }

    const rows = tableRows.slice(0, 10);
    const width = 520;
    const padL = 115;
    const padR = 64;
    const barMaxW = width - padL - padR;
    const rowH = 30;
    const height = 28 + rows.length * rowH;

    const maxTfidf = Math.max(0.1, ...rows.map((r) => Number(r.tfidf || 0)));
    const catColors = {
      "Kata Kunci Utama": "#2563eb",
      "Informatif": "#10b981",
      "Umum (High DF)": "#f59e0b",
      "Di luar Kosakata (OOV)": "#94a3b8"
    };

    let bars = "";
    rows.forEach((r, idx) => {
      const y = 22 + idx * rowH;
      const val = Number(r.tfidf || 0);
      const w = Math.max(val > 0 ? 4 : 2, (val / maxTfidf) * barMaxW);
      const color = catColors[r.kategori] || "#64748b";
      const termLabel = r.term.length > 14 ? r.term.slice(0, 13) + "…" : r.term;

      bars += `
        <text x="4" y="${y + 14}" class="svg-label">${esc(termLabel)}</text>
        <rect x="${padL}" y="${y + 3}" width="${barMaxW}" height="15" rx="4" fill="#f1f5f9"/>
        <rect x="${padL}" y="${y + 3}" width="${w.toFixed(1)}" height="15" rx="4" fill="${color}">
          <title>${esc(r.term)} | TF-IDF: ${val.toFixed(4)} | IDF: ${r.idf} | DF: ${r.df} (${r.kategori})</title>
        </rect>
        <text x="${padL + barMaxW + 6}" y="${y + 14}" class="svg-val-xs">${val.toFixed(3)}</text>
      `;
    });

    const legend = Object.entries(catColors).map(([k, c]) =>
      `<span class="legend-item"><i style="background:${c}"></i>${esc(k)}</span>`
    ).join("");

    container.innerHTML = `
      <div class="chart-legend">${legend}</div>
      <svg viewBox="0 0 ${width} ${height}" class="chart-svg">${bars}</svg>
    `;
  }

  function renderLatencyChart(container, data) {
    if (!container) return;
    const items = [
      { label: "Retrieval Python", val: Number(data.retrieval_ms || 0), color: "#0ea5e9" },
      { label: "Semantic Rerank", val: Number(data.semantic_ms || 0), color: "#8b5cf6" },
      { label: "LLM Generation", val: Number(data.generation_ms || 0), color: "#10b981" },
      { label: "Total End-to-End", val: Number(data.total_ms || 0), color: "#2563eb" }
    ];
    const maxVal = Math.max(1, ...items.map((i) => i.val));
    const width = 460;
    const padL = 128;
    const padR = 72;
    const barMaxW = width - padL - padR;
    const rowH = 30;
    const height = 16 + items.length * rowH;

    let svg = "";
    items.forEach((it, idx) => {
      const y = 10 + idx * rowH;
      const w = Math.max(it.val > 0 ? 4 : 0, (it.val / maxVal) * barMaxW);
      svg += `
        <text x="4" y="${y + 15}" class="svg-label">${esc(it.label)}</text>
        <rect x="${padL}" y="${y + 4}" width="${barMaxW}" height="15" rx="4" fill="#f1f5f9"/>
        <rect x="${padL}" y="${y + 4}" width="${w.toFixed(1)}" height="15" rx="4" fill="${it.color}">
          <title>${esc(it.label)}: ${it.val.toFixed(2)} ms</title>
        </rect>
        <text x="${padL + barMaxW + 8}" y="${y + 15}" class="svg-val-xs">${it.val.toFixed(2)} ms</text>
      `;
    });

    const badge = data.cache_hit
      ? `<div class="muted-text" style="margin-bottom:6px;">Mode <strong>Cache HIT</strong> aktif (respons disajikan instan dari memori Go).</div>`
      : "";
    container.innerHTML = `${badge}<svg viewBox="0 0 ${width} ${height}" class="chart-svg">${svg}</svg>`;
  }

  function renderCacheDonut(container, cacheStats) {
    if (!container) return;
    const hits = Number((cacheStats && cacheStats.hits) || 0);
    const misses = Number((cacheStats && cacheStats.misses) || 0);
    const total = hits + misses;

    const r = 46;
    const c = 2 * Math.PI * r;
    const hitPct = total > 0 ? (hits / total) : 0;
    const hitDash = (hitPct * c).toFixed(2);
    const hitRate = total > 0 ? (hitPct * 100).toFixed(1) : "0.0";

    container.innerHTML = `
      <div class="donut-wrap">
        <svg viewBox="0 0 120 120" width="120" height="120">
          <circle cx="60" cy="60" r="${r}" fill="none" stroke="#e2e8f0" stroke-width="14"/>
          <circle cx="60" cy="60" r="${r}" fill="none" stroke="#10b981" stroke-width="14"
            stroke-dasharray="${hitDash} ${c.toFixed(2)}" transform="rotate(-90 60 60)"/>
          <text x="60" y="57" text-anchor="middle" class="svg-label-bold">${hitRate}%</text>
          <text x="60" y="72" text-anchor="middle" class="svg-axis">Hit Rate</text>
        </svg>
        <div class="donut-legend">
          <div><span class="legend-item"><i style="background:#10b981"></i>Cache Hits: <strong>${hits}</strong></span></div>
          <div><span class="legend-item"><i style="background:#cbd5e1"></i>Cache Misses: <strong>${misses}</strong></span></div>
          <div class="muted-text" style="margin-top:4px;">Total Query: ${total} &bull; Entries: ${(cacheStats && cacheStats.entries) || 0}</div>
        </div>
      </div>
    `;
  }

  function renderModelsBarChart(container, modelsSummary) {
    if (!container) return;
    if (!Array.isArray(modelsSummary) || modelsSummary.length === 0) {
      emptyState(container, "Belum ada model korpus di registry.");
      return;
    }

    const rows = modelsSummary.slice(0, 6);
    const maxDocs = Math.max(1, ...rows.map((m) => Number(m.total_docs || 0)));
    const width = 460;
    const padL = 155;
    const padR = 78;
    const barMaxW = width - padL - padR;
    const rowH = 30;
    const height = 16 + rows.length * rowH;

    let svg = "";
    rows.forEach((m, idx) => {
      const y = 10 + idx * rowH;
      const docs = Number(m.total_docs || 0);
      // Use log scale when corpus sizes span 10 docs vs 1,000,000 docs
      const ratio = Math.log10(docs + 1) / Math.log10(maxDocs + 1);
      const w = Math.max(4, ratio * barMaxW);
      const label = m.filename.length > 20 ? m.filename.slice(0, 19) + "…" : m.filename;

      svg += `
        <text x="4" y="${y + 15}" class="svg-label">${esc(label)}</text>
        <rect x="${padL}" y="${y + 4}" width="${barMaxW}" height="15" rx="4" fill="#f1f5f9"/>
        <rect x="${padL}" y="${y + 4}" width="${w.toFixed(1)}" height="15" rx="4" fill="#2563eb">
          <title>${esc(m.filename)}: ${docs.toLocaleString()} dokumen | ${Number(m.vocab_size || 0).toLocaleString()} vocab | ${m.file_size_mb} MB</title>
        </rect>
        <text x="${padL + barMaxW + 6}" y="${y + 15}" class="svg-val-xs">${docs.toLocaleString()} dok</text>
      `;
    });

    container.innerHTML = `
      <div class="muted-text" style="margin-bottom:6px;">Skala logaritmik agar korpus kecil (10 dok) &amp; besar (~1 jt dok) terbaca seimbang.</div>
      <svg viewBox="0 0 ${width} ${height}" class="chart-svg">${svg}</svg>
    `;
  }

  function renderEvalCharts(qualityContainer, caseContainer, report) {
    if (qualityContainer) {
      const metrics = [
        { label: `Context Hit@${report.top_k}`, val: Number(report.context_hit_rate_pct || 0), color: "#10b981" },
        { label: "MRR (x100%)", val: Number(report.mrr || 0) * 100, color: "#2563eb" },
        { label: "Citation Grounding", val: Number(report.citation_rate_pct || 0), color: "#8b5cf6" }
      ];
      const width = 460;
      const padL = 140;
      const padR = 54;
      const barMaxW = width - padL - padR;
      const rowH = 34;
      const height = 14 + metrics.length * rowH;

      let svg = "";
      metrics.forEach((m, idx) => {
        const y = 8 + idx * rowH;
        const v = Math.max(0, Math.min(100, m.val));
        const w = Math.max(v > 0 ? 4 : 0, (v / 100) * barMaxW);
        svg += `
          <text x="4" y="${y + 16}" class="svg-label">${esc(m.label)}</text>
          <rect x="${padL}" y="${y + 4}" width="${barMaxW}" height="18" rx="4" fill="#f1f5f9"/>
          <rect x="${padL}" y="${y + 4}" width="${w.toFixed(1)}" height="18" rx="4" fill="${m.color}"/>
          <text x="${padL + barMaxW + 8}" y="${y + 17}" class="svg-val-xs">${v.toFixed(1)}%</text>
        `;
      });
      qualityContainer.innerHTML = `<svg viewBox="0 0 ${width} ${height}" class="chart-svg">${svg}</svg>`;
    }

    if (caseContainer) {
      const cases = report.cases || [];
      if (cases.length === 0) {
        emptyState(caseContainer, "Tidak ada kasus uji.");
        return;
      }
      const maxMs = Math.max(10, ...cases.map((c) => Math.max(Number(c.retrieval_ms || 0), Number(c.ollama_ms || 0))));
      const width = 480;
      const padL = 135;
      const padR = 76;
      const barMaxW = width - padL - padR;
      const rowH = 36;
      const height = 24 + cases.length * rowH;

      let svg = "";
      cases.forEach((c, idx) => {
        const y = 16 + idx * rowH;
        const retW = Math.max(3, (Number(c.retrieval_ms || 0) / maxMs) * barMaxW);
        const qLabel = c.query.length > 18 ? c.query.slice(0, 17) + "…" : c.query;
        svg += `
          <text x="4" y="${y + 13}" class="svg-label">${esc(qLabel)}</text>
          <rect x="${padL}" y="${y + 3}" width="${barMaxW}" height="10" rx="3" fill="#f1f5f9"/>
          <rect x="${padL}" y="${y + 3}" width="${retW.toFixed(1)}" height="10" rx="3" fill="#0ea5e9">
            <title>Retrieval: ${c.retrieval_ms} ms | RR: ${c.reciprocal_rank}</title>
          </rect>
          <text x="${padL + barMaxW + 6}" y="${y + 12}" class="svg-val-xs">${c.retrieval_ms} ms</text>
        `;
        if (c.ollama_ms) {
          const olW = Math.max(3, (Number(c.ollama_ms) / maxMs) * barMaxW);
          svg += `
            <rect x="${padL}" y="${y + 16}" width="${olW.toFixed(1)}" height="9" rx="3" fill="#8b5cf6">
              <title>Ollama LLM: ${c.ollama_ms} ms</title>
            </rect>
            <text x="${padL + barMaxW + 6}" y="${y + 24}" class="svg-val-xs">${c.ollama_ms} ms</text>
          `;
        }
      });

      const legend = `
        <div class="chart-legend">
          <span class="legend-item"><i style="background:#0ea5e9"></i>Retrieval (ms)</span>
          <span class="legend-item"><i style="background:#8b5cf6"></i>Ollama LLM (ms, bila dibanding)</span>
        </div>
      `;
      caseContainer.innerHTML = `${legend}<svg viewBox="0 0 ${width} ${height}" class="chart-svg">${svg}</svg>`;
    }
  }

  function renderTrainingStageChart(container, stages) {
    if (!container) return;
    if (!Array.isArray(stages) || stages.length === 0) {
      emptyState(container, "Belum ada catatan durasi tahapan untuk proses ini.");
      return;
    }

    const maxSec = Math.max(0.01, ...stages.map((s) => Number(s.duration_sec || 0)));
    const width = 500;
    const padL = 185;
    const padR = 92;
    const barMaxW = width - padL - padR;
    const rowH = 30;
    const height = 16 + stages.length * rowH;
    const colors = ["#0ea5e9", "#6366f1", "#2563eb", "#8b5cf6", "#10b981", "#f59e0b"];

    let svg = "";
    stages.forEach((s, idx) => {
      const y = 10 + idx * rowH;
      const dur = Number(s.duration_sec || 0);
      const pct = Number(s.percent || 0);
      const w = Math.max(dur > 0 ? 4 : 0, (dur / maxSec) * barMaxW);
      const label = s.stage.length > 26 ? s.stage.slice(0, 25) + "…" : s.stage;
      const color = colors[idx % colors.length];

      svg += `
        <text x="4" y="${y + 15}" class="svg-label">${esc(label)}</text>
        <rect x="${padL}" y="${y + 4}" width="${barMaxW}" height="15" rx="4" fill="#f1f5f9"/>
        <rect x="${padL}" y="${y + 4}" width="${w.toFixed(1)}" height="15" rx="4" fill="${color}">
          <title>${esc(s.stage)}: ${dur.toFixed(3)} detik (${pct}%)</title>
        </rect>
        <text x="${padL + barMaxW + 6}" y="${y + 15}" class="svg-val-xs">${dur.toFixed(2)}s (${pct}%)</text>
      `;
    });

    container.innerHTML = `<svg viewBox="0 0 ${width} ${height}" class="chart-svg">${svg}</svg>`;
  }

  function renderTrainingRowsChart(container, report) {
    if (!container || !report) {
      emptyState(container, "Belum ada ringkasan baris data.");
      return;
    }

    const items = [
      { label: "Total Baris Input", val: Number(report.input_rows || 0), color: "#2563eb" },
      { label: "Baris Baru Ditambahkan", val: Number(report.added_rows || 0), color: "#10b981" },
      { label: "Duplikat Diabaikan", val: Number(report.duplicate_skipped || 0), color: "#f59e0b" },
      { label: "Teks < 2 Kata", val: Number(report.short_skipped || 0), color: "#94a3b8" }
    ];
    const maxVal = Math.max(1, ...items.map((i) => i.val));
    const width = 460;
    const padL = 152;
    const padR = 78;
    const barMaxW = width - padL - padR;
    const rowH = 30;
    const height = 16 + items.length * rowH;

    let svg = "";
    items.forEach((it, idx) => {
      const y = 10 + idx * rowH;
      const w = Math.max(it.val > 0 ? 4 : 0, (it.val / maxVal) * barMaxW);
      svg += `
        <text x="4" y="${y + 15}" class="svg-label">${esc(it.label)}</text>
        <rect x="${padL}" y="${y + 4}" width="${barMaxW}" height="15" rx="4" fill="#f1f5f9"/>
        <rect x="${padL}" y="${y + 4}" width="${w.toFixed(1)}" height="15" rx="4" fill="${it.color}">
          <title>${esc(it.label)}: ${it.val.toLocaleString()} baris</title>
        </rect>
        <text x="${padL + barMaxW + 6}" y="${y + 15}" class="svg-val-xs">${it.val.toLocaleString()}</text>
      `;
    });

    container.innerHTML = `<svg viewBox="0 0 ${width} ${height}" class="chart-svg">${svg}</svg>`;
  }

  function renderTrainingHistoryChart(container, history) {
    if (!container) return;
    if (!Array.isArray(history) || history.length === 0) {
      emptyState(container, "Belum ada riwayat multi-run untuk model ini.");
      return;
    }

    const maxSec = Math.max(0.1, ...history.map((h) => Number(h.total_duration_sec || 0)));
    const maxDocs = Math.max(1, ...history.map((h) => Number(h.total_docs_after || 0)));
    const width = 560;
    const padL = 148;
    const padR = 115;
    const barMaxW = width - padL - padR;
    const rowH = 38;
    const height = 28 + history.length * rowH;

    let svg = "";
    history.forEach((run, idx) => {
      const y = 20 + idx * rowH;
      const dur = Number(run.total_duration_sec || 0);
      const docs = Number(run.total_docs_after || 0);
      const wDur = Math.max(dur > 0 ? 4 : 0, (dur / maxSec) * barMaxW);
      const wDocs = Math.max(docs > 0 ? 4 : 0, (docs / maxDocs) * barMaxW);
      const tag = `Run #${run.run_number || idx + 1} (${String(run.mode || "new").toUpperCase()})`;

      svg += `
        <text x="4" y="${y + 12}" class="svg-label-bold">${esc(tag)}</text>
        <rect x="${padL}" y="${y + 2}" width="${barMaxW}" height="9" rx="3" fill="#f1f5f9"/>
        <rect x="${padL}" y="${y + 2}" width="${wDur.toFixed(1)}" height="9" rx="3" fill="#8b5cf6">
          <title>${esc(tag)} • Durasi: ${dur.toFixed(2)}s | File: ${esc(run.source_file)}</title>
        </rect>
        <text x="${padL + barMaxW + 6}" y="${y + 10}" class="svg-val-xs">${dur.toFixed(2)}s</text>

        <rect x="${padL}" y="${y + 14}" width="${barMaxW}" height="9" rx="3" fill="#f1f5f9"/>
        <rect x="${padL}" y="${y + 14}" width="${wDocs.toFixed(1)}" height="9" rx="3" fill="#10b981">
          <title>${esc(tag)} • Total Kumulatif: ${docs.toLocaleString()} dok (+${Number(run.added_rows || 0).toLocaleString()})</title>
        </rect>
        <text x="${padL + barMaxW + 6}" y="${y + 22}" class="svg-val-xs">${docs.toLocaleString()} dok</text>
      `;
    });

    const legend = `
      <div class="chart-legend">
        <span class="legend-item"><i style="background:#8b5cf6"></i>Total Durasi Proses (detik)</span>
        <span class="legend-item"><i style="background:#10b981"></i>Total Dokumen Kumulatif</span>
      </div>
    `;
    container.innerHTML = `${legend}<svg viewBox="0 0 ${width} ${height}" class="chart-svg">${svg}</svg>`;
  }

  window.Charts = {
    renderScoreBreakdownChart,
    renderTfidfBarChart,
    renderLatencyChart,
    renderCacheDonut,
    renderModelsBarChart,
    renderEvalCharts,
    renderTrainingStageChart,
    renderTrainingRowsChart,
    renderTrainingHistoryChart
  };
})();
