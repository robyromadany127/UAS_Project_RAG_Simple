"""TF-IDF corpus training (TXT/CSV/JSON/PDF/DOCX + chunking), Qdrant indexing, and hybrid retrieval."""

import csv
import gc
import json
import os
import re
import threading
import time
from collections import Counter
from typing import Any, Dict, Iterator, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import nlp_pipeline
import vector_store

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.environ.get(
    "MODELS_DIR", os.path.abspath(os.path.join(BASE_DIR, "..", "models"))
)
DATA_DIR = os.environ.get(
    "DATA_DIR", os.path.abspath(os.path.join(BASE_DIR, "..", "data"))
)
RAW_CORPUS_DIR = os.path.join(DATA_DIR, "raw_corpus")
TEMPLATES_DIR = os.path.join(DATA_DIR, "sample_templates")
REGISTRY_FILE = os.path.join(MODELS_DIR, "model_registry.json")
QDRANT_AUTO_INDEX_MAX_DOCS = int(os.environ.get("QDRANT_AUTO_INDEX_MAX_DOCS", "5000"))

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RAW_CORPUS_DIR, exist_ok=True)
os.makedirs(TEMPLATES_DIR, exist_ok=True)

PROGRESS_STATE: Dict[str, Any] = {
    "is_training": False,
    "percent": 0,
    "status": "Siap",
    "current": 0,
    "total": 0,
    "error": None,
    "model_name": "",
    "docs_count": 0,
    "vocab_count": 0,
    "last_updated": "",
    "last_report": None,
}
_progress_lock = threading.Lock()

URL_REGEX = re.compile(r"https?://\S+|www\.\S+")
HTML_REGEX = re.compile(r"<.*?>")
NON_ALPHANUM_REGEX = re.compile(r"[^a-zA-Z0-9\s]")
WHITESPACE_REGEX = re.compile(r"\s+")

_cached_model_data: Optional[Dict[str, Any]] = None
_cached_model_name: Optional[str] = None
_model_cache_lock = threading.Lock()


def update_progress(
    percent: int,
    status: str,
    current: int = 0,
    total: int = 0,
    error: Optional[str] = None,
    is_training: bool = True,
) -> None:
    """Thread-safe update of background corpus training progress."""
    with _progress_lock:
        PROGRESS_STATE["percent"] = min(100, max(0, int(percent)))
        PROGRESS_STATE["status"] = status
        PROGRESS_STATE["current"] = current
        PROGRESS_STATE["total"] = total
        PROGRESS_STATE["error"] = error
        PROGRESS_STATE["is_training"] = is_training
        PROGRESS_STATE["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")


def get_progress() -> Dict[str, Any]:
    """Return a thread-safe snapshot of current training progress."""
    with _progress_lock:
        return dict(PROGRESS_STATE)


def load_registry() -> Dict[str, Any]:
    """Load model_registry.json or return an empty registry structure."""
    if os.path.exists(REGISTRY_FILE):
        try:
            with open(REGISTRY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    data.setdefault("active_model", None)
                    data.setdefault("models", {})
                    return data
        except Exception:
            pass
    return {"active_model": None, "models": {}}


def save_registry(registry_data: Dict[str, Any]) -> None:
    """Persist model_registry.json cleanly."""
    with open(REGISTRY_FILE, "w", encoding="utf-8") as f:
        json.dump(registry_data, f, indent=2, ensure_ascii=False)


def get_active_model_name() -> Optional[str]:
    """Return the active .joblib filename, falling back to the first existing model."""
    reg = load_registry()
    active = reg.get("active_model")
    if active and os.path.exists(os.path.join(MODELS_DIR, active)):
        return active
    models = sorted(f for f in os.listdir(MODELS_DIR) if f.endswith(".joblib"))
    return models[0] if models else None


def invalidate_model_cache() -> None:
    """Clear the in-memory cached model payload."""
    global _cached_model_data, _cached_model_name
    with _model_cache_lock:
        _cached_model_data = None
        _cached_model_name = None


def get_loaded_model(model_name: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Single-flight load of a .joblib model with in-memory caching and GC before model switch."""
    global _cached_model_data, _cached_model_name

    target_name = model_name or get_active_model_name()
    if not target_name:
        return None

    with _model_cache_lock:
        if _cached_model_data is not None and _cached_model_name == target_name:
            return _cached_model_data

        # Free previous model RAM before unpickling a new large model.
        if _cached_model_data is not None:
            _cached_model_data = None
            _cached_model_name = None
            gc.collect()

        model_path = os.path.join(MODELS_DIR, target_name)
        if os.path.exists(model_path):
            try:
                loaded = joblib.load(model_path)
                _cached_model_data = loaded
                _cached_model_name = target_name
                return loaded
            except Exception as exc:
                print(f"[Error] Gagal memuat model '{target_name}': {exc}")
    return None


def delete_model(model_name: str) -> Tuple[bool, str]:
    """Delete a trained model file, its Qdrant collection, and update model_registry.json."""
    if not model_name:
        return False, "Nama model tidak valid."

    filename = model_name if model_name.endswith(".joblib") else f"{model_name}.joblib"
    safe_name = os.path.basename(filename)
    model_path = os.path.join(MODELS_DIR, safe_name)

    if os.path.exists(model_path):
        try:
            os.remove(model_path)
        except Exception as exc:
            return False, f"Gagal menghapus file model: {exc}"

    vector_store.delete_collection(safe_name)

    registry = load_registry()
    if safe_name in registry.get("models", {}):
        del registry["models"][safe_name]

    if registry.get("active_model") == safe_name:
        remaining = list(registry.get("models", {}).keys())
        registry["active_model"] = remaining[0] if remaining else None

    save_registry(registry)
    invalidate_model_cache()
    return True, f"Model '{safe_name}' berhasil dihapus."


def clean_corpus_text(text: str) -> str:
    """Fast regex preprocessing for large-scale corpus indexing."""
    if not isinstance(text, str) or not text.strip():
        return ""
    text = URL_REGEX.sub(" ", text)
    text = HTML_REGEX.sub(" ", text)
    text = NON_ALPHANUM_REGEX.sub(" ", text)
    text = text.lower()
    return WHITESPACE_REGEX.sub(" ", text).strip()


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 100) -> List[str]:
    """Split long text into overlapping word-boundary chunks; short text remains a single chunk."""
    normalized = WHITESPACE_REGEX.sub(" ", text).strip()
    if not normalized:
        return []
    if chunk_size <= 0 or len(normalized) <= chunk_size:
        return [normalized]

    overlap = max(0, min(chunk_overlap, chunk_size // 2))
    chunks: List[str] = []
    start = 0
    n = len(normalized)

    while start < n:
        end = min(n, start + chunk_size)
        if end < n:
            space_pos = normalized.rfind(" ", start + chunk_size // 2, end)
            if space_pos > start:
                end = space_pos
        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)

    return chunks


def _extract_dict_text(obj: Dict[str, Any]) -> Optional[str]:
    preferred = (
        "text", "kalimat", "dokumen", "content", "isi",
        "abstrak", "title", "judul", "headline", "berita",
    )
    for key in preferred:
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    for val in obj.values():
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _extract_dict_meta(obj: Dict[str, Any], default_source: str) -> Dict[str, Any]:
    source = obj.get("source") or obj.get("sumber") or default_source
    date = obj.get("date") or obj.get("tanggal") or ""
    category = obj.get("category") or obj.get("kategori") or ""
    return {
        "source": str(source).strip() or default_source,
        "date": str(date).strip(),
        "category": str(category).strip(),
    }


def iter_corpus_records(
    file_path: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> Iterator[Dict[str, Any]]:
    """Stream document chunks from .txt, .csv, .json, .jsonl, .pdf, or .docx without holding all dicts in RAM."""
    ext = os.path.splitext(file_path)[1].lower()
    source_name = os.path.basename(file_path)

    def _yield_chunked(
        raw_text: str,
        source: str = source_name,
        page: Optional[int] = None,
        date: str = "",
        category: str = "",
    ) -> Iterator[Dict[str, Any]]:
        for idx, ch in enumerate(chunk_text(raw_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)):
            yield {
                "text": ch,
                "source": source,
                "page": page,
                "chunk_idx": idx,
                "date": date,
                "category": category,
            }

    if ext == ".txt":
        for enc in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                with open(file_path, "r", encoding=enc) as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            yield from _yield_chunked(line)
                break
            except UnicodeDecodeError:
                continue

    elif ext == ".csv":
        for enc in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                with open(file_path, "r", encoding=enc) as f:
                    reader = csv.reader(f)
                    header = next(reader, None)
                    if not header:
                        break
                    text_col_idx = 0
                    found_text_col = False
                    date_col_idx = None
                    cat_col_idx = None
                    src_col_idx = None
                    possible = {
                        "text", "kalimat", "dokumen", "content", "isi",
                        "abstrak", "title", "judul", "headline", "berita",
                    }
                    for idx, col in enumerate(header):
                        cname = col.strip().lower()
                        if cname in possible and not found_text_col:
                            text_col_idx = idx
                            found_text_col = True
                        elif cname in ("date", "tanggal"):
                            date_col_idx = idx
                        elif cname in ("category", "kategori"):
                            cat_col_idx = idx
                        elif cname in ("source", "sumber"):
                            src_col_idx = idx

                    for row in reader:
                        if row and len(row) > text_col_idx:
                            val = row[text_col_idx].strip()
                            if val:
                                dt = row[date_col_idx].strip() if date_col_idx is not None and len(row) > date_col_idx else ""
                                cat = row[cat_col_idx].strip() if cat_col_idx is not None and len(row) > cat_col_idx else ""
                                src = row[src_col_idx].strip() if src_col_idx is not None and len(row) > src_col_idx else source_name
                                yield from _yield_chunked(val, source=src or source_name, date=dt, category=cat)
                break
            except UnicodeDecodeError:
                continue

    elif ext in (".json", ".jsonl"):
        is_jsonl = False
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                first_line = f.readline().strip()
                if first_line.startswith("{") and first_line.endswith("}"):
                    is_jsonl = True
        except Exception:
            pass

        if is_jsonl:
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            val = _extract_dict_text(obj)
                            if val:
                                meta = _extract_dict_meta(obj, source_name)
                                yield from _yield_chunked(val, source=meta["source"], date=meta["date"], category=meta["category"])
                    except Exception:
                        continue
        else:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        for item in data:
                            if isinstance(item, str) and item.strip():
                                yield from _yield_chunked(item.strip())
                            elif isinstance(item, dict):
                                val = _extract_dict_text(item)
                                if val:
                                    meta = _extract_dict_meta(item, source_name)
                                    yield from _yield_chunked(val, source=meta["source"], date=meta["date"], category=meta["category"])
            except Exception as exc:
                print(f"[Error] Gagal membaca JSON: {exc}")

    elif ext == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(file_path)
            for page_num, page in enumerate(reader.pages, start=1):
                page_text = (page.extract_text() or "").strip()
                if page_text:
                    yield from _yield_chunked(page_text, source=source_name, page=page_num)
        except Exception as exc:
            print(f"[Error] Gagal membaca PDF: {exc}")

    elif ext == ".docx":
        try:
            from docx import Document

            doc = Document(file_path)
            blocks: List[str] = []
            for para in doc.paragraphs:
                if para.text.strip():
                    blocks.append(para.text.strip())
            for table in doc.tables:
                for row in table.rows:
                    cells = [c.text.strip() for c in row.cells if c.text.strip()]
                    if cells:
                        blocks.append(" | ".join(cells))
            if blocks:
                full_text = "\n".join(blocks)
                yield from _yield_chunked(full_text, source=source_name)
        except Exception as exc:
            print(f"[Error] Gagal membaca DOCX: {exc}")


def read_corpus_file(
    file_path: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> List[Dict[str, Any]]:
    """Materialize streamed corpus records into a list."""
    return list(iter_corpus_records(file_path, chunk_size=chunk_size, chunk_overlap=chunk_overlap))


def _doc_meta_at(model: Dict[str, Any], doc_idx: int) -> Dict[str, Any]:
    """Return metadata for doc_idx without materializing a million-item list for uniform corpora."""
    meta = model.get("doc_metadata")
    if isinstance(meta, list) and 0 <= doc_idx < len(meta):
        return meta[doc_idx]
    sources = model.get("sources")
    default_src = (sources[0] if isinstance(sources, list) and sources else None) or model.get("model_name") or "korpus"
    return {"source": default_src, "page": None, "chunk_idx": 0, "date": "", "category": ""}


def _get_doc_metadata_list(model: Dict[str, Any]) -> List[Dict[str, Any]]:
    meta = model.get("doc_metadata")
    if isinstance(meta, list) and len(meta) == len(model.get("original_docs", [])):
        return meta
    sources = model.get("sources")
    default_src = (sources[0] if isinstance(sources, list) and sources else None) or model.get("model_name") or "korpus"
    return [
        {"source": default_src, "page": None, "chunk_idx": 0, "date": "", "category": ""}
        for _ in range(len(model.get("original_docs", [])))
    ]


def get_model_sources(model: Optional[Dict[str, Any]]) -> List[str]:
    if not model:
        return []
    sources = model.get("sources")
    if isinstance(sources, list):
        return sources
    meta_list = _get_doc_metadata_list(model)
    return sorted({m.get("source", "") for m in meta_list if m.get("source")})


def get_model_history(model_name: str) -> Optional[Dict[str, Any]]:
    """Return stored model metadata and multi-run training/append telemetry history."""
    filename = model_name if model_name.endswith(".joblib") else f"{model_name}.joblib"
    safe_name = os.path.basename(filename)
    registry = load_registry()
    info = registry.get("models", {}).get(safe_name)
    if not info:
        return None
    return {
        "filename": safe_name,
        "model_info": info,
        "training_history": info.get("training_history", []),
    }


def _finalize_stages(stage_timings: List[Tuple[str, float]], total_sec: float) -> List[Dict[str, Any]]:
    denom = total_sec if total_sec > 0 else 1.0
    out: List[Dict[str, Any]] = []
    for name, dur in stage_timings:
        if dur <= 0:
            continue
        out.append({
            "stage": name,
            "duration_sec": round(dur, 3),
            "percent": round((dur / denom) * 100.0, 1),
        })
    return out


def train_corpus_job(
    file_path: str,
    model_name: str,
    mode: str = "new",
    target_model_name: Optional[str] = None,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> bool:
    """Stream-ingest corpus, optimize RAM for 1M+ rows, record per-stage timings, and save .joblib + Qdrant."""
    t_job_start = time.perf_counter()
    stage_timings: List[Tuple[str, float]] = []

    try:
        with _progress_lock:
            PROGRESS_STATE["last_report"] = None

        # Free cached inference model RAM before allocating large training matrices.
        invalidate_model_cache()
        gc.collect()

        file_size_mb = round(os.path.getsize(file_path) / (1024 * 1024), 2) if os.path.exists(file_path) else 0.0
        source_basename = os.path.basename(file_path)
        update_progress(5, f"Membaca & membersihkan '{source_basename}' secara streaming...", 0, 0, is_training=True)

        t0 = time.perf_counter()
        seen_cleaned = set()
        cleaned_docs: List[str] = []
        original_docs: List[str] = []
        doc_metadata: List[Dict[str, Any]] = []
        has_rich_meta = False
        seen_sources = set()

        input_rows = 0
        short_skipped = 0
        dup_in_input = 0

        for rec in iter_corpus_records(file_path, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            input_rows += 1
            doc_text = rec["text"]
            cleaned = clean_corpus_text(doc_text)
            if len(cleaned.split()) < 2:
                short_skipped += 1
            elif cleaned in seen_cleaned:
                dup_in_input += 1
            else:
                seen_cleaned.add(cleaned)
                cleaned_docs.append(cleaned)
                original_docs.append(doc_text)
                src = rec.get("source", source_basename)
                pg = rec.get("page")
                dt = rec.get("date", "")
                cat = rec.get("category", "")
                seen_sources.add(src)
                if pg is not None or dt or cat or len(seen_sources) > 1 or src != source_basename:
                    has_rich_meta = True
                doc_metadata.append({
                    "source": src,
                    "page": pg,
                    "chunk_idx": rec.get("chunk_idx", 0),
                    "date": dt,
                    "category": cat,
                })

            if input_rows % 25000 == 0:
                pct = min(38, 6 + (input_rows // 50000))
                update_progress(
                    pct,
                    f"Membaca & membersihkan ({input_rows:,} baris, {len(cleaned_docs):,} unik)...",
                    input_rows,
                    0,
                )

        del seen_cleaned
        if not has_rich_meta:
            doc_metadata = []
        gc.collect()

        stage_timings.append(("1. Membaca, Chunking & Pembersihan", time.perf_counter() - t0))

        if input_rows == 0:
            update_progress(
                0,
                "File korpus kosong, terenkripsi, atau format tidak dikenali.",
                error="Data kosong",
                is_training=False,
            )
            return False

        if not cleaned_docs:
            update_progress(
                0,
                "Tidak ada chunk dokumen valid setelah pembersihan teks.",
                error="Teks tidak valid",
                is_training=False,
            )
            return False

        valid_unique_input = len(cleaned_docs)
        added_rows = valid_unique_input
        dup_append = 0

        safe_name = os.path.basename(
            model_name if model_name.endswith(".joblib") else f"{model_name}.joblib"
        )
        final_model_filename = safe_name
        append_summary_msg = ""
        existing_history: List[Dict[str, Any]] = []

        if mode == "append":
            t_app = time.perf_counter()
            base_model_file = target_model_name or get_active_model_name()
            if base_model_file:
                base_path = os.path.join(MODELS_DIR, base_model_file)
                registry_snapshot = load_registry()
                existing_history = list(
                    registry_snapshot.get("models", {}).get(base_model_file, {}).get("training_history", [])
                )
                if os.path.exists(base_path):
                    update_progress(
                        42,
                        f"Memuat model dasar '{base_model_file}' dan mengecek duplikasi...",
                    )
                    existing = joblib.load(base_path)
                    old_docs = existing.get("original_docs", [])
                    old_cleaned = existing.get("cleaned_docs", [])
                    old_has_rich = isinstance(existing.get("doc_metadata"), list) and len(existing.get("doc_metadata", [])) == len(old_docs)
                    existing_seen = set(old_cleaned)

                    new_cleaned: List[str] = []
                    new_orig: List[str] = []
                    new_meta: List[Dict[str, Any]] = []

                    for idx_row, (c_doc, o_doc) in enumerate(zip(cleaned_docs, original_docs)):
                        if c_doc not in existing_seen:
                            existing_seen.add(c_doc)
                            new_cleaned.append(c_doc)
                            new_orig.append(o_doc)
                            if has_rich_meta or old_has_rich:
                                m_item = doc_metadata[idx_row] if doc_metadata else {
                                    "source": source_basename, "page": None, "chunk_idx": 0, "date": "", "category": ""
                                }
                                new_meta.append(m_item)
                        else:
                            dup_append += 1

                    del existing_seen
                    added_rows = len(new_cleaned)

                    if not new_cleaned:
                        stage_timings.append(("2. Penggabungan Append & Dedup", time.perf_counter() - t_app))
                        total_sec = time.perf_counter() - t_job_start
                        old_info = registry_snapshot.get("models", {}).get(base_model_file, {})
                        vocab_sz = len(existing.get("feature_names", []))
                        run_report = {
                            "run_id": f"run_{int(time.time())}",
                            "run_number": len(existing_history) + 1,
                            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "mode": "append",
                            "source_file": source_basename,
                            "file_size_mb": file_size_mb,
                            "input_rows": input_rows,
                            "valid_unique_rows": valid_unique_input,
                            "added_rows": 0,
                            "duplicate_skipped": dup_in_input + dup_append,
                            "short_skipped": short_skipped,
                            "total_docs_after": len(old_cleaned),
                            "vocab_size_after": vocab_sz,
                            "ngram_mode": old_info.get("ngram_mode", "unchanged"),
                            "qdrant_indexed": old_info.get("qdrant_indexed", False),
                            "model_size_mb": old_info.get("file_size_mb", 0),
                            "total_duration_sec": round(total_sec, 3),
                            "stages": _finalize_stages(stage_timings, total_sec),
                        }
                        existing_history.append(run_report)
                        if base_model_file in registry_snapshot.get("models", {}):
                            registry_snapshot["models"][base_model_file]["training_history"] = existing_history
                            save_registry(registry_snapshot)

                        msg = (
                            f"Tidak ada data baru ditambahkan: Seluruh {valid_unique_input:,} "
                            f"chunk sudah ada di model '{base_model_file}'."
                        )
                        with _progress_lock:
                            PROGRESS_STATE.update({
                                "is_training": False,
                                "percent": 100,
                                "status": msg,
                                "model_name": base_model_file,
                                "docs_count": len(old_cleaned),
                                "vocab_count": vocab_sz,
                                "error": None,
                                "last_report": run_report,
                            })
                        return True

                    if has_rich_meta or old_has_rich:
                        old_meta = _get_doc_metadata_list(existing)
                        doc_metadata = old_meta + new_meta
                        has_rich_meta = True
                    else:
                        doc_metadata = []

                    cleaned_docs = old_cleaned + new_cleaned
                    original_docs = old_docs + new_orig
                    seen_sources.update(existing.get("sources", []))
                    final_model_filename = base_model_file
                    append_summary_msg = (
                        f"Ditambahkan {len(new_cleaned):,} chunk baru unik "
                        f"({dup_append:,} duplikat diabaikan)."
                    )
                    del existing
                    gc.collect()
            stage_timings.append(("2. Penggabungan Append & Dedup", time.perf_counter() - t_app))

        total_all = len(cleaned_docs)
        ngram_range_val = (1, 1) if total_all > 200000 else (1, 2)
        ngram_label = "unigram (1,1)" if ngram_range_val == (1, 1) else "bigram (1,2)"
        update_progress(52, f"Menghitung bobot TF-IDF {ngram_label} pada {total_all:,} dokumen...", 0, total_all)

        t_tfidf = time.perf_counter()
        min_df_val = 2 if total_all >= 500 else 1
        max_df_val = 1.0 if total_all <= 10 else 0.98
        max_features_val = 150000 if total_all >= 500000 else None
        vectorizer = TfidfVectorizer(
            min_df=min_df_val,
            max_features=max_features_val,
            max_df=max_df_val,
            ngram_range=ngram_range_val,
            sublinear_tf=True,
            norm="l2",
        )
        dt_matrix = vectorizer.fit_transform(cleaned_docs)
        vocab = vectorizer.vocabulary_
        feature_names = vectorizer.get_feature_names_out()
        idf_weights = vectorizer.idf_
        stage_timings.append(("3. Ekstraksi Matriks TF-IDF", time.perf_counter() - t_tfidf))

        update_progress(68, "Membangun Inverted Index & Posting List...", 0, total_all)
        t_inv = time.perf_counter()
        df_counts = np.bincount(dt_matrix.indices, minlength=len(feature_names))
        doc_freq_map = {feature_names[i]: int(df_counts[i]) for i in range(len(feature_names))}

        inverted_index: Dict[str, List[Dict[str, Any]]] = {}
        csc_mat = dt_matrix.tocsc()
        indptr = csc_mat.indptr
        indices = csc_mat.indices
        data = csc_mat.data

        for col_idx, term in enumerate(feature_names):
            start = indptr[col_idx]
            end = min(start + 50, indptr[col_idx + 1])
            if start < end:
                doc_ids = indices[start:end] + 1
                weights = data[start:end]
                inverted_index[term] = [
                    {"doc_id": int(d), "weight": round(float(w), 4)}
                    for d, w in zip(doc_ids, weights)
                ]
        del csc_mat
        gc.collect()
        stage_timings.append(("4. Pembangunan Inverted Index", time.perf_counter() - t_inv))

        qdrant_indexed = False
        if total_all <= QDRANT_AUTO_INDEX_MAX_DOCS and vector_store.is_qdrant_ready():
            t_qd = time.perf_counter()
            update_progress(76, f"Mengindeks vektor semantik ke Qdrant ({total_all:,} chunk)...", 0, total_all)
            default_src = sorted(seen_sources)[0] if seen_sources else source_basename
            q_docs = [
                {
                    "doc_id": idx + 1,
                    "text": original_docs[idx],
                    **(doc_metadata[idx] if has_rich_meta and idx < len(doc_metadata) else {"source": default_src}),
                }
                for idx in range(total_all)
            ]

            def _on_qdrant_prog(done: int, tot: int) -> None:
                pct = 76 + int((done / max(1, tot)) * 16)
                update_progress(pct, f"Mengindeks Qdrant ({done:,}/{tot:,} vektor)...", done, tot)

            qdrant_indexed, _ = vector_store.index_documents_to_qdrant(
                final_model_filename, q_docs, progress_cb=_on_qdrant_prog
            )
            stage_timings.append(("5. Indexing Vektor Qdrant", time.perf_counter() - t_qd))

        update_progress(94, "Mengompresi dan menyimpan model (.joblib)...", 0, total_all)
        t_save = time.perf_counter()
        unique_sources = sorted(s for s in seen_sources if s) or [source_basename]

        model_payload = {
            "model_name": final_model_filename,
            "vectorizer": vectorizer,
            "feature_names": feature_names,
            "vocab": vocab,
            "idf": idf_weights,
            "doc_freq": doc_freq_map,
            "total_docs": total_all,
            "dt_matrix": dt_matrix,
            "cleaned_docs": cleaned_docs,
            "original_docs": original_docs,
            "doc_metadata": doc_metadata if has_rich_meta else None,
            "sources": unique_sources,
            "qdrant_indexed": qdrant_indexed,
            "inverted_index": inverted_index,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

        save_path = os.path.join(MODELS_DIR, final_model_filename)
        joblib.dump(model_payload, save_path, compress=3)
        stage_timings.append(("6. Kompresi & Simpan Model (.joblib)", time.perf_counter() - t_save))

        model_size_mb = round(os.path.getsize(save_path) / (1024 * 1024), 2)
        total_sec = time.perf_counter() - t_job_start

        history_list = existing_history if mode == "append" else []
        run_report = {
            "run_id": f"run_{int(time.time())}",
            "run_number": len(history_list) + 1,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "mode": mode,
            "source_file": source_basename,
            "file_size_mb": file_size_mb,
            "input_rows": input_rows,
            "valid_unique_rows": valid_unique_input,
            "added_rows": added_rows,
            "duplicate_skipped": dup_in_input + dup_append,
            "short_skipped": short_skipped,
            "total_docs_after": total_all,
            "vocab_size_after": len(feature_names),
            "ngram_mode": ngram_label,
            "qdrant_indexed": qdrant_indexed,
            "model_size_mb": model_size_mb,
            "total_duration_sec": round(total_sec, 3),
            "stages": _finalize_stages(stage_timings, total_sec),
        }
        history_list.append(run_report)

        registry = load_registry()
        registry["active_model"] = final_model_filename
        registry["models"][final_model_filename] = {
            "filename": final_model_filename,
            "total_docs": total_all,
            "vocab_size": len(feature_names),
            "sources": unique_sources,
            "ngram_mode": ngram_label,
            "qdrant_indexed": qdrant_indexed,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "file_size_mb": model_size_mb,
            "training_history": history_list,
        }
        save_registry(registry)

        del model_payload, dt_matrix, vectorizer, cleaned_docs, original_docs, doc_metadata, inverted_index
        invalidate_model_cache()
        gc.collect()

        q_note = " + Qdrant Vector" if qdrant_indexed else ""
        final_status = (
            f"Sukses dalam {total_sec:.1f} dtk! Model '{final_model_filename}' siap "
            f"({total_all:,} dokumen, {len(feature_names):,} fitur{q_note})."
        )
        if mode == "append" and append_summary_msg:
            final_status = f"Sukses dalam {total_sec:.1f} dtk! {append_summary_msg} Total: {total_all:,}{q_note}."

        with _progress_lock:
            PROGRESS_STATE.update({
                "is_training": False,
                "percent": 100,
                "status": final_status,
                "model_name": final_model_filename,
                "docs_count": total_all,
                "vocab_count": run_report["vocab_size_after"],
                "error": None,
                "last_report": run_report,
            })
        return True

    except Exception as exc:
        print(f"[Error Training] {exc}")
        gc.collect()
        update_progress(0, f"Gagal saat training: {exc}", error=str(exc), is_training=False)
        return False


def start_training_in_background(
    file_path: str,
    model_name: str,
    mode: str = "new",
    target_model: Optional[str] = None,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> Tuple[bool, str]:
    """Launch corpus training in a background daemon thread."""
    with _progress_lock:
        if PROGRESS_STATE["is_training"]:
            return False, "Pelatihan sedang berjalan. Harap tunggu hingga selesai."

    t = threading.Thread(
        target=train_corpus_job,
        args=(file_path, model_name, mode, target_model, chunk_size, chunk_overlap),
        daemon=True,
    )
    t.start()
    return True, "Pelatihan berhasil dimulai di background."


def ensure_default_model() -> Optional[str]:
    """Ensure at least one .joblib model exists on disk without eagerly unpickling on startup."""
    active = get_active_model_name()
    if active and os.path.exists(os.path.join(MODELS_DIR, active)):
        return active

    template_txt = os.path.join(TEMPLATES_DIR, "template_corpus.txt")
    if os.path.exists(template_txt):
        print("[Bootstrap] Belum ada model aktif. Melatih default_model.joblib dari template...")
        ok = train_corpus_job(template_txt, "default_model.joblib", mode="new")
        if ok:
            return get_active_model_name()
    return None


def _rerank_candidates_multistage(
    query_cleaned: str,
    candidate_indices: np.ndarray,
    lexical_scores: np.ndarray,
    cleaned_docs: List[str],
    top_k: int,
    use_indobert_rerank: bool = True,
) -> Tuple[List[Tuple[int, float, float, float, float]], bool]:
    """
    Stage-2 Multi-Signal Reranker combining:
    1) Lexical TF-IDF cosine score
    2) IndoBERT WordPiece subword cosine score (when enabled & loaded)
    3) Character N-gram (3-5) cosine score
    Fused via Reciprocal Rank Fusion (RRF) over top candidates.
    Returns (list of (doc_idx, blended_pct, lex_pct, char_pct, indobert_pct), indobert_used).
    """
    cand_texts = [cleaned_docs[i] for i in candidate_indices]
    if not cand_texts:
        return [], False

    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    try:
        cand_mat = char_vec.fit_transform(cand_texts)
        q_char = char_vec.transform([query_cleaned])
        char_sims = cosine_similarity(q_char, cand_mat).flatten()
    except ValueError:
        char_sims = np.zeros(len(candidate_indices), dtype=float)

    indobert_used = bool(use_indobert_rerank and nlp_pipeline.tokenizer is not None)
    indobert_sims = np.zeros(len(candidate_indices), dtype=float)
    if indobert_used:
        try:
            q_subwords = nlp_pipeline.indobert_tokenize_subwords(query_cleaned)
            doc_subwords = [nlp_pipeline.indobert_tokenize_subwords(t) for t in cand_texts]
            if q_subwords and any(doc_subwords):
                sub_vec = TfidfVectorizer(
                    analyzer=lambda toks: toks,
                    lowercase=False,
                    sublinear_tf=True,
                )
                sub_mat = sub_vec.fit_transform(doc_subwords)
                q_sub_vec = sub_vec.transform([q_subwords])
                indobert_sims = cosine_similarity(q_sub_vec, sub_mat).flatten()
            else:
                indobert_used = False
        except Exception:
            indobert_used = False
            indobert_sims = np.zeros(len(candidate_indices), dtype=float)

    lex_rank = {pos: rank + 1 for rank, pos in enumerate(range(len(candidate_indices)))}
    char_order = char_sims.argsort()[::-1]
    char_rank = {int(pos): rank + 1 for rank, pos in enumerate(char_order)}
    sub_order = indobert_sims.argsort()[::-1]
    sub_rank = {int(pos): rank + 1 for rank, pos in enumerate(sub_order)}

    rrf_k = 60.0
    scored = []
    for pos, doc_idx in enumerate(candidate_indices):
        lex_s = float(lexical_scores[doc_idx])
        chr_s = float(char_sims[pos])
        sub_s = float(indobert_sims[pos])
        if lex_s <= 0.01 and chr_s <= 0.05 and sub_s <= 0.05:
            continue

        rrf = (1.0 / (rrf_k + lex_rank[pos])) + (1.0 / (rrf_k + char_rank[pos]))
        if indobert_used:
            rrf += 1.0 / (rrf_k + sub_rank[pos])
            blended = (0.50 * lex_s + 0.30 * sub_s + 0.20 * chr_s) * 100.0
        else:
            blended = (0.65 * lex_s + 0.35 * chr_s) * 100.0

        scored.append((int(doc_idx), blended, lex_s * 100.0, chr_s * 100.0, sub_s * 100.0, rrf))

    scored.sort(key=lambda x: (x[5], x[1]), reverse=True)
    results = [
        (idx, round(blend, 2), round(lex, 2), round(chr_s, 2), round(sub_s, 2))
        for idx, blend, lex, chr_s, sub_s, _ in scored[:top_k]
    ]
    return results, indobert_used


def analyze_query_ir(
    raw_text: str,
    normalized_text: Optional[str] = None,
    model_name: Optional[str] = None,
    top_k: int = 5,
    candidate_k: int = 15,
    hybrid_rerank: bool = True,
    use_indobert_rerank: bool = True,
    source_filter: Optional[str] = None,
    min_score: float = 0.0,
) -> Dict[str, Any]:
    """Run TF-IDF weighting, IndoBERT WordPiece subword rerank, optional Qdrant RRF fusion, and Char N-gram rerank."""
    t0 = time.perf_counter()
    model = get_loaded_model(model_name)
    if not model:
        return {
            "has_model": False,
            "message": "Belum ada model korpus yang dilatih.",
            "table": [],
            "search_results": [],
            "available_sources": [],
            "qdrant_used": False,
            "indobert_used": False,
        }

    active_model_name = model.get("model_name") or get_active_model_name() or ""
    available_sources = get_model_sources(model)
    raw_meta = model.get("doc_metadata")
    has_per_doc_meta = isinstance(raw_meta, list) and len(raw_meta) == len(model.get("original_docs", []))

    query_source = normalized_text if (normalized_text and normalized_text.strip()) else raw_text
    cleaned = clean_corpus_text(query_source)
    words = cleaned.split()
    if not words:
        return {
            "has_model": True,
            "model_name": active_model_name,
            "query_used": "",
            "total_docs": model["total_docs"],
            "vocab_size": len(model["feature_names"]),
            "table": [],
            "search_results": [],
            "available_sources": available_sources,
            "qdrant_used": False,
            "indobert_used": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    vectorizer = model["vectorizer"]
    vocab = model["vocab"]
    feature_names = model["feature_names"]
    idf_arr = model["idf"]
    doc_freq_map = model["doc_freq"]
    inverted_index = model.get("inverted_index", {})
    dt_matrix = model["dt_matrix"]
    cleaned_docs = model.get("cleaned_docs", [])
    original_docs = model.get("original_docs", [])
    total_docs = model["total_docs"]

    word_counts = Counter(words)
    query_vector = vectorizer.transform([cleaned])

    analysis_table = []
    seen = set()
    for w in words:
        if w in seen:
            continue
        seen.add(w)
        tf_local = word_counts[w]
        if w in vocab:
            idx = vocab[w]
            df_val = doc_freq_map.get(w, 0)
            idf_val = float(idf_arr[idx])
            tfidf_score = float(query_vector[0, idx])
            postings = inverted_index.get(w, [])

            if df_val > total_docs * 0.4:
                kategori = "Umum (High DF)"
            elif tfidf_score > 0.35:
                kategori = "Kata Kunci Utama"
            else:
                kategori = "Informatif"
        else:
            df_val = 0
            idf_val = 0.0
            tfidf_score = 0.0
            postings = []
            kategori = "Di luar Kosakata (OOV)"

        analysis_table.append({
            "term": w,
            "tf": tf_local,
            "df": df_val,
            "df_percent": round((df_val / total_docs) * 100, 2) if total_docs > 0 else 0,
            "idf": round(idf_val, 4),
            "tfidf": round(tfidf_score, 4),
            "kategori": kategori,
            "postings": postings[:5],
        })

    analysis_table.sort(key=lambda x: x["tfidf"], reverse=True)

    return_limit = max(max(1, int(top_k)), max(1, min(50, int(candidate_k))))
    src_filter_clean = source_filter.strip() if source_filter else ""

    # 1. Lexical sparse retrieval + Stage-2 Multi-Signal (Char N-gram + IndoBERT WordPiece)
    lexical_map: Dict[int, Dict[str, Any]] = {}
    indobert_used = False
    if query_vector.nnz > 0:
        sims = cosine_similarity(query_vector, dt_matrix).flatten()
        if src_filter_clean:
            if has_per_doc_meta:
                allowed_mask = np.array(
                    [1.0 if raw_meta[i].get("source") == src_filter_clean else 0.0 for i in range(len(sims))],
                    dtype=float,
                )
                sims = sims * allowed_mask
            elif src_filter_clean not in available_sources:
                sims = sims * 0.0

        candidate_n = min(len(sims), max(50, return_limit * 4))
        top_candidates = sims.argsort()[::-1][:candidate_n]

        if (hybrid_rerank or use_indobert_rerank) and cleaned_docs:
            reranked, indobert_used = _rerank_candidates_multistage(
                cleaned,
                top_candidates,
                sims,
                cleaned_docs,
                return_limit,
                use_indobert_rerank=use_indobert_rerank,
            )
            for idx, score_pct, lex_pct, chr_pct, sub_pct in reranked:
                doc_id = idx + 1
                lexical_map[doc_id] = {
                    "doc_id": doc_id,
                    "score": score_pct,
                    "lexical_score": lex_pct,
                    "char_score": chr_pct if hybrid_rerank else 0.0,
                    "indobert_score": sub_pct,
                    "dense_score": 0.0,
                    "text": original_docs[idx] if idx < len(original_docs) else "-",
                    "metadata": _doc_meta_at(model, idx),
                }
        else:
            for idx in top_candidates[:return_limit]:
                score = float(sims[idx])
                if score > 0.01:
                    doc_id = int(idx) + 1
                    lexical_map[doc_id] = {
                        "doc_id": doc_id,
                        "score": round(score * 100, 2),
                        "lexical_score": round(score * 100, 2),
                        "char_score": 0.0,
                        "indobert_score": 0.0,
                        "dense_score": 0.0,
                        "text": original_docs[idx] if idx < len(original_docs) else "-",
                        "metadata": _doc_meta_at(model, idx),
                    }

    # 2. Optional Qdrant dense search + RRF fusion when collection is indexed
    qdrant_used = False
    dense_hits: List[Dict[str, Any]] = []
    if model.get("qdrant_indexed"):
        dense_hits = vector_store.search_qdrant(
            active_model_name,
            raw_text,
            top_k=return_limit,
            source_filter=src_filter_clean or None,
        )
        if dense_hits:
            qdrant_used = True

    search_results: List[Dict[str, Any]] = []
    if qdrant_used:
        lex_order = list(lexical_map.keys())
        lex_ranks = {doc_id: r + 1 for r, doc_id in enumerate(lex_order)}
        dense_ranks = {h["doc_id"]: r + 1 for r, h in enumerate(dense_hits)}
        dense_by_id = {h["doc_id"]: h for h in dense_hits}

        all_ids = set(lex_ranks.keys()) | set(dense_ranks.keys())
        fused: List[Tuple[float, Dict[str, Any]]] = []
        rrf_k = 60.0

        for doc_id in all_ids:
            rrf_score = 0.0
            if doc_id in lex_ranks:
                rrf_score += 1.0 / (rrf_k + lex_ranks[doc_id])
            if doc_id in dense_ranks:
                rrf_score += 1.0 / (rrf_k + dense_ranks[doc_id])

            lex_item = lexical_map.get(doc_id)
            den_item = dense_by_id.get(doc_id)

            lex_pct = lex_item["lexical_score"] if lex_item else 0.0
            chr_pct = lex_item["char_score"] if lex_item else 0.0
            sub_pct = lex_item.get("indobert_score", 0.0) if lex_item else 0.0
            den_pct = round(max(0.0, den_item["score"]) * 100.0, 2) if den_item else 0.0
            combined = round((0.45 * (lex_item["score"] if lex_item else 0.0)) + (0.55 * den_pct), 2)

            if combined < min_score and den_pct < min_score:
                continue

            item = {
                "doc_id": doc_id,
                "score": combined,
                "lexical_score": lex_pct,
                "char_score": chr_pct,
                "indobert_score": sub_pct,
                "dense_score": den_pct,
                "text": (lex_item or den_item)["text"],
                "metadata": (lex_item or den_item).get("metadata", {}),
            }
            fused.append((rrf_score, item))

        fused.sort(key=lambda pair: (pair[0], pair[1]["score"]), reverse=True)
        for rank, (_, item) in enumerate(fused[:return_limit], 1):
            item["rank"] = rank
            search_results.append(item)
    else:
        for rank, item in enumerate(lexical_map.values(), 1):
            if item["score"] >= min_score:
                item["rank"] = rank
                search_results.append(item)

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "has_model": True,
        "model_name": active_model_name,
        "query_used": cleaned,
        "total_docs": total_docs,
        "vocab_size": len(feature_names),
        "table": analysis_table,
        "search_results": search_results,
        "available_sources": available_sources,
        "qdrant_used": qdrant_used,
        "indobert_used": indobert_used,
        "latency_ms": elapsed_ms,
    }
