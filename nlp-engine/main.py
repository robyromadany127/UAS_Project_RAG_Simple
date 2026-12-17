"""FastAPI internal service for NLP preprocessing, PDF/DOCX/TF-IDF/Qdrant training, and hybrid retrieval."""

from contextlib import asynccontextmanager
import os
import re
import shutil
import time
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import engine
import nlp_pipeline
import vector_store


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.ensure_default_model()
    yield


app = FastAPI(
    title="UAS Hybrid RAG - Lean Python NLP Engine",
    version="2.0.0",
    lifespan=lifespan,
)


class RetrieveRequest(BaseModel):
    text: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    candidate_k: int = Field(default=15, ge=1, le=50)
    use_normalization: bool = True
    remove_stopwords: bool = True
    use_stem_expansion: bool = True
    hybrid_rerank: bool = True
    use_indobert_rerank: bool = True
    source_filter: Optional[str] = None
    min_score: float = Field(default=0.0, ge=0.0, le=100.0)
    model_name: Optional[str] = None


class ModelTargetRequest(BaseModel):
    target_model: str = Field(..., min_length=1)


@app.get("/health")
def health():
    registry = engine.load_registry()
    active_name = engine.get_active_model_name()
    active_info = registry.get("models", {}).get(active_name) if active_name else None
    sources = (active_info.get("sources") if active_info else None) or ([active_name] if active_name else [])
    models_summary = [
        {
            "filename": k,
            "total_docs": v.get("total_docs", 0),
            "vocab_size": v.get("vocab_size", 0),
            "file_size_mb": v.get("file_size_mb", 0),
        }
        for k, v in registry.get("models", {}).items()
    ]
    return {
        "status": "ok",
        "service": "nlp-engine",
        "active_model": active_name,
        "active_model_info": active_info,
        "models_summary": models_summary,
        "sources": sources,
        "qdrant_ready": vector_store.is_qdrant_ready(),
        "sastrawi_available": nlp_pipeline.sastrawi_available,
        "symspell_available": nlp_pipeline.sym_spell is not None,
        "slang_entries": len(nlp_pipeline.TYPO_SLANG_DICT),
        "indobert_tokenizer": nlp_pipeline.tokenizer_status,
    }


@app.post("/internal/retrieve")
def internal_retrieve(req: RetrieveRequest):
    raw_text = req.text.strip()
    if not raw_text:
        raise HTTPException(status_code=400, detail="Teks pertanyaan tidak boleh kosong.")

    active_model = engine.get_loaded_model(req.model_name)
    corpus_vocab = set(active_model["vocab"].keys()) if active_model and "vocab" in active_model else None

    (
        pipeline_steps,
        normalized_text,
        search_query_text,
        stemmed_text,
        expanded_query_text,
        added_roots,
    ) = nlp_pipeline.process_nlp_pipeline(
        raw_text,
        extra_valid_words=corpus_vocab,
        remove_stopwords=req.remove_stopwords,
        use_stem_expansion=req.use_stem_expansion,
    )

    if req.use_normalization:
        effective_query = expanded_query_text if req.use_stem_expansion else search_query_text
    elif req.remove_stopwords:
        base_clean = nlp_pipeline.filter_query_stopwords(nlp_pipeline.clean_alnum_text(raw_text))
        if req.use_stem_expansion:
            effective_query, added_roots = nlp_pipeline.expand_query_with_stems(
                base_clean, stemmed_text, corpus_vocab=corpus_vocab
            )
        else:
            effective_query, added_roots = base_clean, []
    else:
        effective_query, added_roots = raw_text, []

    ir = engine.analyze_query_ir(
        raw_text=raw_text,
        normalized_text=effective_query,
        model_name=req.model_name,
        top_k=req.top_k,
        candidate_k=req.candidate_k,
        hybrid_rerank=req.hybrid_rerank,
        use_indobert_rerank=req.use_indobert_rerank,
        source_filter=req.source_filter,
        min_score=req.min_score,
    )

    return {
        "raw_text": raw_text,
        "normalized_text": normalized_text,
        "search_query": search_query_text,
        "expanded_query": effective_query,
        "stem_expansion_terms": added_roots,
        "stemmed_text": stemmed_text,
        "use_normalization": req.use_normalization,
        "remove_stopwords": req.remove_stopwords,
        "use_stem_expansion": req.use_stem_expansion,
        "hybrid_rerank": req.hybrid_rerank,
        "indobert_used": ir.get("indobert_used", False),
        "pipeline_steps": pipeline_steps,
        "ir": ir,
    }


@app.get("/internal/models")
def internal_models():
    registry = engine.load_registry()
    active_name = engine.get_active_model_name()
    active_info = registry.get("models", {}).get(active_name) if active_name else None
    sources = (active_info.get("sources") if active_info else None) or ([active_name] if active_name else [])
    models_out = {}
    for k, v in registry.get("models", {}).items():
        item = dict(v)
        item["runs_count"] = len(v.get("training_history", []))
        models_out[k] = item
    return {
        "active_model": active_name,
        "active_model_info": active_info,
        "sources": sources,
        "qdrant_ready": vector_store.is_qdrant_ready(),
        "models": models_out,
    }


@app.get("/internal/model-history/{model_name}")
def internal_model_history(model_name: str):
    data = engine.get_model_history(model_name)
    if not data:
        raise HTTPException(status_code=404, detail=f"Riwayat model '{model_name}' tidak ditemukan.")
    return data


@app.post("/internal/train-start")
def internal_train_start(
    corpus_file: UploadFile = File(...),
    train_mode: str = Form("new"),
    model_name: str = Form(""),
    chunk_size: int = Form(500),
    chunk_overlap: int = Form(100),
):
    if not corpus_file or not corpus_file.filename:
        raise HTTPException(status_code=400, detail="Tidak ada file korpus yang diunggah.")

    clean_name = model_name.strip() or f"korpus_{time.strftime('%Y%m%d_%H%M%S')}"
    clean_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", clean_name)

    safe_filename = re.sub(r"[^a-zA-Z0-9_.-]", "_", os.path.basename(corpus_file.filename))
    save_path = os.path.join(engine.RAW_CORPUS_DIR, safe_filename)

    with open(save_path, "wb") as out_f:
        shutil.copyfileobj(corpus_file.file, out_f, length=1024 * 1024)

    active_model = engine.get_active_model_name()
    ok, msg = engine.start_training_in_background(
        file_path=save_path,
        model_name=clean_name,
        mode=train_mode,
        target_model=active_model,
        chunk_size=max(150, min(2000, chunk_size)),
        chunk_overlap=max(0, min(500, chunk_overlap)),
    )
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"success": True, "message": msg}


@app.get("/internal/train-progress")
def internal_train_progress():
    return engine.get_progress()


async def _extract_target_model(request: Request) -> Optional[str]:
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        try:
            data = await request.json()
            if isinstance(data, dict):
                return data.get("target_model")
        except Exception:
            return None
    try:
        form = await request.form()
        val = form.get("target_model")
        return str(val) if val is not None else None
    except Exception:
        return None


@app.post("/internal/switch-model")
async def internal_switch_model(request: Request):
    target = await _extract_target_model(request)
    if not target:
        raise HTTPException(status_code=400, detail="target_model wajib diisi.")

    registry = engine.load_registry()
    if target not in registry.get("models", {}):
        raise HTTPException(status_code=404, detail=f"Model '{target}' tidak ditemukan.")

    registry["active_model"] = target
    engine.save_registry(registry)
    engine.invalidate_model_cache()
    return {"success": True, "active_model": target}


@app.post("/internal/delete-model")
async def internal_delete_model(request: Request):
    target = await _extract_target_model(request)
    if not target:
        raise HTTPException(status_code=400, detail="target_model wajib diisi.")

    ok, msg = engine.delete_model(target)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"success": True, "message": msg}


@app.get("/internal/download-template/{fmt}")
def internal_download_template(fmt: str):
    valid_formats = {
        "txt": "template_corpus.txt",
        "csv": "template_corpus.csv",
        "json": "template_corpus.json",
    }
    filename = valid_formats.get(fmt.lower())
    if not filename:
        raise HTTPException(status_code=404, detail="Format template tidak dikenali.")

    file_path = os.path.join(engine.TEMPLATES_DIR, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File template belum tersedia.")

    return FileResponse(path=file_path, filename=filename)
