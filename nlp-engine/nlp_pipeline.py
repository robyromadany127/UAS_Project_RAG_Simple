"""Modular Indonesian NLP preprocessing pipeline where every stage contributes to retrieval."""

import json
import os
import re
from typing import Dict, List, Optional, Tuple

DATA_DIR = os.environ.get(
    "DATA_DIR",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data")),
)
SLANG_FILE = os.path.join(DATA_DIR, "kamus_slang.json")
ENABLE_INDOBERT_TOKENIZER = (
    os.environ.get("ENABLE_INDOBERT_TOKENIZER", "false").lower() == "true"
)
INDOBERT_MODEL_NAME = os.environ.get("INDOBERT_MODEL_NAME", "indolem/indobert-base-uncased")

COMMON_WORDS = {
    "makan", "minum", "tidur", "jalan", "rumah", "sekolah", "kantor", "kerja",
    "buku", "baca", "tulis", "jawa", "sumatera", "indonesia", "kota", "desa",
    "hari", "tahun", "bulan", "waktu", "jam", "orang", "anak", "ibu", "ayah",
    "besar", "kecil", "panjang", "pendek", "tinggi", "rendah", "bagus", "baik",
    "indah", "cantik", "senang", "bahagia", "sedih", "suka", "cinta", "tahu",
    "lihat", "dengar", "bicara", "kata", "nama", "uang", "harga", "pasar",
    "toko", "barang", "banyak", "sedikit", "semua", "ada", "bisa", "harus",
    "pergi", "datang", "pulang", "masuk", "keluar", "duduk", "berdiri", "lari",
    "pagi", "siang", "sore", "malam", "belajar", "pintar", "hebat", "lezat",
    "sehat", "sakit", "dokter", "guru", "murid", "mahasiswa", "dosen",
    "saya", "kamu", "mereka", "kami", "kita", "dia",
}

QUERY_EXTRA_STOPWORDS = {
    "bagaimana", "apa", "apakah", "siapa", "kapan", "dimana", "mengapa",
    "kenapa", "berapa", "tolong", "jelaskan", "sebutkan", "coba", "dong",
    "sih", "nih", "ya", "yah", "tentang", "mengenai", "terhadap", "thd",
}

sastrawi_available = False
stemmer = None
stopword_remover = None
valid_words = set(COMMON_WORDS)
sastrawi_words = set()
stopwords = set()

try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

    stemmer_factory = StemmerFactory()
    stemmer = stemmer_factory.create_stemmer()

    stopword_factory = StopWordRemoverFactory()
    stopword_remover = stopword_factory.create_stop_word_remover()

    sastrawi_words = set(stemmer_factory.get_words())
    stopwords = set(stopword_factory.get_stop_words())
    valid_words = sastrawi_words.union(COMMON_WORDS).union(stopwords)
    sastrawi_available = True
except ImportError:
    pass

sym_spell = None
try:
    from symspellpy import SymSpell, Verbosity

    if valid_words:
        sym_spell = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
        for w in sastrawi_words:
            sym_spell.create_dictionary_entry(w, 1)
        for w in stopwords:
            sym_spell.create_dictionary_entry(w, 500)
        for w in COMMON_WORDS:
            sym_spell.create_dictionary_entry(w, 10000)
except Exception:
    sym_spell = None


def _load_slang_dict() -> Dict[str, str]:
    if os.path.exists(SLANG_FILE):
        try:
            with open(SLANG_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return {str(k).lower(): str(v) for k, v in data.items()}
        except Exception:
            pass
    return {}


TYPO_SLANG_DICT = _load_slang_dict()

tokenizer = None
tokenizer_status = "Dinonaktifkan (ENABLE_INDOBERT_TOKENIZER=false)"
if ENABLE_INDOBERT_TOKENIZER:
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(INDOBERT_MODEL_NAME)
        tokenizer_status = f"Aktif ({INDOBERT_MODEL_NAME})"
    except Exception as exc:
        tokenizer = None
        tokenizer_status = f"Fallback (gagal memuat IndoBERT: {exc})"


def clean_alnum_text(raw_text: str) -> str:
    """Case-fold and strip URLs, HTML tags, and non-alphanumeric symbols."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return ""
    text = re.sub(r"https?://\S+|www\.\S+", " ", raw_text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def correct_spelling_hybrid(
    text: str,
    extra_valid_words: Optional[set] = None,
) -> Tuple[str, List[str]]:
    """Correct slang via kamus_slang.json and typos via SymSpell while protecting corpus terms."""
    if not text.strip():
        return text, []

    corrected_words = []
    corrections_log = []
    protected_vocab = extra_valid_words or set()

    for word in text.split():
        lower_w = word.lower()
        if lower_w in TYPO_SLANG_DICT:
            corr = TYPO_SLANG_DICT[lower_w]
            corrected_words.append(corr)
            corrections_log.append(f"'{word}' -> '{corr}' (Kamus Slang)")
        elif (
            lower_w.isdigit()
            or len(lower_w) <= 3
            or lower_w in protected_vocab
            or lower_w in valid_words
            or (stemmer and stemmer.stem(lower_w) in valid_words)
        ):
            corrected_words.append(word)
        elif sym_spell is not None:
            edit_dist = 1 if len(lower_w) <= 6 else 2
            suggs = sym_spell.lookup(lower_w, Verbosity.CLOSEST, max_edit_distance=edit_dist)
            if suggs and suggs[0].distance > 0:
                corr = suggs[0].term
                corrected_words.append(corr)
                corrections_log.append(f"'{word}' -> '{corr}' (SymSpell)")
            else:
                corrected_words.append(word)
        else:
            corrected_words.append(word)

    return " ".join(corrected_words), corrections_log


def filter_query_stopwords(normalized_text: str) -> str:
    """Remove Sastrawi stopwords and question filler words while preserving content tokens."""
    if not normalized_text.strip():
        return ""
    all_stops = stopwords.union(QUERY_EXTRA_STOPWORDS)
    kept = [w for w in normalized_text.split() if w.lower() not in all_stops]
    return " ".join(kept) if kept else normalized_text


def expand_query_with_stems(
    search_query: str,
    stemmed_text: str,
    corpus_vocab: Optional[set] = None,
) -> Tuple[str, List[str]]:
    """Expand search query with Sastrawi stemmed root words so morphological variants match."""
    base_tokens = search_query.split()
    existing = set(base_tokens)
    added_roots: List[str] = []

    for root in stemmed_text.split():
        r = root.strip().lower()
        if len(r) < 3 or r in existing or r in added_roots:
            continue
        if corpus_vocab is not None and r not in corpus_vocab:
            continue
        added_roots.append(r)

    if not added_roots:
        return search_query, []
    return " ".join(base_tokens + added_roots), added_roots


def indobert_tokenize_subwords(text: str) -> List[str]:
    """Tokenize text into IndoBERT WordPiece subwords (or char 4-gram fallback if disabled)."""
    cleaned = clean_alnum_text(text)
    if not cleaned:
        return []
    if tokenizer is not None:
        try:
            tokens = tokenizer.tokenize(cleaned[:512])
            if tokens:
                return tokens
        except Exception:
            pass

    # Lightweight char 4-gram fallback when IndoBERT tokenizer is disabled
    out: List[str] = []
    for w in cleaned.split():
        if len(w) <= 4:
            out.append(w)
        else:
            out.extend(w[i : i + 4] for i in range(len(w) - 3))
    return out


def normalize_for_search(
    raw_text: str,
    extra_valid_words: Optional[set] = None,
    remove_stopwords: bool = True,
) -> Tuple[str, List[str]]:
    """Normalize query for retrieval, optionally removing question/task stopwords."""
    cleaned = clean_alnum_text(raw_text)
    if not cleaned:
        return "", []
    normalized, corrections = correct_spelling_hybrid(cleaned, extra_valid_words=extra_valid_words)
    if remove_stopwords:
        return filter_query_stopwords(normalized), corrections
    return normalized, corrections


def process_nlp_pipeline(
    raw_text: str,
    extra_valid_words: Optional[set] = None,
    remove_stopwords: bool = True,
    use_stem_expansion: bool = True,
) -> Tuple[List[Dict[str, str]], str, str, str, str, List[str]]:
    """
    Run the 8-stage NLP pipeline where every stage directly drives retrieval:
    Returns (details, normalized_text, search_query_text, stemmed_text, expanded_query_text, added_roots).
    """
    details: List[Dict[str, str]] = []

    details.append({
        "stage": "1. Raw Text",
        "description": "Teks mentah masukan pengguna sebelum mengalami modifikasi apa pun.",
        "output": raw_text,
    })

    case_folded = raw_text.lower()
    details.append({
        "stage": "2. Case Folding",
        "description": "Menyeragamkan seluruh huruf menjadi huruf kecil (lowercase).",
        "output": case_folded,
    })

    cleaned_text = clean_alnum_text(raw_text)
    details.append({
        "stage": "3. Cleaning (Regex)",
        "description": "Menghapus URL, tag HTML, tanda baca, simbol, dan spasi berlebih.",
        "output": cleaned_text,
    })

    normalized_text, corrections = correct_spelling_hybrid(
        cleaned_text, extra_valid_words=extra_valid_words
    )
    catatan = (
        f"Koreksi: {', '.join(corrections)}"
        if corrections
        else "Ejaan baku (tidak ditemukan typo/slang)."
    )
    details.append({
        "stage": "4. Spelling & Slang Correction",
        "description": f"Koreksi typo otomatis (SymSpell) & normalisasi bahasa gaul (Kamus Slang) yang langsung dipakai ke retrieval. [{catatan}]",
        "output": normalized_text,
    })

    if remove_stopwords and normalized_text:
        search_query_text = filter_query_stopwords(normalized_text)
        details.append({
            "stage": "5. Query Stopword & Question Removal",
            "description": "Menghapus kata tanya & kata tugas ('bagaimana', 'apa', 'di', 'yang') agar pencarian fokus ke kata kunci inti.",
            "output": search_query_text,
        })
    else:
        search_query_text = normalized_text
        details.append({
            "stage": "5. Query Stopword & Question Removal",
            "description": "Dilewati sesuai pilihan pengguna.",
            "output": search_query_text,
        })

    if sastrawi_available and stemmer and search_query_text:
        stemmed_text = stemmer.stem(search_query_text)
    else:
        stemmed_text = search_query_text

    if use_stem_expansion and search_query_text:
        expanded_query, added_roots = expand_query_with_stems(
            search_query_text, stemmed_text, corpus_vocab=extra_valid_words
        )
        root_note = (
            f"Ekspansi akar kata aktif ke query: +{added_roots}"
            if added_roots
            else "Kata query sudah berbentuk dasar / sudah tercakup di korpus."
        )
    else:
        expanded_query, added_roots = search_query_text, []
        root_note = "Ekspansi akar kata Sastrawi dinonaktifkan."

    details.append({
        "stage": "6. Stemming & Query Expansion (Sastrawi)",
        "description": f"Mengubah kata berimbuhan menjadi kata dasar & menambahkannya ke query pencarian untuk recall morfologi. [{root_note}]",
        "output": f"{stemmed_text}  =>  Query Final: {expanded_query}",
    })

    if tokenizer and expanded_query:
        try:
            tokens = tokenizer.tokenize(expanded_query[:512])
            token_ids = tokenizer.convert_tokens_to_ids(tokens)
            details.append({
                "stage": "7. IndoBERT Subword Tokenization",
                "description": "Memecah query menjadi token subword WordPiece IndoBERT — langsung dipakai pada Stage-2 Subword Reranking.",
                "output": str(tokens),
            })
            details.append({
                "stage": "8. IndoBERT Token IDs",
                "description": "Konversi token WordPiece menjadi ID kosakata pra-latih IndoBERT.",
                "output": str(token_ids),
            })
        except Exception as exc:
            details.append({
                "stage": "7. IndoBERT Subword Tokenization",
                "description": f"Gagal tokenisasi: {exc}",
                "output": "-",
            })
    else:
        details.append({
            "stage": "7. IndoBERT Subword Tokenization",
            "description": f"Status: {tokenizer_status} (memakai fallback char 4-gram untuk subword rerank).",
            "output": str(indobert_tokenize_subwords(expanded_query)),
        })

    return details, normalized_text, search_query_text, stemmed_text, expanded_query, added_roots
