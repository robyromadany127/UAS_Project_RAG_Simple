# Hybrid RAG Bahasa Indonesia — Go Gateway + Python NLP + Qdrant + Ollama

Sistem **Retrieval-Augmented Generation (RAG)** hybrid berbahasa Indonesia yang menggabungkan gateway Go berkinerja tinggi, mesin prapemrosesan NLP Python, basis data vektor Qdrant, serta model bahasa lokal Ollama dalam satu tumpukan kontainer Docker. Proyek ini dirancang agar dapat dijalankan secara lokal di laptop maupun di-deploy ke VPS dengan HTTPS otomatis melalui Caddy.

---

## Arsitektur Sistem

```text
                    +-------------------------------+
                    |   Browser / Client (HTTP/SSE) |
                    +---------------+---------------+
                                    |
                    [Lokal :8080]   |   [VPS :80 / :443]
                                    v
                    +-------------------------------+
                    |  Caddy v2 (Auto-HTTPS, Ops.)  |
                    +---------------+---------------+
                                    |
                                    v
                    +-------------------------------+
                    |   Go API Gateway & Web UI     |
                    |  - Cache TTL & Rate Limiter   |
                    |  - RRF & Stage-2 Reranker     |
                    |  - SSE Streaming Orchestrator |
                    +-------+---------------+-------+
                            |               |
           +----------------+               +----------------+
           v                                                 v
+-------------------------+                       +-------------------------+
|  Python NLP Engine      |                       |  Ollama Server          |
|  - 8-Stage Indo NLP     |                       |  - LLM: qwen2.5:1.5b    |
|  - Adaptive TF-IDF      |                       |  - Embed: nomic-embed   |
|  - WordPiece Tokenizer  |                       +------------+------------+
|  - Multi-format Loader  |                                    |
+------------+------------+                                    |
             |                                                 |
             +----------------------+   +----------------------+
                                    |   |
                                    v   v
                    +-------------------------------+
                    |   Qdrant Vector Database      |
                    |   (Dense Vector Similarity)   |
                    +-------------------------------+
```

### Komponen Layanan

| Layanan | Container | Teknologi Utama | Ukuran Image (Referensi) | Batas Memori Default |
| :--- | :--- | :--- | :--- | :--- |
| API Gateway & Web UI | `uas-rag-gateway` | Go 1.23 (std lib, zero external deps) | ~18 MB | `128m` |
| Mesin NLP & Retrieval | `uas-nlp-engine` | Python, FastAPI, scikit-learn, Sastrawi, SymSpell | ~661 MB | `${NLP_MEM_LIMIT:-4g}` |
| Vector Database | `uas-rag-qdrant` | Qdrant (`qdrant/qdrant:latest`) | ~205 MB | `512m` |
| Runtime LLM & Embedding | `uas-rag-ollama` | Ollama (`qwen2.5:1.5b` + `nomic-embed-text`) | ~5.13 GB (+ ~1.26 GB model) | Dinamis (sesuai host) |
| Reverse Proxy HTTPS (VPS) | `uas-rag-caddy` | Caddy v2 Alpine (`flush_interval -1`) | ~45 MB | `64m` |

---

## Fitur Utama

1. **Pipeline Prapemrosesan NLP Bahasa Indonesia (8 Tahap)**
   - **Case Folding & Regex Cleaning**: Menyeragamkan huruf kecil dan membersihkan tanda baca/URL/simbol noise.
   - **Normalisasi Slang + SymSpell**: Kamus slang (`data/kamus_slang.json`) serta koreksi typo SymSpell dengan proteksi terhadap akronim (`<= 3` karakter) dan kosakata aktif korpus agar istilah teknis tidak berubah.
   - **Query Stopword & Question Filtering**: Menyaring kata tanya/tugas (`bagaimana`, `apa`, `yang`, `di`, dll.) sehingga bobot retrieval terfokus pada kata kunci inti.
   - **Sastrawi Stemming & Root-Word Expansion**: Mengembalikan kata berimbuhan ke kata dasar bahasa Indonesia.
   - **IndoBERT WordPiece Tokenizer**: Tokenisasi subword berbasis `indolem/indobert-base-uncased` yang di-cache saat build Docker tanpa ketergantungan PyTorch.

2. **True Hybrid Retrieval & Stage-2 Reranking**
   - **Adaptive TF-IDF**: Otomatis memakai `ngram_range=(1, 2)` untuk korpus `<= 200.000` dokumen dan `(1, 1)` untuk korpus skala besar `> 200.000` dokumen guna menjaga penggunaan RAM.
   - **Multi-Signal Scoring**: Menggabungkan skor Lexical TF-IDF, IndoBERT WordPiece, Character N-gram, dan kesamaan vektor Qdrant (`nomic-embed-text`) melalui *Reciprocal Rank Fusion (RRF)*.
   - **Stage-2 Semantic Reranking**: Untuk korpus raksasa, TF-IDF menyaring kandidat teratas secara cepat sebelum dilakukan pemeringkatan ulang semantik.

3. **Ingestion Multi-Format & Audit Latensi Multi-Run**
   - Mendukung upload dokumen **`.pdf`**, **`.docx`**, **`.txt`**, **`.csv`**, **`.json`**, dan **`.jsonl`** secara streaming (hemat memori untuk berkas ratusan megabyte hingga jutaan baris).
   - Mendukung **chunking overlap**, filter sumber/dokumen, mode latih **Replace** (korpus baru) maupun **Append** (menambah data ke model aktif).
   - Menyimpan riwayat setiap sesi pelatihan/penambahan data beserta rincian durasi per tahapan proses di fitur **Detail Proses**.

4. **Mode Jawaban Fleksibel & Streaming Real-Time**
   - **Mode Ollama Lokal (`USE_OLLAMA=true`)**: Sintesis jawaban generatif dengan streaming kata demi kata (Server-Sent Events) via `/api/rag/stream`.
   - **Mode Extractive Grounding (`USE_OLLAMA=false`, default)**: Tetap berjalan 100% offline tanpa memerlukan GPU maupun API key eksternal, menyusun jawaban langsung dari fragmen teratas lengkap dengan sitasi `[Doc #ID | sumber]`.
   - **Dukungan Penyedia Eksternal (Opsional)**: Dapat diarahkan ke Gemini API atau endpoint OpenAI-compatible melalui konfigurasi `.env` tanpa mengubah kode.

5. **Web UI Tertanam, Proteksi Gateway, dan Tab Evaluasi**
   - Seluruh aset frontend (HTML, CSS, JS, dan 10 grafik SVG) tertanam langsung di binary Go menggunakan `embed.FS`.
   - Tersedia 4 tab utama: **Tanya RAG**, **Kelola Korpus & Model**, **Statistik & Grafik**, serta **Evaluasi & Benchmark** (Context Hit@K, MRR, Citation Grounding Rate, dan latensi).
   - Dilengkapi Response Cache berbasis TTL (`CACHE_TTL_SECONDS`) serta Token-Bucket Rate Limiter per IP (`RATE_LIMIT_RPM`).

---

## Kebutuhan Sistem (Minimum & Rekomendasi)

Sesuaikan alokasi sumber daya dengan mode operasi dan ukuran korpus yang akan digunakan:

| Skenario Penggunaan | CPU | RAM Minimum | Disk Kosong | Target Korpus & Catatan |
| :--- | :--- | :--- | :--- | :--- |
| **Minimum — Mode Ringan / VPS** (`USE_OLLAMA=false`, Extractive / API Eksternal) | 2 vCPU | **2 GB** (`NLP_MEM_LIMIT=1536m`) | **5 GB** | Hingga ~100.000 dokumen tanpa container Ollama aktif atau tanpa menjalankan model LLM lokal |
| **Minimum — Mode Lokal Penuh** (`USE_OLLAMA=true`, `qwen2.5:1.5b` + `nomic-embed-text`) | 4 Core | **8 GB** | **12 GB** | Korpus hingga ~500.000 dokumen (Docker Desktop mengalokasikan RAM minimal 6–8 GB untuk VM container) |
| **Rekomendasi — Korpus Skala Besar** (1 Juta+ Dokumen + Ollama Lokal) | 4–8 Core | **16 GB** (`NLP_MEM_LIMIT=4g`) | **20 GB SSD** | Korpus 1 juta+ baris dengan latensi stabil; GPU NVIDIA opsional untuk akselerasi inferensi Ollama |

### Prasyarat Perangkat Lunak

- **Docker Engine >= 24.0** / **Docker Desktop** (Windows, macOS, atau Linux)
- **Docker Compose v2** (`docker compose version`)
- **Git** untuk meng-clone repositori
- **Opsional (untuk pengujian unit tanpa Docker):** Go `>= 1.23` dan Python `>= 3.11`

---

## Cara Instalasi & Menjalankan

### 1. Clone Repositori

```bash
git clone https://github.com/robyromadany127/UAS_Project_RAG_Simple.git
cd UAS_Project_RAG_Simple
```

### 2. Konfigurasi File `.env`

Salin template konfigurasi ke `.env`:

- **Windows (PowerShell / CMD):**
  ```powershell
  Copy-Item .env.example .env
  ```
- **Linux / macOS:**
  ```bash
  cp .env.example .env
  ```

Sesuaikan parameter pada `.env` sesuai kebutuhan perangkat:

| Variabel | Default | Keterangan |
| :--- | :--- | :--- |
| `PORT` | `8080` | Port publik Web UI & API Gateway pada mode lokal |
| `NLP_MEM_LIMIT` | `4g` | Batas RAM container `nlp-engine` (gunakan `1536m` di VPS kecil, `4g` untuk korpus 1jt+ dokumen) |
| `INSTALL_TOKENIZER` | `true` | Memasang paket tokenizer IndoBERT saat build image Python |
| `ENABLE_INDOBERT_TOKENIZER` | `true` | Mengaktifkan sinyal WordPiece IndoBERT dalam pencarian hybrid |
| `USE_OLLAMA` | `false` | Set `true` untuk mengaktifkan jawaban generatif Ollama secara default (dapat juga diubah dari UI) |
| `OLLAMA_MODEL` | `qwen2.5:1.5b` | Nama model LLM yang otomatis diunduh oleh `ollama-init` |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Nama model embedding untuk Qdrant dan reranker semantik |
| `USE_SEMANTIC_RERANK` | `true` | Mengaktifkan Stage-2 semantic reranking pada hasil pencarian |
| `QDRANT_AUTO_INDEX_MAX_DOCS` | `5000` | Batas maksimum jumlah chunk yang diindeks otomatis ke Qdrant saat pelatihan |
| `LLM_PROVIDER` | `extractive` | Fallback saat `USE_OLLAMA=false`: `extractive`, `gemini`, atau `openai` |
| `DOMAIN` | `rag.domainanda.com` | Nama domain untuk sertifikat HTTPS otomatis saat deploy di VPS |

### 3. Jalankan Aplikasi Secara Lokal

Anda dapat menjalankan stack menggunakan skrip helper atau perintah `docker compose` langsung:

- **Windows:** klik ganda `start.bat` atau jalankan lewat PowerShell/CMD:
  ```powershell
  .\start.bat
  ```
- **Linux / macOS:**
  ```bash
  chmod +x start.sh
  ./start.sh
  ```
- **Perintah Docker Compose manual (semua OS):**
  ```bash
  docker compose up -d --build
  ```

> **Catatan startup pertama:**
> 1. Proses build awal akan mengunduh base image dan meng-cache tokenizer `indolem/indobert-base-uncased` ke dalam image `nlp-engine`.
> 2. Container `ollama-init` akan otomatis mengunduh `qwen2.5:1.5b` dan `nomic-embed-text` ke volume persisten `ollama_data` (~1.26 GB). Proses ini hanya terjadi sekali pada startup perdana.
> 3. `nlp-engine` otomatis melakukan bootstrap model awal (`models/default_model.joblib`) dari `data/sample_templates/template_corpus.txt` sehingga aplikasi langsung siap dicoba tanpa menunggu upload manual.

### 4. Verifikasi Layanan Berjalan

Pastikan status seluruh service `healthy` / `running`:

```bash
docker compose ps
```

Lalu buka antarmuka web di browser:
- Web UI: `http://localhost:8080` (atau sesuai nilai `PORT` di `.env`)
- Health Check API: `http://localhost:8080/health`

Untuk menghentikan layanan:
```bash
docker compose down
```

### 5. Deploy ke VPS (Auto-HTTPS dengan Caddy)

Pastikan DNS domain (variabel `DOMAIN` di `.env`) sudah diarahkan ke IP publik VPS serta port `80` dan `443` terbuka di firewall:

```bash
docker compose -f docker-compose.yml -f docker-compose.vps.yml up -d --build
```
Atau menggunakan skrip helper:
```bash
./start.sh --vps
```
Caddy akan menerbitkan sertifikat SSL Let's Encrypt secara otomatis dan menonaktifkan buffering (`flush_interval -1`) agar SSE streaming berjalan lancar.

> **Tips VPS RAM 2 GB:** Bila VPS tidak memakai LLM lokal Ollama, jalankan layanan inti tanpa `ollama` dengan mengatur `USE_OLLAMA=false`, `NLP_MEM_LIMIT=1536m`, dan menjalankan service spesifik: `docker compose -f docker-compose.yml -f docker-compose.vps.yml up -d --build nlp-engine qdrant gateway caddy`.

### 6. Menjalankan Pengujian Lokal (Opsional)

Jika Go (`>= 1.23`) dan Python (`>= 3.11`) terpasang di mesin host:

```bash
cd gateway
go test -v ./...
```
Atau gunakan `make test` di Linux/macOS/WSL.

---

## Format Upload Korpus & Template

Contoh file siap unggah tersedia di folder `data/sample_templates/` dan dapat diunduh langsung dari tab **Kelola Korpus & Model** di Web UI:

- **CSV (`template_corpus.csv`)**: Wajib menggunakan 2 kolom header `id,text`:
  ```csv
  id,text
  1,"Isi dokumen atau paragraf pertama..."
  2,"Isi dokumen atau paragraf kedua..."
  ```
- **TXT (`template_corpus.txt`)**: Satu dokumen per baris (atau format panjang yang otomatis dipotong menggunakan *sliding window chunking*).
- **JSON / JSONL (`template_corpus.json`)**: Array objek berisi field `text` (opsional `id`, `title`, `source`).
- **PDF & DOCX (`.pdf`, `.docx`)**: Teks diekstrak per halaman/paragraf beserta metadata nomor halaman untuk sitasi.

---

## Struktur Direktori

```text
uas_rag_project/
├── Caddyfile                   # Konfigurasi reverse proxy HTTPS & streaming SSE (VPS)
├── LICENSE                     # Lisensi MIT
├── Makefile                    # Target shortcut untuk Docker & pengujian
├── README.md                   # Dokumentasi proyek
├── docker-compose.yml          # Orkestrasi layanan lokal (nlp-engine, qdrant, ollama, gateway)
├── docker-compose.vps.yml      # Override produksi VPS dengan Caddy HTTPS
├── start.bat                   # Skrip launcher satu klik untuk Windows
├── start.sh                    # Skrip launcher untuk Linux/macOS/VPS
├── .env.example                # Contoh konfigurasi variabel lingkungan
├── .gitignore
├── .dockerignore
├── data/
│   ├── kamus_slang.json        # Daftar normalisasi kata tidak baku bahasa Indonesia
│   ├── raw_corpus/             # Direktori penyimpanan korpus unggahan runtime
│   └── sample_templates/       # Contoh korpus CSV, JSON, dan TXT
├── gateway/
│   ├── Dockerfile              # Multi-stage build Alpine Go binary (~18 MB)
│   ├── go.mod
│   ├── main.go                 # HTTP server, routing, proxy, dan static embed
│   ├── rag.go                  # Orchestrator RAG, RRF fusion, streaming & prompt grounding
│   ├── rag_test.go             # Unit test pipeline retrieval, grounding, dan RRF
│   ├── semantic.go             # Klien embedding Ollama & kosinus semantik Stage-2
│   ├── cache.go                # Response cache dengan TTL & batas entri
│   ├── ratelimit.go            # Token-bucket rate limiter per IP
│   ├── eval.go                 # Suite evaluasi otomatis (Hit@K, MRR, Grounding Rate)
│   └── static/                 # Frontend tertanam (index.html, app.js, charts.js, styles.css)
├── models/                     # Penyimpanan artefak model .joblib & registry runtime
└── nlp-engine/
    ├── Dockerfile              # Build image Python slim + pre-cache tokenizer IndoBERT
    ├── requirements.txt        # Dependensi inti NLP & FastAPI
    ├── requirements-tokenizer.txt
    ├── main.py                 # Endpoint FastAPI internal (/health, /internal/*)
    ├── engine.py               # Streaming ingestion, TF-IDF builder, RRF, dan riwayat metrik
    ├── nlp_pipeline.py         # 8 tahap normalisasi teks Indonesia & IndoBERT WordPiece
    └── vector_store.py         # Integrasi Qdrant Vector DB & Ollama Embedding
```

---

## Ringkasan Endpoint API Utama

| Method & Endpoint | Fungsi |
| :--- | :--- |
| `GET /health` | Status kesehatan Go Gateway, Python NLP Engine, dan pengaturan aktif |
| `POST /api/rag/query` | Tanya jawab RAG non-streaming (mengembalikan jawaban, sitasi, skor, dan latensi) |
| `POST /api/rag/stream` | Tanya jawab RAG berbasis SSE streaming real-time |
| `GET /api/models` | Daftar seluruh model tersimpan beserta metadata & model yang aktif |
| `POST /api/train-start` | Unggah korpus (`.pdf`, `.docx`, `.txt`, `.csv`, `.json`, `.jsonl`) mode Replace/Append |
| `GET /api/train-progress` | Memantau progres pelatihan/indexing secara real-time |
| `GET /api/model-history/{model}` | Mengambil detail riwayat durasi per tahapan proses untuk model tertentu |
| `POST /api/switch-model` | Mengganti model korpus yang aktif |
| `POST /api/delete-model` | Menghapus model korpus dari disk |
| `GET /api/settings` & `POST /api/settings` | Membaca atau memperbarui toggle `USE_OLLAMA`, model, dan ambang skor secara persisten |
| `POST /api/eval/run` | Menjalankan benchmark evaluasi otomatis kualitas retrieval & sitasi |

---

## Troubleshooting Singkat

- **Port `8080` sudah dipakai aplikasi lain:** Ubah nilai `PORT=8088` (atau port kosong lainnya) pada file `.env`, lalu jalankan ulang `docker compose up -d`.
- **Upload korpus besar (ratusan ribu hingga jutaan baris) gagal / container restart:** Pastikan `NLP_MEM_LIMIT=4g` pada `.env` dan alokasi RAM Docker Desktop minimal 6–8 GB.
- **Model Ollama belum merespons pada run pertama:** Tunggu `ollama-init` selesai mengunduh `qwen2.5:1.5b` dan `nomic-embed-text`. Pantau progres unduhan dengan `docker compose logs -f ollama-init`.

---

## Penulis & Lisensi

Dikembangkan oleh **Roby Romadany** (NIM `251012000085`, Kelas `01MKME001`), Program Studi Magister Teknik Informatika, Universitas Pamulang.

Dirilis di bawah lisensi [MIT](LICENSE).
