# Narasi Penggantian Tenaga Kerja dan Bantuan AI dalam Komentar YouTube

Kode analisis Tugas Kelompok 3 Analitika Media Sosial (CSIE604284), Fakultas Ilmu Komputer Universitas Indonesia. Repositori ini menjalankan seluruh alur dari korpus komentar sampai laporan PDF:

1. analisis deskriptif korpus;
2. klasifikasi stance zero-shot narasi penggantian tenaga kerja (D) dan bantuan AI (A) dengan Qwen3-8B;
3. polaritas sentimen tiga kelas dengan RoBERTa sebagai pembanding;
4. estimasi RQ1–RQ3 dengan bobot setara per video dan bootstrap atas video;
5. pemodelan topik BERTopic pada komentar relevan;
6. perbandingan empat keluarga metode (leksikon VADER, TF-IDF + Logistic Regression, RoBERTa/DeBERTa, dan Qwen3-8B) pada benchmark stance dan sentimen berlabel manusia;
7. validasi keluaran prompt dan uji ketahanan RQ3 dengan definisi serta pengklasifikasi lain, karena korpus tidak memiliki label acuan.

Laporan akhir ada di `outputs/report/`.

## Isi repositori

```text
collection/   pengumpul komentar YouTube (YouTube Data API v3) yang menghasilkan korpus
analysis/     skrip analisis lokal, dijalankan berurutan (lihat di bawah)
kaggle/       generator notebook Kaggle untuk inferensi Qwen3-8B dengan vLLM di 2x NVIDIA T4
prompts/      prompt beku D/A, prompt parafrase, prompt stance SemEval, dan prompt sentimen TweetEval
report/       sumber laporan (report.md, references.json) dan pembangun DOCX/PDF
outputs/      tabel agregat (JSON), gambar, dan laporan; tidak ada data per komentar
docs/adr/     catatan keputusan metodologis
```

## Data dan privasi

Teks komentar per baris tidak didistribusikan ulang. Korpus dibangun ulang dengan `collection/` memakai API key YouTube milik sendiri. Karena komentar dapat dihapus atau berubah, hasil pengambilan baru adalah snapshot baru dan angkanya dapat sedikit berbeda dari laporan (snapshot laporan: 27 Oktober 2026 UTC).

Data tidak memuat ID penulis atau teks balasan. Laporan menyebut video dengan kode V01–V40 menurut tanggal unggah, tidak menyebut nama kanal, dan hanya memuat kutipan yang diparafrasekan. Semua berkas di `outputs/` berisi agregat.

## Lingkungan

Analisis lokal memakai Python 3.12:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Inferensi Qwen berjalan di Kaggle dengan vLLM 0.34.0. Notebook memasang paketnya sendiri. vLLM 0.34.0 selalu mengimpor modul warmup MiniMax-M3 yang membutuhkan paket `cutlass`, jadi notebook mengganti modul itu dengan fungsi kosong sebelum vLLM diimpor (Qwen3 tidak memakainya). Setiap model dipin ke commit Hugging Face tertentu di dalam skripnya.

## Langkah reproduksi

### 1. Kumpulkan korpus

Ikuti `collection/README.md`. Ringkasnya:

```bash
cd collection
python -m pip install -r requirements.txt
cp .env.example .env    # isi YOUTUBE_API_KEY
python collect.py collect --run data/run-001
```

Arahkan analisis ke folder hasil olahan yang memuat `comments.parquet` dan `video_manifest.csv`:

```bash
export TK3_CORPUS_DIR="$PWD/collection/data/run-001/processed"
```

### 2. Unduh benchmark dan jalankan model lokal

```bash
cd analysis
python fetch_benchmarks.py   # split latih, validation, dan uji TweetEval: stance SemEval-2016 T6 dan sentimen SemEval-2017 T4
python descriptive.py        # tabel dan gambar deskriptif
python polarity.py           # RoBERTa: benchmark sentimen dan polaritas korpus
python nli.py                # DeBERTa NLI: model pembanding untuk pemeriksaan kesesuaian
python topics.py embed       # embedding kalimat seluruh korpus untuk BERTopic
```

### 3. Jalankan Qwen3-8B di Kaggle

```bash
python prepare_inputs.py <akun-kaggle>   # menulis data/kaggle_inputs/ beserta manifest sha256
```

Unggah `data/kaggle_inputs/` sebagai dataset **privat** atas nama akun Anda, lalu buat dan jalankan notebook:

```bash
kaggle datasets create -p ../data/kaggle_inputs --dir-mode tar
python ../kaggle/build_qwen_notebook.py full <akun-kaggle>
kaggle kernels push -p ../kaggle/tk3-qwen-stance -t 14400
kaggle kernels output <akun-kaggle>/tk3-qwen-stance -p ../data/qwen
```

Notebook menulis empat berkas JSONL dan `run_meta.json`: benchmark SemEval, korpus utama, 500 komentar tanpa penguncian format, dan 1.000 komentar dengan prompt parafrase.

Untuk perbandingan metode, Qwen juga dijalankan zero-shot pada set uji sentimen TweetEval dengan notebook terpisah:

```bash
python ../kaggle/build_qwen_notebook.py sentiment <akun-kaggle>
kaggle kernels push -p ../kaggle/tk3-qwen-sentiment -t 7200
kaggle kernels output <akun-kaggle>/tk3-qwen-sentiment -p ../data/qwen
```

### 4. Analisis dan laporan

```bash
python evaluate.py           # benchmark, coverage, dan pemeriksaan konsistensi
python compare_methods.py    # VADER, TF-IDF + LR, RoBERTa, DeBERTa NLI, dan Qwen pada benchmark yang sama
python rq.py                 # RQ1–RQ3 beserta analisis sensitivitas
python rq3_robustness.py     # RQ3 dengan definisi "D disebut" dan label DeBERTa NLI; menggambar fig_rq3_specs.png
python topics.py grid        # pilih min_cluster_size dari NPMI dan proporsi outlier
python topics.py final       # model akhir dengan konfigurasi pilihan grid dan lima seed
python make_tables.py        # tabel laporan
python ../report/build_report.py
```

Label topik ditulis peneliti setelah membaca kata dan dokumen representatif, lalu disimpan di `outputs/tables/topic_labels.json` sebelum `make_tables.py` dijalankan. `build_report.py` membutuhkan template ACM v3 di `report/acm_template_v3.docx` (diperiksa dengan sha256) dan LibreOffice untuk konversi ke PDF.

## Penggunaan AI

Klasifikasi D/A memakai Qwen3-8B sebagaimana dijelaskan di laporan. Asisten AI (Claude) dipakai untuk membantu menulis kode dan menyunting naskah. Keputusan metodologis, pembacaan label topik, dan penafsiran hasil menjadi tanggung jawab penulis.
