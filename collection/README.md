# Pipeline Pengumpulan Komentar YouTube tentang AI dan Pekerjaan

Collector TK2 Analitika Media Sosial. Pipeline menemukan video, memeriksa konteks metadata, memilih sumber bergiliran antarkanal, mengambil komentar utama, memvalidasi dan menyaring data, lalu menghasilkan CSV/Parquet dan bukti kualitas. Tidak ada inferensi Qwen/DeBERTa atau label D/A dalam paket ini.

## Instalasi

Gunakan Python 3.12 dan lingkungan terpisah:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

Isi `YOUTUBE_API_KEY` dalam `.env` memakai key project sendiri yang mengaktifkan YouTube Data API v3. Jangan commit file tersebut. Di Windows, gunakan `.venv\Scripts\python` sebagai pengganti `.venv/bin/python`.

`fasttext-wheel` memerlukan compiler C++ jika wheel untuk platform belum tersedia. Pada macOS, jika compiler lama memilih SDK yang lebih baru dan gagal linking, pilih SDK kompatibel melalui `SDKROOT` saat instalasi. Run tugas ini memakai SDK macOS 15.4; ini perbaikan lingkungan build, bukan perubahan model bahasa.

## Satu alur dari API sampai dataset

```bash
.venv/bin/python collect.py collect --run data/run-001
```

Perintah tersebut menjalankan seluruh tahap. Model identifikasi bahasa fastText `lid.176.bin` diunduh dari sumber resmi pada pemakaian pertama. Model sekitar 126 MB; checksum aktual dicatat dalam laporan run. Model dan data lokal diabaikan Git.

Untuk memeriksa daftar kandidat lebih dahulu:

```bash
.venv/bin/python collect.py discover --run data/run-001
```

Lanjutkan dengan perintah `collect` yang sama. Semua tahap tetap terprogram; tidak perlu menyalin hasil notebook atau memasukkan CSV olahan lama. Gunakan `--env /path/to/own.env` jika credential disimpan di lokasi lain yang jelas.

## Konfigurasi dan metode

`config.json` menetapkan enam query, dua urutan pencarian (`relevance` dan `date`), maksimal 100 hasil per query/urutan, video unggahan 1 Januari 2025 sampai sebelum 1 Juli 2026 UTC, dan seed `20261027`.

Kriteria video merupakan penyaringan berbasis judul/deskripsi sebagai proxy konteks AI dan pekerjaan, bukan gold-label relevansi. Video mengenai dampak terhadap pekerjaan atau penggunaan AI untuk konteks profesional dapat masuk. Pola iklan lowongan, tutorial mencari pekerjaan, dan tutorial/penggunaan pribadi umum dikeluarkan. Aturan lengkap berada dalam fungsi `eligibility`; alasan setiap keputusan disimpan pada manifest. Keterbatasan keyword dan konteks metadata harus dilaporkan.

Kanal dan video diacak dengan seed tetap, kemudian video diperiksa bergiliran antarkanal. Target operasional 40 video, maksimum empat video terpilih per kanal. Angka 40 bukan minimum statistik atau klaim representativitas. Video harus menyediakan minimal 100 komentar utama Inggris yang lolos pemeriksaan dalam interval `[0,720)` jam sejak unggahan. Dari setiap video, maksimum 400 komentar dipilih tanpa penggantian memakai seed yang diturunkan dari seed konfigurasi dan ID video. Likes dan label D/A tidak digunakan untuk memilih komentar.

`search.list` menemukan kandidat; `videos.list` mengambil metadata dalam batch maksimal 50 ID; `commentThreads.list` mengambil sampai 100 komentar utama per halaman dengan `order=time`. Seluruh halaman ditelusuri sebelum filtering waktu dan sampling. Teks setiap balasan tidak dikumpulkan; `totalReplyCount` merupakan metadata thread pada saat observasi.

fastText mempertahankan label `en` dengan skor minimal 0,8. Skor ini bukan bukti bahwa semua teks pasti Inggris. Negasi, tanda baca, dan teks asli dipertahankan. Duplikat ID dibuang; teks sama dengan ID berbeda tetap dipertahankan dan diberi grup duplikasi. Statistik tidak tersedia tetap missing, bukan nol.

## Checkpoint, quota, dan kegagalan

Setiap respons sukses disimpan atomik bersama endpoint, parameter tanpa key, dan tanggal UTC. Cache diidentifikasi oleh endpoint dan hash parameter; snapshot berada dalam direktori run tersebut. Mengulangi perintah yang sama membaca halaman selesai dari cache lalu melanjutkan halaman yang belum tersedia. Checkpoint per video mencatat token dan kelengkapan; sampling tidak memakai video yang berhenti akibat batas halaman.

Error koneksi, HTTP 429 dan 5xx memiliki retry terbatas dengan backoff dan penghormatan terhadap `Retry-After`. `quotaExceeded` menghentikan run agar dilanjutkan setelah penyebab teratasi. `commentsDisabled`, video tidak tersedia, atau akses terlarang dicatat terpisah. Maksimum 8.000 request HTTP tercatat per run dan 1.000 halaman per video merupakan batas sumber daya yang dideklarasikan. Tidak ada pergantian key untuk mengakali quota.

Jika konfigurasi berubah, gunakan direktori run baru; program menolak menimpa snapshot konfigurasi berbeda. Jangan menjalankan dua writer pada direktori run yang sama.

## Output dan asal data

```text
data/run-001/
  config.json                  konfigurasi run yang dibekukan
  requests.jsonl               waktu/status endpoint tanpa credential
  candidates.csv               kandidat dan screening metadata
  raw/{search,videos,commentThreads}/*.json
                               respons dengan parameter dan waktu observasi
  checkpoints/*.json           kemajuan pagination per video
  processed/video_manifest.csv keputusan dan jumlah per video
  processed/comments.csv       sampel komentar dan atribut turunan
  processed/comments.parquet   sampel yang sama dengan tipe nullable
  evidence/collection_report.json
  evidence/dataset_schema.json
  evidence/raw_manifest.json   path relatif dan SHA-256 snapshot
```

Dataset mengandung `comment_id`, `video_id`, `channel_id`, `text_original`, waktu komentar/video/observasi, likes/replies nullable, `delay_hours`, `word_count`, bahasa/skornya, grup teks berulang, serta flag missing engagement. Nama pengguna, profil, email, dan teks balasan tidak diperlukan untuk RQ dan tidak diminta dari API.

Laporan agregat memisahkan jumlah yang ditemukan, lolos metadata, dipanen, memenuhi window/bahasa, dan masuk sampel. `target_met=false` berarti target belum tercapai; bukan izin mengubah aturan untuk mengejar hasil yang diinginkan.

## Menguji reproduksi tanpa request API

Setelah run selesai dan model bahasa tersedia:

```bash
.venv/bin/python collect.py replay --run data/run-001
```

`replay` memakai fungsi pengumpulan dan pemrosesan yang sama, menolak request API yang belum ada dalam snapshot, dan tidak membutuhkan API key. Bandingkan `processed_sha256` dalam laporan sebelum dan sesudah; output dataset yang sama harus memiliki checksum yang sama pada lingkungan yang dicatat.

Snapshot privat dan model adalah input yang dinyatakan, bukan file tersembunyi yang disuntikkan ke processed. Paket publik menyediakan kode, skema, konfigurasi dan bukti agregat; corpus privat tidak didistribusikan ulang. Pengguna lain dapat membuat run baru dengan key sendiri. Karena YouTube bersifat dinamis, run baru tidak dijanjikan mengembalikan video, komentar, atau engagement yang identik dengan snapshot penelitian.

## Pengujian kontrak

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest tests -q
```

Tes memakai respons sintetis yang ditandai sebagai fixture: pemulihan setelah quota, pagination dan ID ganda, missing versus nol, batas tepat 720 jam, preservasi negasi, penyaringan konteks, pemerataan kanal, dan reproduksi offline penuh. Fixture tidak diklaim sebagai data penelitian.

## Etika dan batas interpretasi

Konten publik tetap berasal dari pengguna nyata. Ambil hanya atribut yang diperlukan, batasi akses korpus, dan patuhi kebijakan YouTube serta aturan penelitian yang berlaku. Jangan menghubungkan identitas pengguna dengan profesi yang ditebak. Tautan kode publik tidak berarti izin publikasi ulang teks komentar. Kesimpulan dibatasi pada sumber terpilih, periode yang ditetapkan, dan kualitas penyaringannya.

## Referensi teknis

- [YouTube Data API](https://developers.google.com/youtube/v3)
- [Search list](https://developers.google.com/youtube/data/reference/rest/v3/search/list)
- [Videos list](https://developers.google.com/youtube/data/reference/rest/v3/videos/list)
- [CommentThreads list](https://developers.google.com/youtube/data/reference/rest/v3/commentThreads/list)
- [fastText language identification](https://fasttext.cc/docs/en/language-identification.html)
