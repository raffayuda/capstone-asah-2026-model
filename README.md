# Message Classifier — Tahap Pra-Generatif

Layanan klasifikasi teks untuk **Depot Air Minum Tirta Mandiri**. Layanan ini
adalah tahap **sebelum** pesan pelanggan diteruskan ke model generatif (Gemini
API). Ia menentukan **maksud** pesan, memberi **confidence score**, dan memutuskan
apakah pesan cukup jelas untuk dilanjutkan atau perlu diklarifikasi.

Model **dilatih sendiri oleh tim** dari dataset berlabel (TF-IDF + Logistic
Regression). Layanan ini **tidak** memanggil Gemini/OpenAI untuk menentukan
kategori.

> Folder ini berdiri sendiri di luar `backend/` (Express) dan `frontend/` (React).
> Backend Express nantinya memanggil layanan ini lewat HTTP.

---

## 1. Tujuan dan Batasan

**Tujuan**

- Menerima pesan teks pelanggan.
- Mengklasifikasikan maksud pesan ke salah satu kategori.
- Mengembalikan label, confidence score, dan `next_action`.
- Menyajikan hasil lewat REST API (FastAPI) agar mudah dikonsumsi aplikasi utama.

**Batasan (penting, jangan diabaikan)**

- Label klasifikasi **tidak menentukan fakta bisnis**. Harga, alamat, jam
  operasional, dan ketersediaan layanan **wajib** diambil dari database depot,
  bukan dari model ini.
- Model dilatih pada **dataset sintetis**. Angka akurasi tinggi pada data uji
  belum tentu berlaku untuk percakapan nyata (lihat Bagian 12).
- Confidence score adalah **probabilitas kelas**, bukan probabilitas kebenaran
  yang terkalibrasi.
- Layanan ini **bukan** sistem keamanan, otorisasi, atau verifikasi pembayaran.
- Layanan ini **tidak** membuat transaksi, tidak mengonfirmasi pembayaran, dan
  tidak mengubah data operasional.

---

## 2. Teknologi

| Komponen | Teknologi |
|---|---|
| Bahasa | Python 3.11 |
| REST API | FastAPI + Uvicorn |
| ML | scikit-learn (TF-IDF + Logistic Regression) |
| Pengolahan data | pandas, numpy |
| Penyimpanan model | joblib |
| Validasi | Pydantic v2 |
| Pengujian | pytest, httpx (TestClient) |
| Visualisasi | matplotlib (confusion matrix) |

Tidak ada layanan AI eksternal di dalam layanan ini.

---

## 3. Arti Setiap Label

Kebijakan pelabelan: **satu label utama per pesan**. Jika satu pesan memuat
beberapa maksud, label dipilih berdasarkan maksud yang paling eksplisit
diminta. Pesan yang tidak jelas atau di luar cakupan masuk ke `lainnya`.

| Label | Deskripsi | Contoh |
|---|---|---|
| `harga_produk` | Menanyakan harga produk/layanan | "Berapa harga galon isi ulang?" |
| `pemesanan` | Bermaksud memesan / menanyakan cara pesan | "Saya mau pesan dua galon." |
| `jam_operasional` | Jam buka/tutup atau jadwal layanan | "Depot buka sampai jam berapa?" |
| `keluhan` | Keluhan atas produk/layanan | "Pesanan saya belum sampai." |
| `informasi_umum` | Alamat, layanan, atau info depot lain | "Alamat depotnya di mana?" |
| `lainnya` | Sapaan, obrolan, atau tidak jelas | "Halo, apa kabar?" |

Menambah/mengubah label: ubah `LABELS` dan `LABEL_DESCRIPTIONS` di
`src/config.py`, tambahkan contoh pada dataset, lalu latih ulang.

---

## 4. Struktur Project

```text
message-classifier/            (di dalam repo: services/message-classifier/)
├── notebooks/
│   └── 01_explorasi_dan_training.ipynb
├── data/
│   ├── raw/
│   │   ├── dataset.csv          # dataset training (sintetis, aman di-commit)
│   │   └── dataset_holdout.csv  # evaluasi variasi baru (tidak dipakai training)
│   └── processed/               # hasil split train/test (dihasilkan pipeline)
├── src/
│   ├── config.py                # path, label, parameter
│   ├── preprocessing.py         # normalisasi teks (dipakai training & serving)
│   ├── train.py                 # latih + bandingkan + simpan model
│   └── evaluate.py              # evaluasi mandiri dari artefak model
├── app/
│   ├── main.py                  # endpoint FastAPI
│   ├── schemas.py               # skema request/response
│   └── model_service.py         # pemuatan model + inferensi
├── models/                      # classifier.joblib + metadata (hasil training)
├── reports/                     # metrics.json, classification_report.txt, dll.
├── tests/
├── requirements.txt
├── .env.example
└── README.md
```

---

## 5. Instalasi

```bash
cd services/message-classifier
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env   # opsional; semua nilai punya default
```

---

## 6. Menyiapkan Dataset dan Melatih Model

Dataset training ada di `data/raw/dataset.csv` dengan kolom `text,label`
(**dataset ini sintetis**; lihat Bagian 12). Jumlah saat ini **665 baris**,
terbagi ~101–115 per kelas. Setelah deduplikasi (bentuk ternormalisasi), tersisa
**655 baris** unik.

Latih model:

```bash
python -m src.train
```

Pipeline akan:

1. membersihkan data (buang baris kosong/duplikat),
2. menormalisasi teks (`src/preprocessing.py`),
3. membagi train/test stratified 80:20 dengan `random_state=42`,
4. melatih **4 model/konfigurasi** dan membandingkannya pada split yang sama,
5. memilih model dengan **macro F1 tertinggi**,
6. menyimpan artefak ke `models/` dan laporan ke `reports/`.

Model **tidak** dilatih ulang setiap API menerima request.

---

## 7. Evaluasi

```bash
python -m src.evaluate --dataset data/raw/dataset_holdout.csv
```

Hasil tersimpan di `reports/`:

| Berkas | Isi |
|---|---|
| `metrics.json` | Metrik test + holdout + ringkasan dataset |
| `classification_report.txt` | Precision/recall/F1 per kelas (data test) |
| `model_comparison.json` | Perbandingan seluruh kandidat |
| `threshold_analysis.json` | Trade-off ambang confidence (cakupan vs akurasi) |
| `confusion_matrix.png` | Confusion matrix model terpilih (data test) |
| `holdout_report.txt` | Evaluasi pada variasi pesan baru |

### 7.1 Hasil perbandingan model (data test, 131 baris)

Brier score mengukur kualitas **kalibrasi confidence** (makin kecil makin baik);
untuk 6 kelas, nilai acak ≈ 0.83.

| Model / konfigurasi | Accuracy | Macro F1 | Brier |
|---|---|---|---|
| **tfidf_word12_logreg** (terpilih) | **0.9618** | **0.9619** | 0.8019 |
| tfidf_char35_logreg | 0.9618 | 0.9614 | 0.8148 |
| tfidf_word12_nb | 0.8702 | 0.8657 | **0.7658** |
| tfidf_word12_logreg_calibrated | 0.9466 | 0.9461 | 0.8751 |
| tfidf_word12_svc (terkalibrasi) | 0.9466 | 0.9461 | 0.8874 |

Alasan pemilihan: **TF-IDF (word 1–2 gram) + Logistic Regression** memberi macro F1
tertinggi, menyediakan probabilitas kelas tanpa kalibrasi tambahan, dan paling
sederhana untuk dipelihara. Kandidat karakter-gram hampir setara dan dapat menjadi
opsi jika typo pelanggan lebih dominan.

### 7.2 Laporan per kelas (data test)

| Kelas | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| harga_produk | 1.00 | 1.00 | 1.00 | 21 |
| pemesanan | 0.96 | 1.00 | 0.98 | 22 |
| jam_operasional | 1.00 | 1.00 | 1.00 | 22 |
| keluhan | 0.95 | 0.91 | 0.93 | 23 |
| informasi_umum | 0.90 | 0.95 | 0.93 | 20 |
| lainnya | 0.95 | 0.91 | 0.93 | 23 |

### 7.3 Evaluasi dataset holdout (50 baris, variasi baru)

**Macro F1 = 0.8426** — turun nyata dibanding data test. Rincian:

| Kelas | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| harga_produk | 1.00 | 0.70 | 0.82 | 10 |
| pemesanan | 0.91 | 1.00 | 0.95 | 10 |
| jam_operasional | 0.75 | 0.50 | 0.60 | 6 |
| keluhan | 1.00 | 1.00 | 1.00 | 10 |
| informasi_umum | 0.57 | 1.00 | 0.73 | 4 |
| lainnya | 0.91 | 1.00 | 0.95 | 10 |

Temuan jujur: kategori yang paling sering tertukar adalah **jam_operasional** ↔
**informasi_umum** (keduanya sering memuat kata "depot"/"layanan"), dan
**harga_produk** kehilangan recall saat kalimatnya sangat informal. Ini
menunjukkan model masih mengandalkan pola permukaan dari dataset sintetis.

### 7.4 Analisis ambang confidence & kalibrasi

Ambang `CONFIDENCE_THRESHOLD` menentukan kapan pesan dianggap jelas
(`continue_to_gemini`) atau perlu klarifikasi (`ask_clarification`). Tabel
berikut dihitung dari data test:

| Ambang | Cakupan (lolos) | Akurasi pada yang lolos | Akurasi pada yang minta klarifikasi |
|---|---|---|---|
| 0.40 | 0.92 | 0.975 | 0.818 |
| 0.50 | 0.87 | 0.982 | 0.824 |
| 0.60 | 0.81 | 0.991 | 0.840 |
| 0.70 | 0.70 | 1.000 | 0.872 |
| 0.80 | 0.56 | 1.000 | 0.912 |
| 0.90 | 0.39 | 1.000 | 0.938 |

- Default yang dipakai: **0.60** (titik awal eksperimen). Pada ambang ini, 81%
  pesan lolos dengan akurasi 99%.
- Heuristik `suggested_threshold` pada laporan menyarankan **0.70** (akurasi
  tertinggi pada cakupan ≥ 0.6), tetapi konsekuensinya ~30% pesan diminta
  klarifikasi. Keputusan akhir bergantung kebutuhan depot.
- Catatan penting: pada ambang 0.70, **87% pesan yang diminta klarifikasi
  sebenarnya akan dijawab benar** bila langsung diproses. Artinya klarifikasi
  bersifat konservatif; jangan menganggapnya gratis.

**Uji kalibrasi (saran perbaikan):** kami menambahkan kandidat Logistic
Regression terkalibrasi (sigmoid, `cv=3`). Hasilnya **tidak lebih baik** —
macro F1 turun (0.9461) dan Brier juga memburuk (0.8751 vs 0.8019). Kesimpulan
jujur: kalibrasi tidak membantu pada dataset sintetis ini, sehingga model yang
dipakai tetap Logistic Regression tanpa kalibrasi. Confidence model tetap
**bukan** probabilitas benar yang terkalibrasi.

---

## 8. Menjalankan FastAPI

```bash
uvicorn app.main:app --reload --port 8000
```

Dokumentasi interaktif (Swagger): <http://127.0.0.1:8000/docs>

### Endpoint

| Method | Endpoint | Keterangan |
|---|---|---|
| GET | `/health` | Status layanan + apakah model termuat |
| GET | `/model-info` | Versi model, label, metrik, disclaimer |
| POST | `/classify` | Klasifikasi satu pesan |

### Contoh `POST /classify`

Request:

```json
{ "text": "Berapa harga galon isi ulang?" }
```

Response (contoh nyata dari model terlatih):

```json
{
  "text": "Berapa harga galon isi ulang?",
  "normalized_text": "berapa harga galon isi ulang",
  "label": "harga_produk",
  "confidence": 0.9972,
  "needs_clarification": false,
  "next_action": "continue_to_gemini",
  "threshold": 0.6,
  "model_version": "0.1.0",
  "alternatives": [
    { "label": "harga_produk", "confidence": 0.9972 },
    { "label": "pemesanan", "confidence": 0.0011 },
    { "label": "informasi_umum", "confidence": 0.0007 }
  ]
}
```

Bila confidence < `CONFIDENCE_THRESHOLD`:

```json
{
  "label": "lainnya",
  "confidence": 0.42,
  "needs_clarification": true,
  "next_action": "ask_clarification"
}
```

Validasi input: `text` wajib, tidak boleh kosong/hanya spasi, maksimum
`MAX_TEXT_LENGTH` karakter (default 500). Pelanggaran → HTTP `400`
(`INVALID_INPUT`). Body tidak sesuai skema → `422`. Model belum tersedia →
`503` (`MODEL_NOT_AVAILABLE`).

> Nilai `next_action` dapat disesuaikan lewat `NEXT_ACTION_CONTINUE` dan
> `NEXT_ACTION_CLARIFY`. Default tetap `continue_to_gemini` agar sesuai kontrak
> awal di `PROMPT-MODEL.md`; ganti menjadi mis. `continue_to_openrouter` bila
> tahap generatifnya memakai OpenRouter.

---

## 9. Menjalankan Pengujian

```bash
python -m pytest -v
```

Ringkasan yang diuji (20 test):

- Health check dan status model.
- Model berhasil dimuat & `/model-info` mengembalikan label + metrik.
- Bentuk response konsisten untuk contoh tiap kategori.
- Input kosong, hanya spasi, dan melebihi batas panjang → `400`.
- Field `text` hilang → `422`.
- Perilaku ambang: ambang mustahil → `ask_clarification`; ambang nol → lanjut.
- Kondisi model belum tersedia → `503` (API) dan `ModelNotAvailableError` (service).

> Lolosnya pengujian membuktikan **kontrak API**, bukan akurasi model. Kualitas
> model dinilai dari `reports/`.

---

## 10. Deployment

Layanan dapat di-deploy sebagai service Python mandiri (mis. Render, Railway,
Fly.io, atau VM). Contoh Render:

- **Build command:** `pip install -r requirements.txt`
- **Start command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`

Langkah wajib sebelum deploy:

1. Latih model di lingkungan build (atau commit artefaknya secara privat):
   `python -m src.train`
2. Set environment variable: `CONFIDENCE_THRESHOLD`, `MAX_TEXT_LENGTH`,
   `MODEL_PATH` (opsional), `MODEL_VERSION`, `NEXT_ACTION_CONTINUE`,
   `NEXT_ACTION_CLARIFY`.
3. Pastikan `models/classifier.joblib` tersedia saat runtime. Jika tidak,
   `/health` akan melaporkan `model_loaded: false` dan `/classify` → `503`.

Catatan: paket gratis beberapa platform mengalami **cold start**; request
pertama bisa lambat. Model dimuat sekali saat start, bukan per request.

---

## 11. Integrasi dengan Aplikasi Utama (Express + OpenRouter)

Aplikasi utama **sudah** memanggil layanan ini melalui `AI_SERVICE_URL`
(lihat `backend/src/lib/ai/classifier.js`). Model generatifnya adalah
**OpenRouter** (bukan Gemini), sehingga model dapat diganti kapan saja.

```text
1. Express menerima pesan pelanggan (chatbot dashboard atau publik).
2. Express POST teks ke {AI_SERVICE_URL}/classify (timeout CLASSIFIER_TIMEOUT_MS).
3. Layanan mengembalikan label, confidence, needs_clarification, next_action.
4. needs_clarification = true  -> Express membalas permintaan klarifikasi
   (tidak memanggil model generatif).
5. needs_clarification = false -> Express mengambil data resmi dari database
   (profil, layanan/harga, jam operasional, FAQ) sesuai label, menyusun prompt,
   lalu memanggil OpenRouter dengan model yang dipilih owner.
6. AI_SERVICE_URL kosong atau layanan mati -> Express tetap berjalan memakai
   seluruh konteks depot (degradasi yang aman, bukan error).
```

Aturan integrasi:

- Label hanya menentukan konteks; harga/fakta bisnis selalu dari database depot.
- Bukti pembayaran dan data transaksi tidak pernah dikirim ke model generatif.
- Kegagalan layanan klasifikasi **tidak** menggagalkan chatbot atau pencatatan
  transaksi (ada timeout + fallback).
- Endpoint `/classify` bersifat internal; jangan diekspos ke publik tanpa
  pembatasan.

Pemanggilan dilakukan di backend, contoh:

```js
const res = await fetch(`${process.env.AI_SERVICE_URL}/classify`, {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ text: pesanPelanggan }),
  signal: AbortSignal.timeout(Number(process.env.CLASSIFIER_TIMEOUT_MS || 4000)),
})
```

---

## 12. Keterbatasan Dataset Sintetis

- Seluruh `data/raw/dataset.csv` berisi **contoh sintetis** yang ditulis tim,
  bukan pesan pelanggan nyata. Dataset ini aman di-commit.
- Ekor distribusi (typo ekstrem, campur bahasa daerah, pesan sangat pendek)
  belum terwakili. Macro F1 pada holdout (**0.84**) jauh di bawah data test
  (**0.96**), bukti bahwa contoh sintetis saling mirip.
- Confidence belum dikalibrasi; jangan interpretasikan sebagai peluang benar.
- Kategori `lainnya` tidak otomatis "selesai" hanya dengan menambah contohnya.
  Pesan di luar cakupan tetap perlu diuji dengan contoh yang tidak ada di dataset.
- **Rekomendasi:** kumpulkan pesan nyata yang dianonimkan (hapus nama, nomor,
  alamat), tinjau ulang label, lalu latih ulang dan bandingkan metriknya.

---

## 13. Reproduksi Cepat

```bash
cd services/message-classifier
python -m venv .venv && .venv\Scripts\activate   # Windows
pip install -r requirements.txt
python -m src.train
python -m src.evaluate --dataset data/raw/dataset_holdout.csv
python -m pytest -v
uvicorn app.main:app --reload --port 8000
```
