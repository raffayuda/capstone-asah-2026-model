# Tirta Mandiri AI & Machine Learning Service

Layanan **FastAPI Machine Learning & NLP** untuk ekosistem **Depot Air Minum Tirta Mandiri**.
Layanan ini menyediakan **3 model terlatih** dalam satu API servis (berjalan di Render) yang terhubung ke backend Node.js (**LangGraph + OpenRouter**) serta dashboard evaluasi **Streamlit Cloud**:

1. **Klasifikasi Intent Pesan Pelanggan (NLP)** — tahap pra-generatif sebelum orkestrasi **LangGraph (`StateGraph`) + OpenRouter**, untuk mengenali maksud pesan pelanggan, mengeluarkan *confidence score*, dan menentukan `next_action`.
2. **Prediksi Potabilitas Air Tabular (`Water Tabular`)** — model klasifikasi **Random Forest** seimbang kelas + `20` fitur turunan (`build_water_tabular_features`) untuk menilai kelayakan air minum dari 9 parameter kimia-fisika (pH, TDS/`Solids`, kekerasan, kloramin, sulfat, konduktivitas, karbon organik, trihalometana, turbiditas).
3. **Inspeksi Visual Sampel Air & Filter (`Water Vision`)** — model klasifikasi **Logistic Regression** (dipilih berdasarkan **Cross-Dataset Mean Macro-F1** anti-overfit `Kaggle ↔ Roboflow`, **Mean Cross Macro-F1 `81,53%`** & **Mean Cross ROC-AUC `97,85%`**) di atas embedding **MobileNetV3-Small ONNX (`576` dimensi)** + **statistik warna & tepi (`20` dimensi, diskalakan `RobustScaler` berbobot `0.10`)** = **596 fitur** untuk mendeteksi gambar air/katrid bersih (`CLEAN`), keruh/kotor (`DIRTY`), atau belum yakin (`UNCERTAIN`).

---

## Arsitektur dan Peran dalam Sistem

```text
Pelanggan (Web / WhatsApp / Telegram)
   │
   ▼
Backend Express.js + LangGraph StateGraph (Vercel)
   ├──► POST /classify               ──► Intent label, confidence, next_action
   ├──► POST /predict-water-quality  ──► Skor risiko AMAN/WASPADA/PERLU_TINDAKAN + CLEAN/DIRTY/UNCERTAIN
   ├──► POST /rag/sync & /rag/search  ──► Indeks & pencarian vektor FAISS IndexFlatIP untuk sistem RAG
   └──► OpenRouter LLM & Embeddings + 4 Tools (harga, kualitas air, status pesanan, buat draf order)
```

> Catatan kontrak: Parameter `NEXT_ACTION_CONTINUE` di `.env` default-nya bernilai `"continue_to_gemini"` demi kompatibilitas kontrak awal API (`PROMPT-MODEL`), dan dapat diubah (mis. `"continue_to_openrouter"`) tanpa mengubah kode. Di aplikasi utama, tahap generatif sudah menggunakan **OpenRouter** melalui **LangGraph**.

---

## Teknologi yang Digunakan

| Komponen | Teknologi | Kegunaan |
|---|---|---|
| API & Serving | FastAPI, Uvicorn, Pydantic v2 | Endpoint REST + dokumentasi interaktif OpenAPI `/docs` |
| NLP Classifier | scikit-learn (`FeatureUnion` TF-IDF Word+Char + `LogisticRegression`) | Klasifikasi 6 kategori maksud pesan pelanggan |
| Tabular ML | scikit-learn (`RandomForestClassifier`, `SimpleImputer`, 20 fitur turunan) | Klasifikasi potabilitas air tabular seimbang kelas |
| Computer Vision Feature Extractor | **ONNX Runtime** (`mobilenet_v3_small.onnx`), **Pillow**, NumPy | Ekstraksi fitur embedding MobileNetV3-Small (576-d) + statistik warna/HSV/tepi (20-d) pada CPU hemat RAM |
| Klasifikasi Visual & Serialisasi | `ColumnTransformer`, `RobustScaler`, `LogisticRegression`, `SVC`, `RandomForestClassifier`, `joblib` | Klasifikasi gambar air/katrid bersih vs kotor & seleksi cross-dataset |
| Evaluasi & Visualisasi | Matplotlib, Pandas, scikit-learn metrics | Laporan klasifikasi, *confusion matrix*, *threshold analysis* |
| Vector Database (RAG) | **FAISS (`faiss-cpu==1.10.0`, `IndexFlatIP`)** | Penyimpanan & pencarian *cosine similarity* chunk pengetahuan depot untuk sistem RAG |
| Pengujian | pytest, HTTPX (`TestClient`) | Pengujian otomatis API, ML & FAISS RAG (24 test kasus) |

---

## Dataset dan Sumber Resmi

Semua dataset mentah terdokumentasi sumber dan lisensinya sesuai prinsip reproduktibilitas dan kepatuhan data:

| Tugas Model | Lokasi Dataset | Sumber Asli / Lisensi | Jumlah Data & Split |
|---|---|---|---|
| **1. Intent NLP Pesan** | `data/raw/dataset.csv`, `data/raw/dataset_holdout.csv` | Dataset internal berlabel sintetis Bahasa Indonesia milik tim (**Tirta Mandiri**) — disusun menyerupai gaya bahasa WhatsApp/chat pelanggan Indonesia | `655` baris utama (80:20 stratified -> `524` train / `131` test) + `50` baris *holdout* terpisah |
| **2. Water Tabular** | `data/raw/water-tabular/water_potability.csv` | Kaggle: [`adityakadiwal/water-potability`](https://www.kaggle.com/datasets/adityakadiwal/water-potability) (Data publik Kaggle) | `3.276` baris (`2.620` train / `656` test, 80:20 stratified, seed `42`) |
| **3. Water Image Vision** | `data/raw/water-images/` (`train/` & `test/`) | Gabungan Kaggle [`elvinagammed/clean-dirty-water-dataset`](https://www.kaggle.com/datasets/elvinagammed/clean-dirty-water-dataset) + Roboflow [`image-clasifikasi/dataset-air-bersih`](https://universe.roboflow.com/image-clasifikasi/dataset-air-bersih) & [`dataset-air-kotor`](https://universe.roboflow.com/image-clasifikasi/dataset-air-kotor) (`CC BY 4.0`, deduplikasi bersih) | `187` foto train asli (`101` Clean, `86` Dirty) -> `1.122` vektor latih via augmentasi 6x + `73` foto test murni (`38` Clean, `35` Dirty) |

Backbone visual `models/mobilenet_v3_small.onnx` diturunkan dari arsitektur **MobileNetV3-Small** pretrained ImageNet-1K (dikonversi ke format ONNX agar ringan dan stabil di server CPU 512 MB tanpa PyTorch saat runtime).

---

## Penanganan Data, Ketidakseimbangan Kelas, & Pencegahan Data Leakage

### 1. NLP Intent Classifier (`src/train.py`, `src/preprocessing.py`)
- Distribusi 6 kelas relatif seimbang (`harga_produk`: `104`, `pemesanan`: `112`, `jam_operasional`: `110`, `keluhan`: `115`, `informasi_umum`: `101`, `lainnya`: `113`; total `655`), tetap diterapkan `class_weight="balanced"` dan pembagian *stratified* `80:20` dengan `random_state=42`.
- Normalisasi teks (lowercase, singkatan chat Indonesia, pembersihan tanda baca) & fit `TfidfVectorizer` dilakukan **setelah** split train/test hanya pada split latih untuk mencegah kebocoran kosakata.

### 2. Water Potability Tabular (`src/depot_models.py`)
- Ditemukan **ketidakseimbangan kelas** (`0 / Tidak Layak`: `1.998` baris atau `61,0%`, `1 / Layak`: `1.278` baris atau `39,0%`) serta missing value besar pada `Sulfate` (`781`), `ph` (`491`), dan `Trihalomethanes` (`162`).
- Pembagian menggunakan `train_test_split(..., test_size=0.2, stratify=y, random_state=42)`, rekayasa fitur kimia-fisika `build_water_tabular_features` (`20` kolom: `9` fitur mentah + `3` *missingness flags* + `na_count` + `7` transformasi/rasio kimia), imputasi median di dalam `Pipeline` (`SimpleImputer(strategy="median")`), serta `class_weight="balanced"` sehingga informasi uji tidak bocor. Pemilihan kandidat memakai kriteria **CV seimbang ROC AUC & Macro-F1 (`cv_balanced_roc_auc_macro_f1`)**.

### 3. Water Image Vision (`src/depot_models.py`, `src/features.py`)
- Penggabungan `water-images` awal (`47` train + `14` test) dengan pasangan `dataset-air-bersih` & `dataset-air-kotor` dari Roboflow menghasilkan **`187` foto latih unik** (`101` `Clean-samples`, `86` `Dirty-samples`) serta **`73` foto uji murni** (`38` Clean, `35` Dirty) setelah deduplikasi versi augmentasi Roboflow (memilih salinan bebas *salt-and-pepper noise* serta memisahkan 1 foto `Bersih Keruh`).
- **Strategi augmentasi bebas kebocoran data:** Augmentasi deterministik **6x** (`Original`, `Mirror Horizontal`, `Flip Vertikal`, `Center Zoom 85%`, `Brightness 0.92x`, `Brightness 1.08x`) diterapkan **hanya pada split `train`** sehingga menghasilkan **`1.122` vektor latih**, sedangkan **`73` gambar split `test` tetap 100% murni**.
- Seluruh kandidat model juga memakai `class_weight="balanced"`, dan inferensi menerapkan zona ambang `0.65`: skor `>= 0.65` diklasifikasikan `CLEAN` atau `DIRTY`, sedangkan nilai tengah (`< 0.65`) dikembalikan sebagai **`UNCERTAIN`** agar gambar yang buram/di luar domain tidak langsung diklaim kotor.

---

## Perbandingan Model dan Hasil Evaluasi

Semua metrik berikut berasal dari laporan evaluasi resmi (`reports/metrics.json`, `reports/model_comparison.json`, `reports/depot_ml_metrics.json`, `reports/holdout_report.txt`).

### A. NLP Message Classifier (Test Split `131` baris & Holdout `50` baris)

| Kandidat Model | Accuracy | Macro F1 | Weighted F1 | Brier (lebih kecil lebih baik) | Status |
|---|---:|---:|---:|---:|---|
| **`tfidf_word_char_logreg`** | **0.9695** | **0.9691** | **0.9695** | 0.8475 | **Terpilih** |
| `tfidf_word12_logreg` | 0.9618 | 0.9619 | 0.9617 | 0.8019 | Kandidat |
| `tfidf_char35_logreg` | 0.9618 | 0.9614 | 0.9618 | 0.8148 | Kandidat |
| `tfidf_word12_svc` | 0.9466 | 0.9461 | 0.9460 | 0.8874 | Kandidat |
| `tfidf_word12_logreg_calibrated` | 0.9466 | 0.9461 | 0.9460 | 0.8751 | Kandidat |
| `tfidf_word12_nb` | 0.8702 | 0.8657 | 0.8658 | 0.7658 | Kandidat |

- **Evaluasi Holdout Eksternal (`50` pesan variasi baru):** Accuracy **`0.9200`**, Macro F1 **`0.8948`**, Weighted F1 **`0.92`**.
- **Alasan pemilihan:** `tfidf_word_char_logreg` (gabungan *n-gram* kata `(1, 2)` + karakter `(3, 5)` + `LogisticRegression` `C=4.0`, `class_weight="balanced"`) mencapai Macro F1 tertinggi (`0.9691`, CV Macro F1 `0.9476`), paling tahan terhadap typo/singkatan chat informal (`92,00%` pada holdout), dan tetap ringan saat runtime.
- **Confidence Threshold (`0.60` vs `0.70`):** Pada ambang `0.60`, cakupan pesan terproses adalah **`87,8%`** dengan akurasi lolos **`99,1%`**, sedangkan **`12,2%`** (`16` pesan) diarahkan meminta klarifikasi.

### B. Water Potability Tabular (`656` baris Test Split)

| Kandidat Model | Accuracy | Macro F1 | ROC AUC | CV ROC-AUC | Status |
|---|---:|---:|---:|---:|---|
| **`random_forest`** (`max_depth=10, min_samples_leaf=5, balanced`) | **0.6570** | **0.6281** | **0.6813** | **0.6751** | **Terpilih** |
| `hist_gradient_boosting` | 0.6250 | 0.6055 | 0.6722 | 0.6614 | Kandidat |
| `extra_trees` | 0.6280 | 0.6199 | 0.6655 | 0.6505 | Kandidat |
| `logistic_regression` | 0.5838 | 0.5737 | 0.6309 | 0.5926 | Kandidat |

- **Alasan pemilihan:** Selain menggabungkan prediksi ML dengan aturan ambang batas Permenkes (`pH 6.5–8.5`, `TDS < 300 ppm`), **Random Forest** yang diregularisasi (`class_weight="balanced"` + 20 fitur turunan) menyeimbangkan kelas secara signifikan (**Macro F1 naik ke `0.6281`** dengan **ROC AUC tertinggi `0.6813`** dan skor CV terbaik `0.6751`).

### C. Water Visual Cleanliness (`73` foto Test Split murni)

Kombinasi fitur: **MobileNetV3-Small ONNX (`576-d`, passthrough) + statistik warna/HSV/tepi (`20-d`, `RobustScaler` berbobot `0.10`) = `596` dimensi**.

| Kandidat Model | Cross Mean Acc | Cross Mean F1 | Cross Mean AUC | RF→KG Acc | KG→RF Acc | Internal Acc | Internal F1 | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`logistic_regression`** (`C=5.0, class_weight="balanced"`) | **0.8284** | **0.8153** | **0.9785** | **0.9180** | **0.7387** | 0.9863 | 0.9863 | **Terpilih** |
| `svm_rbf` (`C=2.0, class_weight="balanced"`) | 0.6993 | 0.6369 | 0.9641 | 0.7705 | 0.6281 | 0.9863 | 0.9863 | Kandidat |
| `random_forest` (`max_depth=8, min_samples_leaf=3, balanced`) | 0.6024 | 0.5212 | 0.9008 | 0.6721 | 0.5327 | 0.9863 | 0.9863 | Kandidat |

- **Audit Near-Duplicate & Seleksi Anti-Overfit:** Penggabungan `water-images` awal (`47` train + `14` test Kaggle) dengan pasangan `dataset-air-bersih` & `dataset-air-kotor` (`140` train + `59` test Roboflow) menghasilkan `187` foto latih (`1.122` vektor aug 6x) dan `73` foto uji internal. Audit *cosine similarity* embedding MobileNetV3 menemukan **`54/73` foto test (`73,97%`, mean max cosine `0.9413`)** bersifat *near-duplicate* sesi foto yang sama (`> 0.95`, Roboflow `46/59`, Kaggle `8/14`), sedangkan **uji lintas domain (`KG vs RF` dan `RF vs KG`) memiliki `0` foto near-duplicate (`> 0.95`)**. Oleh karena itu, pipeline `src/depot_models.py` memilih **`logistic_regression`** via **`cross_dataset_mean_macro_f1`** (**Mean Macro F1 `0.8153`**, **Mean ROC AUC `0.9785`**, **Mean Accuracy `0.8284`**, `RF→KG 91,80%` Acc, `KG→RF 73,87%` Acc / `99,86%` AUC).

---

## Struktur Proyek

```text
services/message-classifier/
├── app/
│   ├── main.py                 # REST API FastAPI
│   ├── model_service.py        # Loader & inferensi NLP Intent Classifier
│   ├── depot_ml_service.py     # Loader & inferensi Water Tabular & Water Image
│   └── schemas.py              # Skema validasi request/response Pydantic
├── src/
│   ├── config.py               # Konfigurasi path, label, ambang, dan seed tetap
│   ├── preprocessing.py        # Normalisasi teks chat Bahasa Indonesia
│   ├── train.py                # Pipeline training NLP + memanggil train_depot_models()
│   ├── depot_models.py         # Pipeline training & komparasi model Depot ML
│   ├── features.py             # Ekstraktor MobileNetV3 ONNX (576-d) + statistik warna (20-d) & augmentasi 6x
│   └── evaluate.py             # Evaluasi model & generasi confusion matrix
├── notebooks/
│   ├── 01_explorasi_dan_training.ipynb
│   └── 02_eksplorasi_dan_training_depot_ml.ipynb
├── data/raw/
│   ├── dataset.csv & dataset_holdout.csv
│   ├── water-tabular/water_potability.csv
│   └── water-images/{train,test}/{Clean-samples,Dirty-samples}/
├── models/
│   └── mobilenet_v3_small.onnx # Backbone ONNX (artefak .joblib dibangun saat `python -m src.train`)
├── reports/
│   ├── metrics.json, model_comparison.json, threshold_analysis.json
│   ├── depot_ml_metrics.json, classification_report.txt, holdout_report.txt
│   └── confusion_matrix.png
├── tests/
│   ├── test_api.py             # 14 test kontrak HTTP NLP API
│   ├── test_depot_ml.py        # 2 test integrasi endpoint Depot ML
│   ├── test_model_service.py   # 7 test unit preprocessing, threshold, & validasi
│   └── test_rag.py             # 1 test siklus penuh FAISS RAG
├── render.yaml                 # Konfigurasi deploy Render (pip install && python -m src.train)
└── requirements.txt
```

---

## Kontrak Endpoint API

Dokumentasi interaktif tersedia di `GET /docs` (Swagger UI), misalnya di deployment Render:
[`https://capstone-asah-2026-model.onrender.com/docs`](https://capstone-asah-2026-model.onrender.com/docs)

| Method | Path | Fungsi |
|---|---|---|
| `GET` | `/` | Ringkasan API, kesiapan ke-3 model, serta tautan `/docs` dan `/health` |
| `GET` | `/health` | Status kesehatan service, kesiapan model NLP, serta status `depot_models_loaded` (`water_tabular`, `water_image`) |
| `GET` | `/model-info` | Versi, daftar 6 label, metrik evaluasi NLP (`metrics.json`), dan disclaimer |
| `POST` | `/classify` | Klasifikasi 1 teks (`{"text": "..."}`) -> `label`, `confidence`, `needs_clarification`, `next_action`, `alternatives` |
| `GET` | `/depot-model-info` | Informasi model terpilih, metrik evaluasi, jumlah data & dimensi fitur model Depot ML (`water_tabular` & `water_image`) |
| `POST` | `/predict-water-quality` | Input opsional parameter kimia (`ph`, `tds_ppm`, `turbidity_ntu`, dll.) &/atau `image_base64` -> `risk_status` (`AMAN`/`WASPADA`/`PERLU_TINDAKAN`), `tabular_prediction`, `image_prediction` (`CLEAN`/`DIRTY`/`UNCERTAIN`), dan rekomendasi teknis |
| `GET` | `/rag/status` | Status vector store FAISS (`IndexFlatIP`), dimensi, total chunk terindeks, dan `version_hash` |
| `POST` | `/rag/sync` | Membangun / memperbarui indeks FAISS dari chunk pengetahuan depot & vektor embedding |
| `POST` | `/rag/search` | Mencari *top-K* dokumen depot paling relevan berdasarkan *cosine similarity* embedding query (mendukung filter `source_types`) |

### Contoh Pemakaian API Publik (Tanpa API Key)

Seluruh endpoint di atas **terbuka untuk publik (tanpa autentikasi/API key)** melalui Swagger UI [`/docs`](https://capstone-asah-2026-model.onrender.com/docs), `curl`, Postman, maupun panggilan server-to-server. *(Catatan: pada Render tier gratis, permintaan pertama setelah server idle membutuhkan jeda cold-start ±30–60 detik, dan saat ini API belum mengaktifkan `CORSMiddleware` untuk `fetch` langsung dari browser lintas domain tanpa proxy).*

#### 1. Cek Kesiapan Layanan (`GET /health`)
```bash
curl https://capstone-asah-2026-model.onrender.com/health
```

#### 2. Klasifikasi Intent Pesan (`POST /classify`)
```bash
curl -X POST https://capstone-asah-2026-model.onrender.com/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "berapa harga galon isi ulang 19L?"}'
```

#### 3. Prediksi Kualitas Air Tabular & Visual (`POST /predict-water-quality`)
Dapat mengirim parameter kimia saja (`ph`, `tds_ppm`, `turbidity_ntu`, dll.), foto sampel air (`image_base64`), atau keduanya sekaligus:
```bash
curl -X POST https://capstone-asah-2026-model.onrender.com/predict-water-quality \
  -H "Content-Type: application/json" \
  -d '{"ph": 7.2, "tds_ppm": 120, "turbidity_ntu": 1.1}'
```

#### 4. Sinkronisasi & Pencarian Vektor RAG (`POST /rag/sync` & `POST /rag/search`)
```bash
curl -X POST https://capstone-asah-2026-model.onrender.com/rag/sync \
  -H "Content-Type: application/json" \
  -d '{
    "version_hash": "v1",
    "chunks": [
      {
        "chunk_id": "faq-1",
        "source_type": "faq",
        "title": "Jam Buka",
        "content": "Depot buka setiap hari pukul 07.00 - 21.00 WIB.",
        "embedding": [0.1, 0.9, 0.0, 0.0]
      }
    ]
  }'

curl -X POST https://capstone-asah-2026-model.onrender.com/rag/search \
  -H "Content-Type: application/json" \
  -d '{"query_embedding": [0.1, 0.9, 0.0, 0.0], "top_k": 3}'
```

---

## Menjalankan Secara Lokal & Melatih Ulang Model

```bash
cd services/message-classifier
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Latih ketiga model aktif (NLP Intent + Water Tabular + Water Image)
python -m src.train

# Jalankan server API
uvicorn app.main:app --reload --port 8000
```

---

## Pengujian (`pytest` — 24 Kasus Uji)

Suite pengujian otomatis di [tests/](tests/) memverifikasi kontrak API, ketiga model ML aktif, dan vector store FAISS RAG (`24 passed`):

```bash
pytest -v
```

Ringkasan cakupan uji:
- **`tests/test_api.py` (14 test):** Endpoint `/` (service overview), `/health`, `/model-info`, bentuk output `/classify` untuk ke-6 kategori label, penolakan input kosong/spasi/`>500` karakter/field hilang (`400`/`422`), dan status `503` bila artefak model tidak tersedia.
- **`tests/test_depot_ml.py` (2 test):** Kesiapan model Depot ML di `/health` dan `/depot-model-info` (memastikan backbone `mobilenet_v3_small+color` `596` dimensi, `selection_criterion`, `cross_dataset_metrics`, & `similarity_audit` aktif) serta prediksi `/predict-water-quality`.
- **`tests/test_model_service.py` (7 test):** Pelaporan model missing, validasi panjang & whitespace input, konsistensi `confidence_threshold`, pengurutan probabilitas `alternatives`, dan trimming teks.
- **`tests/test_rag.py` (1 test komprehensif):** Siklus penuh FAISS `/rag/status`, `/rag/sync`, pencarian kemiripan kosinus `/rag/search`, filter `source_types`, validasi ketidakcocokan dimensi (`400`), dan reset indeks kosong.
