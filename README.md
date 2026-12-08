# Tirta Mandiri AI & Machine Learning Service

Layanan **FastAPI Machine Learning & NLP** untuk ekosistem **Depot Air Minum Tirta Mandiri**.
Layanan ini menyediakan **4 model terlatih** dalam satu API servis (berjalan di Render) yang terhubung ke backend Node.js (**LangGraph + OpenRouter**) serta dashboard evaluasi **Streamlit Cloud**:

1. **Klasifikasi Intent Pesan Pelanggan (NLP)** — tahap pra-generatif sebelum orkestrasi **LangGraph (`StateGraph`) + OpenRouter**, untuk mengenali maksud pesan pelanggan, mengeluarkan *confidence score*, dan menentukan `next_action`.
2. **Prediksi Estimasi Waktu Pengantaran (`Delivery ETA`)** — model regresi **Ridge** berbasis jarak, cuaca, kepadatan lalu lintas, waktu pengantaran, jenis kendaraan, waktu persiapan, dan pengalaman kurir.
3. **Prediksi Potabilitas Air Tabular (`Water Tabular`)** — model klasifikasi **ExtraTrees** untuk menilai kelayakan air minum dari 9 parameter kimia-fisika (pH, TDS/`Solids`, kekerasan, kloramin, sulfat, konduktivitas, karbon organik, trihalometana, turbiditas).
4. **Inspeksi Visual Sampel Air & Filter (`Water Vision`)** — model klasifikasi **Logistic Regression** (dipilih berdasarkan **Cross-Dataset Mean Macro-F1** anti-overfit `Kaggle ↔ Roboflow`) di atas embedding **MobileNetV3-Small ONNX (`576` dimensi)** + **statistik warna & tepi (`20` dimensi)** = **596 fitur** untuk mendeteksi gambar air/katrid bersih (`CLEAN`), keruh/kotor (`DIRTY`), atau belum yakin (`UNCERTAIN`).

---

## Arsitektur dan Peran dalam Sistem

```text
Pelanggan (Web / WhatsApp / Telegram)
   │
   ▼
Backend Express.js + LangGraph StateGraph (Vercel)
   ├──► POST /classify               ──► Intent label, confidence, next_action
   ├──► POST /predict-delivery-eta   ──► Estimasi menit antar (ETA) + rentang min/max
   ├──► POST /predict-water-quality  ──► Skor risiko AMAN/WASPADA/PERLU_TINDAKAN + CLEAN/DIRTY/UNCERTAIN
   ├──► POST /rag/sync & /rag/search  ──► Indeks & pencarian vektor FAISS IndexFlatIP untuk sistem RAG
   └──► OpenRouter LLM & Embeddings + 5 Tools (harga, kualitas air, ETA, status pesanan, buat draf order)
```

> Catatan kontrak: Parameter `NEXT_ACTION_CONTINUE` di `.env` default-nya bernilai `"continue_to_gemini"` demi kompatibilitas kontrak awal API (`PROMPT-MODEL`), dan dapat diubah (mis. `"continue_to_openrouter"`) tanpa mengubah kode. Di aplikasi utama, tahap generatif sudah menggunakan **OpenRouter** melalui **LangGraph**.

---

## Teknologi yang Digunakan

| Komponen | Teknologi | Kegunaan |
|---|---|---|
| API & Serving | FastAPI, Uvicorn, Pydantic v2 | Endpoint REST + dokumentasi interaktif OpenAPI `/docs` |
| NLP Classifier | scikit-learn (`TfidfVectorizer` + `LogisticRegression`) | Klasifikasi 6 kategori maksud pesan pelanggan |
| Regresi & Tabular ML | scikit-learn (`Ridge`, `ExtraTreesClassifier`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`) | Prediksi Delivery ETA & potabilitas air tabular |
| Computer Vision Feature Extractor | **ONNX Runtime** (`mobilenet_v3_small.onnx`), **Pillow**, NumPy | Ekstraksi fitur embedding MobileNetV3-Small (576-d) + statistik warna/HSV/tepi (20-d) pada CPU hemat RAM |
| Klasifikasi Visual & Serialisasi | `LogisticRegression`, `SVC`, `RandomForestClassifier`, `joblib` | Klasifikasi gambar air/katrid bersih vs kotor & seleksi cross-dataset |
| Evaluasi & Visualisasi | Matplotlib, Pandas, scikit-learn metrics | Laporan klasifikasi, *confusion matrix*, *threshold analysis* |
| Vector Database (RAG) | **FAISS (`faiss-cpu==1.10.0`, `IndexFlatIP`)** | Penyimpanan & pencarian *cosine similarity* chunk pengetahuan depot untuk sistem RAG |
| Pengujian | pytest, HTTPX (`TestClient`) | Pengujian otomatis API, ML & FAISS RAG (25 test kasus) |

---

## Dataset dan Sumber Resmi

Semua dataset mentah terdokumentasi sumber dan lisensinya sesuai prinsip reproduktibilitas dan kepatuhan data:

| Tugas Model | Lokasi Dataset | Sumber Asli / Lisensi | Jumlah Data & Split |
|---|---|---|---|
| **1. Intent NLP Pesan** | `data/raw/dataset.csv`, `data/raw/dataset_holdout.csv` | Dataset internal berlabel sintetis Bahasa Indonesia milik tim (**Tirta Mandiri**) — disusun menyerupai gaya bahasa WhatsApp/chat pelanggan Indonesia | `655` baris utama (80:20 stratified -> `524` train / `131` test) + `50` baris *holdout* terpisah |
| **2. Delivery ETA** | `data/raw/delivery/Food_Delivery_Times.csv` | Kaggle: [`denkuznetz/food-delivery-time-prediction`](https://www.kaggle.com/datasets/denkuznetz/food-delivery-time-prediction) (Lisensi: **Apache 2.0**) | `1.000` baris (`800` train / `200` test, seed `42`) |
| **3. Water Tabular** | `data/raw/water-tabular/water_potability.csv` | Kaggle: [`adityakadiwal/water-potability`](https://www.kaggle.com/datasets/adityakadiwal/water-potability) (Data publik Kaggle) | `3.276` baris (`2.620` train / `656` test, 80:20 stratified, seed `42`) |
| **4. Water Image Vision** | `data/raw/water-images/` (`train/` & `test/`) | Gabungan Kaggle [`elvinagammed/clean-dirty-water-dataset`](https://www.kaggle.com/datasets/elvinagammed/clean-dirty-water-dataset) + Roboflow [`image-clasifikasi/dataset-air-bersih`](https://universe.roboflow.com/image-clasifikasi/dataset-air-bersih) & [`dataset-air-kotor`](https://universe.roboflow.com/image-clasifikasi/dataset-air-kotor) (`CC BY 4.0`, deduplikasi bersih) | `187` foto train asli (`101` Clean, `86` Dirty) -> `1.122` vektor latih via augmentasi 6x + `73` foto test murni (`38` Clean, `35` Dirty) |

Backbone visual `models/mobilenet_v3_small.onnx` diturunkan dari arsitektur **MobileNetV3-Small** pretrained ImageNet-1K (dikonversi ke format ONNX agar ringan dan stabil di server CPU 512 MB tanpa PyTorch saat runtime).

---

## Penanganan Data, Ketidakseimbangan Kelas, & Pencegahan Data Leakage

### 1. NLP Intent Classifier (`src/train.py`, `src/preprocessing.py`)
- Distribusi 6 kelas relatif seimbang (`harga_produk`: `104`, `pemesanan`: `112`, `jam_operasional`: `110`, `keluhan`: `115`, `informasi_umum`: `101`, `lainnya`: `113`; total `655`), tetap diterapkan `class_weight="balanced"` dan pembagian *stratified* `80:20` dengan `random_state=42`.
- Normalisasi teks (lowercase, singkatan chat Indonesia, pembersihan tanda baca) & fit `TfidfVectorizer` dilakukan **setelah** split train/test hanya pada split latih untuk mencegah kebocoran kosakata.

### 2. Delivery ETA (`src/depot_models.py`)
- Ditemukan nilai kosong pada `Weather` (`30`), `Traffic_Level` (`30`), `Time_of_Day` (`30`), dan `Courier_Experience_yrs` (`30`) dari `1.000` baris.
- Ditangani menggunakan `ColumnTransformer` + `SimpleImputer(strategy="median")` + `StandardScaler()` untuk fitur numerik (`Distance_km`, `Preparation_Time_min`, `Courier_Experience_yrs`) dan `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` untuk fitur kategorikal — di-fit **hanya** pada data latih (`800` baris).

### 3. Water Potability Tabular (`src/depot_models.py`)
- Ditemukan **ketidakseimbangan kelas** (`0 / Tidak Layak`: `1.998` baris atau `61,0%`, `1 / Layak`: `1.278` baris atau `39,0%`) serta missing value besar pada `Sulfate` (`781`), `ph` (`491`), dan `Trihalomethanes` (`162`).
- Pembagian menggunakan `train_test_split(..., test_size=0.2, stratify=y, random_state=42)` dan imputasi median di dalam `Pipeline` (`SimpleImputer(strategy="median")` + `StandardScaler()`) sehingga median tidak bocor dari set uji. Evaluasi diprioritaskan pada **ROC AUC** dan **Macro-F1** selain akurasi.

### 4. Water Image Vision (`src/depot_models.py`, `src/features.py`)
- Penggabungan `water-images` awal (`47` train + `14` test) dengan pasangan `dataset-air-bersih` & `dataset-air-kotor` dari Roboflow menghasilkan **`187` foto latih unik** (`101` `Clean-samples`, `86` `Dirty-samples`) serta **`73` foto uji murni** (`38` Clean, `35` Dirty) setelah deduplikasi versi augmentasi Roboflow (memilih salinan bebas *salt-and-pepper noise* serta memisahkan 1 foto `Bersih Keruh`).
- **Strategi augmentasi bebas kebocoran data:** Augmentasi deterministik **6x** (`Original`, `Mirror Horizontal`, `Flip Vertikal`, `Center Zoom 85%`, `Brightness 0.92x`, `Brightness 1.08x`) diterapkan **hanya pada split `train`** sehingga menghasilkan **`1.122` vektor latih**, sedangkan **`73` gambar split `test` tetap 100% murni**.
- Seluruh kandidat model juga memakai `class_weight="balanced"`, dan inferensi menerapkan zona ambang `0.65`: skor `>= 0.65` diklasifikasikan `CLEAN` atau `DIRTY`, sedangkan nilai tengah (`< 0.65`) dikembalikan sebagai **`UNCERTAIN`** agar gambar yang buram/di luar domain tidak langsung diklaim kotor.

---

## Perbandingan Model dan Hasil Evaluasi

Semua metrik berikut berasal dari laporan evaluasi resmi (`reports/metrics.json`, `reports/model_comparison.json`, `reports/depot_ml_metrics.json`, `reports/holdout_report.txt`).

### A. NLP Message Classifier (Test Split `131` baris & Holdout `50` baris)

| Kandidat Model | Accuracy | Macro F1 | Weighted F1 | Brier (lebih kecil lebih baik) | Status |
|---|---:|---:|---:|---:|---|
| **`tfidf_word12_logreg`** | **0.9618** | **0.9619** | **0.9617** | 0.8019 | **Terpilih** |
| `tfidf_char35_logreg` | 0.9618 | 0.9614 | 0.9618 | 0.8148 | Kandidat |
| `tfidf_word12_logreg_calibrated` | 0.9466 | 0.9461 | 0.9460 | 0.8751 | Kandidat |
| `tfidf_word12_svc` | 0.9466 | 0.9461 | 0.9460 | 0.8874 | Kandidat |
| `tfidf_word12_nb` | 0.8702 | 0.8657 | 0.8658 | 0.7658 | Kandidat |

- **Evaluasi Holdout Eksternal (`50` pesan variasi baru):** Accuracy **`0.88`**, Macro F1 **`0.8426`**, Weighted F1 **`0.88`**.
- **Alasan pemilihan:** `tfidf_word12_logreg` mencapai Macro F1 tertinggi (`0.9619`), menghasilkan probabilitas langsung melalui `predict_proba`, dan sangat cepat/ringan saat runtime.
- **Confidence Threshold (`0.60` vs `0.70`):** Pada ambang `0.60`, cakupan pesan terproses adalah **`80,9%`** dengan akurasi lolos **`99,1%`**, sedangkan **`19,1%`** (`25` pesan) diarahkan meminta klarifikasi.

### B. Delivery ETA Regression (`200` baris Test Split)

| Kandidat Model | MAE (menit) | RMSE (menit) | $R^2$ | Status |
|---|---:|---:|---:|---|
| **`ridge`** (`alpha=1.0`) | **6.068** | **8.954** | **0.8211** | **Terpilih** |
| `gradient_boosting` | 6.514 | 9.294 | 0.8073 | Kandidat |
| `random_forest` | 6.650 | 9.510 | 0.7982 | Kandidat |

- **Alasan pemilihan:** **Ridge Regression** mencatat kesalahan absolut rata-rata terendah (**MAE `6.068` menit**, **$R^2$ `0.8211`**) sekaligus stabil terhadap variasi jarak/fitur linier dan berukuran sangat kecil untuk inferensi cepat.

### C. Water Potability Tabular (`656` baris Test Split)

| Kandidat Model | Accuracy | Macro F1 | ROC AUC | Status |
|---|---:|---:|---:|---|
| **`extra_trees`** | 0.6479 | 0.4973 | **0.6733** | **Terpilih** |
| `random_forest` | 0.6707 | 0.5745 | 0.6683 | Kandidat |
| `gradient_boosting` | 0.6631 | 0.5670 | 0.6462 | Kandidat |
| `logistic_regression` | 0.5244 | 0.5186 | 0.5474 | Kandidat |

- **Alasan pemilihan:** Pemeringkatan skor probabilitas layak/tidak layak lebih penting daripada klasifikasi biner kaku karena sistem menggabungkan prediksi ML dengan aturan ambang batas Permenkes (`pH 6.5–8.5`, `TDS < 300 ppm`). **ExtraTrees** memiliki **ROC AUC tertinggi (`0.6733`)** untuk diskriminasi risiko.

### D. Water Visual Cleanliness (`73` foto Test Split murni)

Kombinasi fitur: **MobileNetV3-Small ONNX (`576-d`) + statistik warna/HSV/tepi (`20-d`) = `596` dimensi**.

| Kandidat Model | Cross Mean F1 | Cross Mean AUC | RF→KG Acc | KG→RF Acc | Internal Acc | Internal F1 | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| **`logistic_regression`** (`C=0.3, class_weight="balanced"`) | **0.6766** | **0.9291** | **0.8197** | **0.6131** | 0.9863 | 0.9863 | **Terpilih** |
| `random_forest` (`n_estimators=250, class_weight="balanced"`) | 0.5008 | 0.9013 | 0.6721 | 0.5126 | 0.9863 | 0.9863 | Kandidat |
| `svm_rbf` (`C=1.5, class_weight="balanced"`) | 0.4093 | 0.8745 | 0.4262 | 0.5477 | 1.0000 | 1.0000 | Overfit (ditolak) |

- **Audit Near-Duplicate & Seleksi Anti-Overfit:** Penggabungan `water-images` awal (`47` train + `14` test Kaggle) dengan pasangan `dataset-air-bersih` & `dataset-air-kotor` (`140` train + `59` test Roboflow) menghasilkan `187` foto latih (`1.122` vektor aug 6x) dan `73` foto uji internal (`5,28 MB`). Namun, audit *cosine similarity* embedding MobileNetV3 menemukan **`54/73` foto test (`73,97%`, mean max cosine `0.9413`)** bersifat *near-duplicate* sesi foto yang sama (`> 0.95`, Roboflow `46/59`, Kaggle `8/14`), sehingga `svm_rbf` tampak mencetak `100,0%` pada test internal namun anjlok menjadi `42,62%` saat diuji lintas domain (`RF→KG`). Oleh karena itu, pipeline `src/depot_models.py` memilih **`logistic_regression`** via **`cross_dataset_mean_macro_f1`** (`Mean Macro F1 0.6766`, `Mean ROC AUC 0.9291`, `RF→KG 81,97%` Acc).

---

## Struktur Proyek

```text
services/message-classifier/
├── app/
│   ├── main.py                 # REST API FastAPI (6 endpoint utama)
│   ├── model_service.py        # Loader & inferensi NLP Intent Classifier
│   ├── depot_ml_service.py     # Loader & inferensi Delivery ETA, Water Tabular, & Water Image
│   └── schemas.py              # Skema validasi request/response Pydantic
├── src/
│   ├── config.py               # Konfigurasi path, label, ambang, dan seed tetap
│   ├── preprocessing.py        # Normalisasi teks chat Bahasa Indonesia
│   ├── train.py                # Pipeline training NLP + memanggil train_depot_models()
│   ├── depot_models.py         # Pipeline training & komparasi 3 model Depot ML
│   ├── features.py             # Ekstraktor MobileNetV3 ONNX (576-d) + statistik warna (20-d) & augmentasi 6x
│   └── evaluate.py             # Evaluasi model & generasi confusion matrix
├── notebooks/
│   ├── 01_explorasi_dan_training.ipynb
│   └── 02_eksplorasi_dan_training_depot_ml.ipynb
├── data/raw/
│   ├── dataset.csv & dataset_holdout.csv
│   ├── delivery/Food_Delivery_Times.csv
│   ├── water-tabular/water_potability.csv
│   └── water-images/{train,test}/{Clean-samples,Dirty-samples}/
├── models/
│   └── mobilenet_v3_small.onnx # Backbone ONNX (artefak .joblib dibangun saat `python -m src.train`)
├── reports/
│   ├── metrics.json, model_comparison.json, threshold_analysis.json
│   ├── depot_ml_metrics.json, classification_report.txt, holdout_report.txt
│   └── confusion_matrix.png
├── tests/
│   ├── test_api.py             # 13 test kontrak HTTP NLP API
│   ├── test_depot_ml.py        # 3 test integrasi endpoint Depot ML
│   └── test_model_service.py   # 7 test unit preprocessing, threshold, & validasi
├── render.yaml                 # Konfigurasi deploy Render (pip install && python -m src.train)
└── requirements.txt
```

---

## Kontrak Endpoint API

Dokumentasi interaktif tersedia di `GET /docs` (Swagger UI), misalnya di deployment Render:
[`https://capstone-asah-2026-model.onrender.com/docs`](https://capstone-asah-2026-model.onrender.com/docs)

| Method | Path | Fungsi |
|---|---|---|
| `GET` | `/` | Ringkasan API, kesiapan ke-4 model, serta tautan `/docs` dan `/health` |
| `GET` | `/health` | Status kesehatan service, kesiapan model NLP, serta status `depot_models_loaded` (`delivery_eta`, `water_tabular`, `water_image`) |
| `GET` | `/model-info` | Versi, daftar 6 label, metrik evaluasi NLP (`metrics.json`), dan disclaimer |
| `POST` | `/classify` | Klasifikasi 1 teks (`{"text": "..."}`) -> `label`, `confidence`, `needs_clarification`, `next_action`, `alternatives` |
| `GET` | `/depot-model-info` | Informasi model terpilih, metrik evaluasi, jumlah data & dimensi fitur 3 model Depot ML |
| `POST` | `/predict-delivery-eta` | Input `distance_km`, `weather`, `traffic_level`, `time_of_day`, `vehicle_type`, `preparation_time_min`, `courier_experience_yrs` -> `estimated_minutes`, `min_minutes`, `max_minutes` |
| `POST` | `/predict-water-quality` | Input opsional parameter kimia (`ph`, `tds_ppm`, `turbidity_ntu`, dll.) &/atau `image_base64` -> `risk_status` (`AMAN`/`WASPADA`/`PERLU_TINDAKAN`), `tabular_prediction`, `image_prediction` (`CLEAN`/`DIRTY`/`UNCERTAIN`), dan rekomendasi teknis |
| `GET` | `/rag/status` | Status vector store FAISS (`IndexFlatIP`), dimensi, total chunk terindeks, dan `version_hash` |
| `POST` | `/rag/sync` | Membangun / memperbarui indeks FAISS dari chunk pengetahuan depot & vektor embedding |
| `POST` | `/rag/search` | Mencari *top-K* dokumen depot paling relevan berdasarkan *cosine similarity* embedding query (mendukung filter `source_types`) |

---

## Menjalankan Secara Lokal & Melatih Ulang Model

```bash
cd services/message-classifier
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Latih keempat model (NLP Intent + Delivery ETA + Water Tabular + Water Image)
python -m src.train

# Jalankan server API
uvicorn app.main:app --reload --port 8000
```

---

## Pengujian (`pytest` — 25 Kasus Uji)

Suite pengujian otomatis di [tests/](tests/) memverifikasi kontrak API, keempat model ML, dan vector store FAISS RAG (`25 passed`):

```bash
pytest -v
```

Ringkasan cakupan uji:
- **`tests/test_api.py` (14 test):** Endpoint `/` (service overview), `/health`, `/model-info`, bentuk output `/classify` untuk ke-6 kategori label, penolakan input kosong/spasi/`>500` karakter/field hilang (`400`/`422`), dan status `503` bila artefak model tidak tersedia.
- **`tests/test_depot_ml.py` (3 test):** Kesiapan ke-3 model di `/health` dan `/depot-model-info` (memastikan backbone `mobilenet_v3_small+color` `596` dimensi, `selection_criterion`, `cross_dataset_metrics`, & `similarity_audit` aktif), prediksi `/predict-delivery-eta`, serta `/predict-water-quality`.
- **`tests/test_model_service.py` (7 test):** Pelaporan model missing, validasi panjang & whitespace input, konsistensi `confidence_threshold`, pengurutan probabilitas `alternatives`, dan trimming teks.
- **`tests/test_rag.py` (1 test komprehensif):** Siklus penuh FAISS `/rag/status`, `/rag/sync`, pencarian kemiripan kosinus `/rag/search`, filter `source_types`, validasi ketidakcocokan dimensi (`400`), dan reset indeks kosong.
