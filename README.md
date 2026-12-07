# Tirta Mandiri AI & Machine Learning Service

Layanan **FastAPI Machine Learning & NLP** untuk ekosistem **Depot Air Minum Tirta Mandiri**.
Layanan ini menyediakan **4 model terlatih** dalam satu API servis (berjalan di Render) yang terhubung ke backend Node.js (**LangGraph + OpenRouter**) serta dashboard evaluasi **Streamlit Cloud**:

1. **Klasifikasi Intent Pesan Pelanggan (NLP)** — tahap pra-generatif sebelum orkestrasi **LangGraph (`StateGraph`) + OpenRouter**, untuk mengenali maksud pesan pelanggan, mengeluarkan *confidence score*, dan menentukan `next_action`.
2. **Prediksi Estimasi Waktu Pengantaran (`Delivery ETA`)** — model regresi **Ridge** berbasis jarak, cuaca, kepadatan lalu lintas, waktu pengantaran, jenis kendaraan, waktu persiapan, dan pengalaman kurir.
3. **Prediksi Potabilitas Air Tabular (`Water Tabular`)** — model klasifikasi **ExtraTrees** untuk menilai kelayakan air minum dari 9 parameter kimia-fisika (pH, TDS/`Solids`, kekerasan, kloramin, sulfat, konduktivitas, karbon organik, trihalometana, turbiditas).
4. **Inspeksi Visual Sampel Air & Filter (`Water Vision`)** — model klasifikasi **RandomForest** di atas embedding **MobileNetV3-Small ONNX (`576` dimensi)** + **statistik warna & tepi (`20` dimensi)** = **596 fitur** untuk mendeteksi gambar air/katrid bersih (`CLEAN`), keruh/kotor (`DIRTY`), atau belum yakin (`UNCERTAIN`).

> **Catatan pengembangan (branch `Amos`):** pipeline model kekeruhan air berbasis dataset **WaTur** (regresi NTU + klasifikasi biner) sudah disiapkan sebagai kandidat pengganti model `Water Vision` lama. Pipeline ini **belum diintegrasikan** ke endpoint `/predict-water-quality`; lihat bagian **Pipeline Kekeruhan Air (WaTur)** di bawah.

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
   └──► OpenRouter LLM + 5 Tools (harga, kualitas air, ETA, status pesanan, buat draf order)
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
| Klasifikasi Visual & Serialisasi | `RandomForestClassifier`, `joblib` | Klasifikasi gambar air/katrid bersih vs kotor & penyimpanan artefak |
| Regresi & Klasifikasi Kekeruhan | scikit-learn (`HistGradientBoostingRegressor`, `HistGradientBoostingClassifier`, `Ridge`, `LogisticRegression`), `joblib` | Estimasi NTU + keputusan layak/tidak dari fitur visual yang sama (pipeline WaTur) |
| Evaluasi & Visualisasi | Matplotlib, Pandas, scikit-learn metrics | Laporan klasifikasi, *confusion matrix*, *threshold analysis* |
| Pengujian | pytest, HTTPX (`TestClient`) | Pengujian otomatis API & layanan ML (24 test kasus) |

---

## Dataset dan Sumber Resmi

Semua dataset mentah terdokumentasi sumber dan lisensinya sesuai prinsip reproduktibilitas dan kepatuhan data:

| Tugas Model | Lokasi Dataset | Sumber Asli / Lisensi | Jumlah Data & Split |
|---|---|---|---|
| **1. Intent NLP Pesan** | `data/raw/dataset.csv`, `data/raw/dataset_holdout.csv` | Dataset internal berlabel sintetis Bahasa Indonesia milik tim (**Tirta Mandiri**) — disusun menyerupai gaya bahasa WhatsApp/chat pelanggan Indonesia | `655` baris utama (80:20 stratified -> `524` train / `131` test) + `50` baris *holdout* terpisah |
| **2. Delivery ETA** | `data/raw/delivery/Food_Delivery_Times.csv` | Kaggle: [`denkuznetz/food-delivery-time-prediction`](https://www.kaggle.com/datasets/denkuznetz/food-delivery-time-prediction) (Lisensi: **Apache 2.0**) | `1.000` baris (`800` train / `200` test, seed `42`) |
| **3. Water Tabular** | `data/raw/water-tabular/water_potability.csv` | Kaggle: [`adityakadiwal/water-potability`](https://www.kaggle.com/datasets/adityakadiwal/water-potability) (Data publik Kaggle) | `3.276` baris (`2.620` train / `656` test, 80:20 stratified, seed `42`) |
| **4. Water Image Vision** | `data/raw/water-images/` (`train/` & `test/`) | Kaggle: [`elvinagammed/clean-dirty-water-dataset`](https://www.kaggle.com/datasets/elvinagammed/clean-dirty-water-dataset) (Data publik Kaggle) | `47` foto train asli -> `282` vektor latih via augmentasi 6x + `14` foto test murni (`9` Clean, `5` Dirty) |
| **5. Water Turbidity (WaTur)** | `data/raw/watur/` (**di-clone lokal, tidak di-commit**; lihat `.gitignore`) | GitHub: [`lml418/WaTur-Water-Turbidity-Dataset`](https://github.com/lml418/WaTur-Water-Turbidity-Dataset) — dataset riset turbiditas air (**bukan sampel air minum**; air sintetis formazin/kaolin) | `18.367` gambar dipakai: Formazine `14.962`, Kaolin `2.149`, Clear Plastic `1.256`; `Text` `2.228` di-skip. Split per segmen 70/15/15 -> `12.859` train / `2.751` val / `2.757` test |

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
- Split latih asli berukuran kecil dan **tidak seimbang ~2:1** (`31` `Clean-samples` vs `16` `Dirty-samples`; total `47` gambar).
- **Strategi augmentasi bebas kebocoran data:** Augmentasi deterministik **6x** (`Original`, `Mirror Horizontal`, `Flip Vertikal`, `Center Zoom 85%`, `Brightness 0.92x`, `Brightness 1.08x`) diterapkan **hanya pada split `train`** sehingga menghasilkan **`282` vektor latih** (`186` Clean, `96` Dirty), sedangkan **`14` gambar split `test` tetap 100% murni** (`9` Clean, `5` Dirty).
- Seluruh kandidat model juga memakai `class_weight="balanced"`, dan inferensi menerapkan zona ambang `0.65`: skor `>= 0.65` diklasifikasikan `CLEAN` atau `DIRTY`, sedangkan nilai tengah (`< 0.65`) dikembalikan sebagai **`UNCERTAIN`** agar gambar yang buram/di luar domain tidak langsung diklaim kotor.

### 5. Water Turbidity / WaTur (`src/prepare_turbidity.py`, `src/train_turbidity.py`)
- **Sumber & pemilihan folder:** Formazine (`14.962`, standar lab, 9 level NTU `0–40`), Kaolin (`2.149`, lempung/turbidan berbeda), Clear Plastic (`1.256`, kondisi wadah paling mirip deployment), dan `Text` (`2.228`) **di-skip** karena tugasnya keterbacaan tulisan, bukan kekeruhan.
- **Anti-leakage frame video:** gambar dalam satu level berasal dari frame berurutan. Setiap level dibagi menjadi `20` segmen kontigu, lalu **segmen** (bukan gambar) diacak ke `train/val/test` dengan rasio `70/15/15`. Verifikasi: `196` blok, **tidak ada blok yang melintasi split**.
- **Label:** regresi `ntu` (numerik) + biner `CLEAN` bila `ntu <= 5` dan `DIRTY` bila `ntu > 5`; turunan 3 kelas `JERNIH <= 2.5`, `WASPADA 2.5–5`, `KERUH > 5`.
- **Fitur:** satu ekstraksi `MobileNetV3-Small ONNX (576-d)` + statistik warna/HSV/tepi (`20-d`) = `596` dimensi, dipakai bersama oleh dua kepala (regresi & klasifikasi) agar hemat waktu.
- **Cache fitur:** hasil ekstraksi disimpan ke `data/processed/turbidity_features_*.npz` (di-`.gitignore`) supaya eksperimen berikutnya tidak mengulang ekstraksi 18 ribu gambar.

---

## Perbandingan Model dan Hasil Evaluasi

Semua metrik berikut berasal dari laporan evaluasi resmi (`reports/metrics.json`, `reports/model_comparison.json`, `reports/depot_ml_metrics.json`, `reports/holdout_report.txt`, `reports/turbidity_metrics.json`, `reports/turbidity_metrics_all.json`).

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

### D. Water Visual Cleanliness (`14` foto Test Split murni)

Kombinasi fitur: **MobileNetV3-Small ONNX (`576-d`) + statistik warna/HSV/tepi (`20-d`) = `596` dimensi**.

| Kandidat Model | Accuracy | Macro F1 | ROC AUC | Status |
|---|---:|---:|---:|---|
| **`random_forest`** (`n_estimators=250, class_weight="balanced"`) | **0.9286** | **0.9251** | **1.0000** | **Terpilih** |
| `svm_rbf` | 0.9286 | 0.9251 | 1.0000 | Kandidat |
| `logistic_regression` | 0.9286 | 0.9251 | 1.0000 | Kandidat |

- **Dampak augmentasi & MobileNetV3:** Dengan dataset asli yang hanya `47` gambar, augmentasi 6x memperkaya ruang variasi latih menjadi `282` sampel tanpa menyentuh set uji (`14` gambar). Ketiga kandidat mencapai **Accuracy `92,9%`**, **Macro F1 `0,9251`**, dan **ROC AUC `1,0`**, dengan `random_forest` dipilih karena tahan *noise* warna dan tidak sensitif skala fitur non-linier.

### E. Water Turbidity (WaTur) — kandidat pengganti Water Vision

Kombinasi fitur sama: **MobileNetV3-Small ONNX (`576-d`) + statistik warna (`20-d`) = `596` dimensi**. Dua kepala dilatih dari satu ekstraksi fitur: **regresi NTU** dan **klasifikasi biner `<= 5 NTU`**. Kandidat yang dibandingkan: `Ridge`, `HistGradientBoostingRegressor`, `LogisticRegression`, dan `HistGradientBoostingClassifier` (RandomForest tidak dipakai karena ~9 menit pada `596` dimensi dengan MAE lebih buruk).

**Model deployment (dilatih dengan Formazine + Kaolin + Clear Plastic, `12.859` baris latih):**

| Dataset uji (segmen held-out) | n | MAE (NTU) | Akurasi classifier | False-clean |
|---|---:|---:|---:|---:|
| Formazine | 2.245 | 0.841 | 0.9795 | 4.35% |
| Clear Plastic | 192 | 0.640 | 1.0000 | 0.00% |
| Kaolin | 320 | 1.475 | 0.9469 | 8.21% |
| **Overall** | **2.757** | **0.901** | **0.9771** | **4.56%** |

- Model terpilih: **`HistGradientBoosting`** untuk regresi maupun klasifikasi. Metrik regresi overall: `R2 = 0.9845`, `Spearman = 0.9415`.
- **Keputusan `CLEAN`/`DIRTY` memakai kepala classifier**, bukan ambang dari regresi; regresi hanya untuk menampilkan estimasi NTU.

**Temuan penting — jangan latih hanya dengan Formazine:**

| Model | False-clean Kaolin | Akurasi Clear Plastic |
|---|---:|---:|
| Formazine-only | **86,3%** (air keruh disebut bersih) | 59,2% (over-predict) |
| Formazine + Kaolin + Clear Plastic | **8,2%** | 100% |

- Model Formazine-only juga menghasilkan `MAE 5.307 NTU` dan `R2 0.1811` pada Kaolin, jadi tidak layak dipakai lintas domain. Model deployment **wajib** menyertakan Kaolin dan Clear Plastic, sementara segmen held-out tetap disisakan untuk evaluasi jujur.
- **Catatan batas ambang:** pada level tepat `5 NTU`, regresi bisa memprediksi sedikit di atas `5` (mis. `5.14`) sementara classifier menyebut `CLEAN`. Untuk aplikasi, gunakan classifier sebagai keputusan utama dan tampilkan NTU sebagai estimasi.

---

## Pipeline Kekeruhan Air (WaTur) — dalam pengembangan

> **Status:** pipeline data + training **selesai** dan sudah di-push di branch `Amos`. **Belum diintegrasikan** ke endpoint `/predict-water-quality`; API saat ini masih memakai model `Water Vision` lama. Bagian ini mendokumentasikan pekerjaan tersebut agar bisa direview dan dilanjutkan.

> **Catatan penting — bukan sampel air minum:** dataset WaTur berisi **air sintetis buatan lab**, bukan air minum nyata. `Formazine` adalah standar kalibrasi kekeruhan, `Kaolin` adalah lempung. Model ini hanya **memperkirakan tingkat kekeruhan (NTU)**, **bukan** menentukan air layak diminum. Klaim potabilitas tetap membutuhkan parameter lain (pH, TDS, logam berat, mikroba) dan uji laboratorium.

### Alur

```text
git clone WaTur ──► data/raw/watur/
        │
        ▼
python -m src.prepare_turbidity
        │  manifest + split per segmen (20 segmen/level, 70/15/15)
        ▼
data/processed/turbidity_manifest_all.csv
        │
        ▼
python -m src.train_turbidity
        │  fitur MobileNetV3 (576) + warna (20) = 596
        │  ├── regresi NTU  (HistGradientBoostingRegressor)
        │  └── klasifikasi  (HistGradientBoostingClassifier, <=5 NTU)
        ▼
models/water_turbidity.joblib + reports/turbidity_metrics_all.json
```

### Perintah

```bash
# 1. Dataset (tidak di-commit; 20.596 file / ~61 MB)
git clone --depth 1 https://github.com/lml418/WaTur-Water-Turbidity-Dataset.git data/raw/watur

# 2. Manifest + split (semua dataset untuk model deployment)
python -m src.prepare_turbidity --data-dir data/raw/watur \
  --out data/processed/turbidity_manifest_all.csv \
  --split-datasets formazine,kaolin,clear_plastic

# 3. Training (butuh models/mobilenet_v3_small.onnx)
python -m src.train_turbidity --features both \
  --manifest data/processed/turbidity_manifest_all.csv \
  --out-model models/water_turbidity.joblib \
  --out-report reports/turbidity_metrics_all.json

# Uji cepat tanpa MobileNet (20 fitur warna, ~1-2 menit)
python -m src.train_turbidity --features color --sample-per-level 60 --no-cache
```

### Limitasi yang wajib ditulis di laporan

1. **Range hanya `0–40 NTU`**; di atas 40 model tidak punya referensi.
2. **Kekeruhan sintetis** (formazin & kaolin). Air depot nyata bisa mengandung biofilm, besi, atau warna organik yang belum pernah dilihat model.
3. **Wajib ikut protokol foto** dataset: wadah/botol plastik bening, latar A4 bertitik, jarak ~7 cm, cahaya alami, auto-mode mati. Foto di kondisi lain tidak dijamin valid.
4. **Wadah botol ≠ cup.** Jika aplikasi meminta user memakai cup, lakukan uji domain tambahan.
5. **Kaolin false-clean `8,2%`** pada model deployment. Untuk klaim keamanan air minum, pertimbangkan ambang yang lebih konservatif atau tampilkan `WASPADA` lebih awal.
6. **Evaluasi paling jujur** adalah mengumpulkan ±50–100 foto air depot nyata sebagai test set eksternal.
7. **Pipeline ini belum punya test otomatis**; verifikasi saat ini lewat `reports/turbidity_metrics*.json`.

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
│   ├── prepare_turbidity.py    # Manifest + split per segmen dataset WaTur (anti-leakage frame)
│   ├── train_turbidity.py      # Training regresi NTU + klasifikasi biner (MobileNet + warna)
│   └── evaluate.py             # Evaluasi model & generasi confusion matrix
├── notebooks/
│   ├── 01_explorasi_dan_training.ipynb
│   └── 02_eksplorasi_dan_training_depot_ml.ipynb
├── data/raw/
│   ├── dataset.csv & dataset_holdout.csv
│   ├── delivery/Food_Delivery_Times.csv
│   ├── water-tabular/water_potability.csv
│   ├── water-images/{train,test}/{Clean-samples,Dirty-samples}/
│   └── watur/                  # Dataset WaTur (di-clone lokal, tidak di-commit)
├── models/
│   ├── mobilenet_v3_small.onnx # Backbone ONNX (artefak .joblib dibangun saat `python -m src.train`)
│   └── water_turbidity.joblib  # Artefak model kekeruhan (`python -m src.train_turbidity`)
├── reports/
│   ├── metrics.json, model_comparison.json, threshold_analysis.json
│   ├── depot_ml_metrics.json, classification_report.txt, holdout_report.txt
│   ├── turbidity_metrics.json, turbidity_metrics_all.json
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

# (Opsional) Latih model kekeruhan WaTur. Dataset di-clone dulu (tidak di-commit):
#   git clone --depth 1 https://github.com/lml418/WaTur-Water-Turbidity-Dataset.git data/raw/watur
python -m src.prepare_turbidity --data-dir data/raw/watur --out data/processed/turbidity_manifest_all.csv --split-datasets formazine,kaolin,clear_plastic
python -m src.train_turbidity --features both --manifest data/processed/turbidity_manifest_all.csv --out-model models/water_turbidity.joblib --out-report reports/turbidity_metrics_all.json

# Jalankan server API
uvicorn app.main:app --reload --port 8000
```

---

## Pengujian (`pytest` — 24 Kasus Uji)

Suite pengujian otomatis di [tests/](tests/) memverifikasi kontrak API dan perilaku keempat model (`24 passed`):

```bash
pytest -v
```

Ringkasan cakupan uji:
- **`tests/test_api.py` (14 test):** Endpoint `/` (service overview), `/health`, `/model-info`, bentuk output `/classify` untuk ke-6 kategori label, penolakan input kosong/spasi/`>500` karakter/field hilang (`400`/`422`), dan status `503` bila artefak model tidak tersedia.
- **`tests/test_depot_ml.py` (3 test):** Kesiapan ke-3 model di `/health` dan `/depot-model-info` (memastikan backbone `mobilenet_v3_small+color` `596` dimensi aktif), prediksi `/predict-delivery-eta` jarak dekat vs jauh/macet, serta prediksi gabungan tabular + citra PNG di `/predict-water-quality`.
- **`tests/test_model_service.py` (7 test):** Pelaporan model missing, validasi panjang & whitespace input, konsistensi `confidence_threshold` (`0.60` vs `0.999` vs `0.0`), pengurutan probabilitas `alternatives`, dan trimming teks.

---

## Sumber & Sitasi

Dataset dan komponen pihak ketiga yang dipakai, khususnya pada pipeline kekeruhan air:

- **Dataset WaTur** — Lozano Wilches, L. M., Jantarakasem, C., Sioné, L., Templeton, M. R., & Mikolajczyk, K. (2022). *Estimating water turbidity from a smartphone camera.* 33rd British Machine Vision Conference (BMVC 2022), London, UK, p. 880. Repository: [`lml418/WaTur-Water-Turbidity-Dataset`](https://github.com/lml418/WaTur-Water-Turbidity-Dataset).
- **Versi jurnal** — Lozano Wilches, L. M., Jantarakasem, C., Sioné, L., Templeton, M. R., & Mikolajczyk, K. (2024). *Estimating drinking water turbidity using images collected by a smartphone camera.* AQUA — Water Infrastructure, Ecosystems and Society, 73(6), 1277. DOI: [10.2166/aqua.2024.085](https://doi.org/10.2166/aqua.2024.085).
- **MobileNetV3-Small** — Howard, A., Sandler, M., Chu, G., Chen, L.-C., Chen, B., Tan, M., Wang, W., Zhu, Y., Pang, R., Vasudevan, V., Le, Q. V., & Adam, H. (2019). *Searching for MobileNetV3.* Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV).
- **scikit-learn** — Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research, 12, 2825–2830.
- **ONNX Runtime** — Microsoft. *ONNX Runtime.* [https://onnxruntime.ai](https://onnxruntime.ai)

### Catatan penggunaan

- Dataset WaTur adalah **karya pihak ketiga** dan dipakai sebagai **adopsi/adaptasi** pendekatan, **bukan** metode baru. Repositori dataset tidak menyertakan file lisensi; gambar tidak di-commit ke repo ini (`data/raw/watur/` di-`.gitignore`) dan sebaiknya tidak di-redistribusi.
- Model kekeruhan hanya **memperkirakan NTU** (salah satu indikator kualitas air), **bukan** menentukan potabilitas atau kelayakan minum.
