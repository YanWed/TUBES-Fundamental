# 🍃 Klasifikasi Penyakit Daun Teh (Tea Leaf Disease Classification)

Aplikasi web interaktif berbasis **Deep Learning** untuk mendeteksi kondisi kesehatan dan mengklasifikasikan jenis penyakit pada daun teh secara otomatis. Model dibangun menggunakan pendekatan *Transfer Learning* dengan arsitektur **MobileNetV3Large** dan di-deploy menggunakan **Streamlit**.

---

## 📌 Tentang Proyek

Penyakit daun pada tanaman teh dapat menurunkan kualitas pucuk serta produktivitas panen apabila tidak dideteksi sejak dini. Proyek ini menyediakan sistem klasifikasi citra daun teh ke dalam **8 kelas** (7 jenis penyakit dan 1 kondisi daun sehat) lengkap dengan tingkat keyakinan (*confidence score*), distribusi probabilitas seluruh kelas, serta informasi penyebab, gejala visual, dan saran penanganannya.

### Daftar Kelas yang Dideteksi
| No | Label Kelas | Nama Kondisi / Penyakit | Patogen / Penyebab Utama |
| :-: | :--- | :--- | :--- |
| 1 | `healthy` | Daun Sehat (*Healthy*) | Tidak ada infeksi patogen |
| 2 | `Anthracnose` | Antraknosa (*Anthracnose*) | Jamur *Colletotrichum* spp. |
| 3 | `algal leaf` | Bercak Daun Alga / Karat Merah | Alga parasitik *Cephaleuros virescens* |
| 4 | `bird eye spot` | Bercak Mata Burung (*Bird Eye Spot*) | Jamur *Cercospora theae* |
| 5 | `brown blight` | Hawar Cokelat (*Brown Blight*) | Jamur *Colletotrichum camelliae* |
| 6 | `gray light` | Hawar Kelabu (*Gray Blight*) | Jamur *Pestalotiopsis theae* |
| 7 | `red leaf spot` | Bercak Daun Merah (*Red Leaf Spot*) | Jamur *Phoma theicola* |
| 8 | `white spot` | Bercak Putih (*White Spot*) | Jamur *Phyllosticta theaefolia* |

---

## 🧠 Arsitektur & Pipeline Model

- **Dataset:** *Identifying Disease in Tea Leaves* (Kaggle), dibagi secara *stratified* menjadi **70% Train**, **15% Validation**, dan **15% Test** dengan ukuran input `224 × 224` piksel (RGB).
- **Augmentasi Data (saat pelatihan):** *Random Horizontal & Vertical Flip*, *Random Rotation*, *Random Zoom*, *Random Brightness*, dan *Random Contrast*.
- **Arsitektur:** `MobileNetV3Large` (*pretrained* ImageNet) + `GlobalAveragePooling2D` + `BatchNormalization` + `Dropout(0.3)` + `Dense(8, softmax)`.
- **Strategi Pelatihan 2 Tahap:**
  1. **Feature Extraction:** Membekukan seluruh layer *backbone* dan melatih *classifier head* (`Adam`, `lr = 1e-3`).
  2. **Fine-Tuning:** Membuka 25 layer teratas *backbone* (kecuali layer `BatchNormalization`) untuk penyesuaian fitur daun teh (`Adam`, `lr = 1e-5`).
- **Format Ekspor:** Keras (`.keras`), TensorFlow `SavedModel`, dan TensorFlow Lite (`model.tflite`).

---

## 📁 Struktur Direktori

```text
├── app.py                                        # Aplikasi utama dashboard Streamlit
├── tea_leaf_disease_classification_clean.ipynb   # Notebook pelatihan, evaluasi, & konversi model
├── requirements.txt                              # Daftar dependensi Python
├── .gitignore                                    # Daftar file/folder yang diabaikan Git
├── README.md                                     # Dokumentasi proyek
└── artifacts/
    ├── best_tea_leaf_model.keras                 # Model terlatih terbaik (.keras)
    ├── class_names.json                          # Pemetaan urutan indeks kelas
    └── tflite/
        ├── model.tflite                          # Model terkonversi untuk perangkat edge/mobile
        └── label.txt                             # Daftar label untuk TFLite
```

---

## 🚀 Cara Instalasi & Menjalankan di Lokal

### 1. Clone Repository
```bash
git clone [https://github.com/USERNAME/NAMA-REPO.git](https://github.com/USERNAME/NAMA-REPO.git)
cd NAMA-REPO
```

### 2. Buat dan Aktifkan Virtual Environment
**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependensi
```bash
pip install -r requirements.txt
```

### 4. Jalankan Dashboard Streamlit
```bash
streamlit run app.py
```
Aplikasi akan terbuka secara otomatis di browser pada alamat `http://localhost:8501`.

---

## 🖥️ Panduan Penggunaan Dashboard

1. **Atur Ambang Batas Keyakinan (Opsional):**
   Gunakan *slider* **Ambang Batas Keyakinan (%)** pada panel *sidebar* sebelah kiri (default `50%`) untuk menentukan batas minimum tingkat keyakinan sebelum sistem menampilkan peringatan kualitas gambar.
2. **Pilih Metode Input Gambar:**
   - **Tab `📁 Unggah Gambar`:** Klik *Browse files* untuk mengunggah foto daun teh berformat `JPG`, `JPEG`, `PNG`, `BMP`, atau `WEBP`.
   - **Tab `📷 Ambil Foto Kamera`:** Aktifkan tombol **Aktifkan Kamera** untuk menyalakan kamera perangkat dan mengambil foto daun teh secara langsung. Kamera otomatis mati saat tombol dinonaktifkan.
3. **Baca Hasil Analisis:**
   - **Prediksi Utama & Tingkat Keyakinan:** Menampilkan nama kondisi/penyakit terdeteksi beserta persentase keyakinan dan waktu inferensi (`ms`).
   - **Top-3 Kandidat Kelas:** Menampilkan 3 kelas dengan probabilitas tertinggi.
   - **Distribusi Probabilitas:** Grafik batang dan tabel persentase untuk seluruh 8 kelas.
   - **Informasi & Rekomendasi Penanganan:** Penjelasan penyebab penyakit, ciri visual pada daun, serta langkah penanganan yang disarankan.

---