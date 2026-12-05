import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

# ==============================================================================
# KONFIGURASI HALAMAN & KONSTANTA
# ==============================================================================
st.set_page_config(
    page_title="Klasifikasi Penyakit Daun Teh",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="expanded",
)

IMG_SIZE = (224, 224)
MODEL_PATH = Path("artifacts/best_tea_leaf_model.keras")
CLASSES_PATH = Path("artifacts/class_names.json")
TEST_DIR = Path("dataset_split/test")

DEFAULT_CLASS_NAMES = [
    "Anthracnose",
    "algal leaf",
    "bird eye spot",
    "brown blight",
    "gray light",
    "healthy",
    "red leaf spot",
    "white spot",
]

DISEASE_INFO = {
    "healthy": {
        "nama_id": "Daun Sehat (Healthy)",
        "penyebab": "Tidak terdeteksi infeksi patogen atau gangguan penyakit.",
        "gejala": "Permukaan daun berwarna hijau segar merata tanpa bercak nekrotik maupun perubahan warna abnormal.",
        "saran": "Pertahankan pemupukan berimbang, sanitasi kebun, dan pemantauan rutin untuk menjaga kesehatan tanaman.",
    },
    "Anthracnose": {
        "nama_id": "Antraknosa (Anthracnose)",
        "penyebab": "Jamur Colletotrichum spp.",
        "gejala": "Bercak cokelat tua hingga kehitaman yang melebar dari tepi atau ujung daun, sering disertai batas kuning.",
        "saran": "Pangkas dan musnahkan daun terinfeksi, kurangi kelembapan berlebih dengan pemangkasan naungan, serta gunakan fungisida sesuai anjuran.",
    },
    "algal leaf": {
        "nama_id": "Bercak Daun Alga / Karat Merah (Algal Leaf Spot)",
        "penyebab": "Alga parasitik Cephaleuros virescens.",
        "gejala": "Bercak bulat sedikit menonjol berwarna jingga kemerahan hingga cokelat keabu-abuan dengan tekstur seperti beludru.",
        "saran": "Perbaiki sirkulasi udara dan drainase kebun, kurangi naungan yang terlalu rapat, dan lakukan pemangkasan sanitasi.",
    },
    "bird eye spot": {
        "nama_id": "Bercak Mata Burung (Bird Eye Spot)",
        "penyebab": "Jamur Cercospora theae.",
        "gejala": "Bercak-bercak kecil berbentuk bulat dengan bagian tengah kelabu/putih pucat dan tepi cokelat kemerahan menyerupai mata burung.",
        "saran": "Singkirkan daun yang terinfeksi berat, jaga jarak tanam agar tidak terlalu lembap, dan aplikasikan fungisida protektif bila diperlukan.",
    },
    "brown blight": {
        "nama_id": "Hawar Cokelat (Brown Blight)",
        "penyebab": "Jamur Colletotrichum camelliae.",
        "gejala": "Bercak cokelat kekuningan hingga cokelat tua yang menyatu membentuk area nekrotik luas pada helai daun.",
        "saran": "Hindari stres tanaman akibat kekeringan atau sinar matahari ekstrem, buang bagian daun sakit, dan tingkatkan nutrisi tanaman.",
    },
    "gray light": {
        "nama_id": "Hawar Kelabu (Gray Blight)",
        "penyebab": "Jamur Pestalotiopsis theae.",
        "gejala": "Bercak berwarna abu-abu pucat hingga kecokelatan dengan cincin konsentris tipis dan bintik hitam kecil (tubuh buah jamur).",
        "saran": "Lakukan pemangkasan bagian terinfeksi, jaga kebersihan alat petik, dan hindari pelukaan daun saat pemanenan.",
    },
    "red leaf spot": {
        "nama_id": "Bercak Daun Merah (Red Leaf Spot)",
        "penyebab": "Jamur Phoma theicola / patogen bercak merah daun teh.",
        "gejala": "Bercak berwarna merah kecokelatan hingga merah bata yang tersebar pada permukaan daun tua maupun muda.",
        "saran": "Petik dan musnahkan daun bergejala untuk menekan sumber inokulum serta atur kelembapan tajuk tanaman.",
    },
    "white spot": {
        "nama_id": "Bercak Putih (White Spot)",
        "penyebab": "Jamur Phyllosticta theaefolia / kondisi kelembapan tinggi.",
        "gejala": "Bercak kecil berwarna putih keabu-abuan dengan tepi gelap yang jelas pada permukaan atas daun.",
        "saran": "Kurangi kelembapan berlebih di sekitar tajuk, perbaiki aerasi kebun, dan pantau penyebaran pada pucuk muda.",
    },
}


# ==============================================================================
# FUNGSI PEMUATAN MODEL & PREDIKSI
# ==============================================================================
@st.cache_resource(show_spinner="Memuat model klasifikasi...")
def load_classification_model():
    if not MODEL_PATH.exists():
        return None
    return tf.keras.models.load_model(MODEL_PATH, safe_mode=False)


def load_class_names() -> list[str]:
    if CLASSES_PATH.exists():
        with open(CLASSES_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return DEFAULT_CLASS_NAMES


def preprocess_and_predict(
    pil_image: Image.Image,
    model: tf.keras.Model,
    class_names: list[str],
) -> tuple[pd.DataFrame, float]:
    rgb_image = pil_image.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    img_array = np.array(rgb_image, dtype=np.float32)
    img_batch = np.expand_dims(img_array, axis=0)

    start_time = time.perf_counter()
    probs = model.predict(img_batch, verbose=0)[0]
    latency_ms = (time.perf_counter() - start_time) * 1000.0

    df_probs = pd.DataFrame(
        {
            "Kelas": class_names,
            "Probabilitas": probs,
            "Persentase (%)": probs * 100.0,
        }
    ).sort_values(by="Probabilitas", ascending=False).reset_index(drop=True)

    return df_probs, latency_ms


# ==============================================================================
# SIDEBAR KONFIGURASI (SIAP DEPLOY)
# ==============================================================================
with st.sidebar:
    st.header("⚙️ Pengaturan Deteksi")
    confidence_threshold = st.slider(
        "Ambang Batas Keyakinan (%)",
        min_value=10,
        max_value=95,
        value=50,
        step=5,
        help="Menampilkan peringatan jika keyakinan tertinggi berada di bawah ambang ini.",
    )

    st.divider()
    st.subheader("ℹ️ Spesifikasi Arsitektur")
    st.markdown(
        """
        - **Backbone:** MobileNetV3Large
        - **Ukuran Input:** `224 × 224` px (RGB)
        - **Jumlah Kelas:** 8 Kelas (7 Penyakit + 1 Sehat)
        - **Pipeline:** Transfer Learning (2 Tahap)
        """
    )

    with st.expander("📋 Daftar Kelas Kondisi Daun"):
        for cls_key in DEFAULT_CLASS_NAMES:
            st.markdown(f"- {DISEASE_INFO[cls_key]['nama_id']}")

    st.divider()
    st.caption("Proyek Klasifikasi Penyakit Daun Teh")


# ==============================================================================
# KONTEN UTAMA DASHBOARD
# ==============================================================================
st.title("🍃 Dashboard Klasifikasi Penyakit Daun Teh")
st.markdown(
    "Unggah foto daun teh atau aktifkan kamera untuk mendeteksi kondisi kesehatan "
    "dan jenis penyakit daun secara otomatis menggunakan model **MobileNetV3Large**."
)

model = load_classification_model()
class_names = load_class_names()

if model is None:
    st.error(
        "Model klasifikasi belum tersedia di server. "
        "Pastikan artefak model sudah disertakan sebelum melakukan deployment."
    )
    st.stop()

# Pilihan Sumber Input Gambar
tab_upload, tab_camera = st.tabs(["📁 Unggah Gambar", "📷 Ambil Foto Kamera"])

selected_image = None
image_caption = ""

with tab_upload:
    uploaded_file = st.file_uploader(
        "Pilih gambar daun teh (JPG, JPEG, PNG, BMP, WEBP)",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )
    if uploaded_file is not None:
        selected_image = Image.open(uploaded_file)
        image_caption = f"File: {uploaded_file.name} ({selected_image.size[0]}×{selected_image.size[1]} px)"

    # Opsi uji cepat dari folder dataset_split/test jika tersedia
    if uploaded_file is None and TEST_DIR.exists():
        st.caption("Atau uji cepat menggunakan sampel acak dari dataset uji:")
        if st.button("🎲 Muat 1 Sampel Acak"):
            test_images = [
                p
                for p in TEST_DIR.rglob("*")
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            ]
            if test_images:
                rng = np.random.default_rng()
                chosen_path = test_images[int(rng.integers(0, len(test_images)))]
                st.session_state["sample_test_path"] = str(chosen_path)

        if "sample_test_path" in st.session_state and Path(st.session_state["sample_test_path"]).exists():
            sample_path = Path(st.session_state["sample_test_path"])
            selected_image = Image.open(sample_path)
            image_caption = f"Sampel Uji — Label Aktual: {sample_path.parent.name} ({sample_path.name})"

with tab_camera:
    camera_enabled = st.toggle(
        "Aktifkan Kamera",
        value=False,
        help="Kamera hanya akan menyala saat tombol ini diaktifkan.",
    )
    if camera_enabled:
        camera_file = st.camera_input("Arahkan kamera ke daun teh dan ambil foto")
        if camera_file is not None:
            selected_image = Image.open(camera_file)
            image_caption = f"Foto Kamera ({selected_image.size[0]}×{selected_image.size[1]} px)"
    else:
        st.info("Kamera saat ini nonaktif. Aktifkan tombol **Aktifkan Kamera** di atas untuk mulai mengambil foto.")

st.divider()

# ==============================================================================
# HASIL PREDIKSI & ANALISIS
# ==============================================================================
if selected_image is None:
    st.info("Silakan unggah gambar daun teh atau aktifkan kamera di atas untuk memulai prediksi.")
else:
    df_probs, latency_ms = preprocess_and_predict(selected_image, model, class_names)

    top_row = df_probs.iloc[0]
    top_class = top_row["Kelas"]
    top_conf = float(top_row["Persentase (%)"])

    col_img, col_res = st.columns([1, 1.35], gap="large")

    with col_img:
        st.subheader("🖼️ Gambar Input")
        st.image(selected_image, caption=image_caption, use_container_width=True)

    with col_res:
        st.subheader("🔍 Hasil Prediksi Model")

        if top_conf < confidence_threshold:
            st.warning(
                f"Tingkat keyakinan model (**{top_conf:.2f}%**) berada di bawah ambang batas "
                f"(**{confidence_threshold}%**). Pastikan gambar menampilkan daun teh dengan pencahayaan yang jelas."
            )

        info = DISEASE_INFO.get(
            top_class,
            {
                "nama_id": top_class,
                "penyebab": "-",
                "gejala": "-",
                "saran": "-",
            },
        )

        m1, m2 = st.columns(2)
        m1.metric("Prediksi Utama", info["nama_id"])
        m2.metric("Tingkat Keyakinan", f"{top_conf:.2f}%", delta=f"{latency_ms:.1f} ms")

        if top_class == "healthy":
            st.success(f"Status: **{info['nama_id']}** — Daun terdeteksi dalam kondisi sehat.")
        else:
            st.error(f"Terdeteksi Gejala: **{info['nama_id']}**")

        st.markdown("#### Top-3 Kandidat Kelas")
        for idx in range(min(3, len(df_probs))):
            row = df_probs.iloc[idx]
            label_display = DISEASE_INFO.get(row["Kelas"], {}).get("nama_id", row["Kelas"])
            st.write(f"**{idx + 1}. {label_display}** — `{row['Persentase (%)']:.2f}%`")
            st.progress(float(np.clip(row["Probabilitas"], 0.0, 1.0)))

    st.divider()

    col_chart, col_detail = st.columns([1.15, 1], gap="large")

    with col_chart:
        st.subheader("📊 Distribusi Probabilitas Seluruh Kelas")
        chart_df = df_probs[["Kelas", "Persentase (%)"]].set_index("Kelas")
        st.bar_chart(chart_df, horizontal=True)

        with st.expander("Lihat Tabel Probabilitas Lengkap"):
            st.dataframe(
                df_probs[["Kelas", "Persentase (%)"]].style.format({"Persentase (%)": "{:.2f}%"}),
                use_container_width=True,
                hide_index=True,
            )

    with col_detail:
        st.subheader("🩺 Informasi & Rekomendasi Penanganan")
        st.markdown(f"**Kondisi / Penyakit:** {info['nama_id']}")
        st.markdown(f"**Penyebab Utama:** {info['penyebab']}")
        st.markdown(f"**Ciri Visual Gejala:** {info['gejala']}")
        st.info(f"**Saran Penanganan:** {info['saran']}")