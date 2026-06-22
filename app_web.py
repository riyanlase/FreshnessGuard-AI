import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# ==========================================
# 1. KONFIGURASI HALAMAN WEB
# ==========================================
st.set_page_config(
    page_title="FreshnessGuard AI",
    page_icon="🍎",
    layout="centered"
)

# Kustomisasi CSS diperbaiki agar teks di dalam kotak wajib berwarna gelap/kontras
st.markdown("""
    <style>
    .main-title { font-size: 38px; font-weight: bold; color: #2E7D32; text-align: center; }
    .sub-title { font-size: 18px; text-align: center; color: #555555; margin-bottom: 30px; }
    
    /* Box Rekomendasi Segar (Teks Hijau Gelap) */
    .box-rekomendasi { 
        background-color: #f1f8e9; 
        padding: 15px; 
        border-radius: 10px; 
        border-left: 5px solid #81c784;
    }
    .box-rekomendasi, .box-rekomendasi h4, .box-rekomendasi li, .box-rekomendasi b {
        color: #1b5e20 !important;
    }
    
    /* Box Peringatan Busuk (Teks Cokelat/Oranye Gelap) */
    .box-peringatan { 
        background-color: #fff3e0; 
        padding: 15px; 
        border-radius: 10px; 
        border-left: 5px solid #ffb74d;
    }
    .box-peringatan, .box-peringatan h4, .box-peringatan li, .box-peringatan b {
        color: #e65100 !important;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🍎 FreshnessGuard AI</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Solusi Cerdas Deteksi Kesegaran Bahan Pangan untuk Mengurangi Food Waste</div>', unsafe_allow_html=True)

# Informasi singkat dampak projek (Nilai plus untuk presentasi)
col_info1, col_info2 = st.columns(2)
with col_info1:
    st.metric(label="🎯 Target SDGs", value="Poin 12", delta="Konsumsi Bertanggung Jawab")
with col_info2:
    st.metric(label="💻 Arsitektur Model", value="EfficientNetB0", delta="Transfer Learning & Augmentasi")

# ==========================================
# 2. MEMUAT MODEL YANG SUDAH DILATIH
# ==========================================
IMAGE_SIZE = (224, 224)
class_names = ['Busuk', 'Segar'] 

@st.cache_resource
def load_my_model():
    if os.path.exists('model_freshness_guard.h5'):
        return tf.keras.models.load_model('model_freshness_guard.h5')
    else:
        return None

model = load_my_model()

if model is None:
    st.error("❌ File model 'model_freshness_guard.h5' tidak ditemukan! Silakan jalankan 'app.py' terlebih dahulu.")
else:
    st.success("✅ Sistem Kecerdasan Buatan Siap Digunakan!")

    # ==========================================
    # 3. FITUR INPUT IMAGES
    # ==========================================
    st.write("---")
    st.write("### 📸 Silakan Masukkan Gambar Bahan Pangan:")
    
    tab1, tab2 = st.tabs(["📤 Unggah File Gambar", "📷 Ambil Foto dari Kamera"])
    uploaded_file = None
    
    with tab1:
        file_input = st.file_uploader("Pilih file gambar (JPG/PNG)...", type=["jpg", "jpeg", "png"])
        if file_input is not None:
            uploaded_file = file_input
            
    with tab2:
        camera_input = st.camera_input("Arahkan objek ke webcam:")
        if camera_input is not None:
            uploaded_file = camera_input

    # ==========================================
    # 4. PROSES PREDIKSI & REKOMENDASI SOLUSI
    # ==========================================
    if uploaded_file is not None:
        img = Image.open(uploaded_file)
        st.image(img, caption="Gambar yang siap dianalisis", use_container_width=True)
        
        if st.button("🔍 Jalankan Analisis AI"):
            with st.spinner('Model EfficientNet sedang menganalisis tekstur gambar...'):
                # Preprocessing
                img_resized = img.resize(IMAGE_SIZE)
                x = tf.keras.utils.img_to_array(img_resized)
                x = np.expand_dims(x, axis=0)
                
                # Prediksi
                prediction = model.predict(x)
                st.write("### 📊 Hasil Keputusan AI:")
                
                # JIKA NILAI > 0.5 BERARTI SEGAR
                if prediction[0][0] > 0.5:
                    skor = prediction[0][0] * 100
                    st.success(f"✨ Hasil: **{class_names[1].upper()}** (Tingkat Keyakinan: {skor:.2f}%)")
                    st.balloons()
                    
                    # Fitur Solusi Penyimpanan
                    st.markdown("""
                    <div class="box-rekomendasi">
                        <h4>💡 Tips Penyimpanan Agar Tetap Awet:</h4>
                        <ul>
                            <li><b>Kontrol Suhu:</b> Simpan di area lemari es khusus buah/sayur (suhu ideal 4-7°C).</li>
                            <li><b>Pisahkan Etilen:</b> Jangan campur apel/pisang matang dengan sayuran hijau karena gas etilen mempercepat kelayuan.</li>
                            <li><b>Hindari Kelembaban Berlebih:</b> Pastikan bahan kering sebelum disimpan agar jamur tidak tumbuh.</li>
                        </ul>
                    </div>
                    """, unsafe_allow_html=True)
                
                # JIKA NILAI <= 0.5 BERARTI BUSUK
                else:
                    skor = (1 - prediction[0][0]) * 100
                    st.error(f"🚨 Hasil: **{class_names[0].upper()}** (Tingkat Keyakinan: {skor:.2f}%)")
                    
                    # Fitur Solusi Food Waste
                    st.markdown("""
                    <div class="box-peringatan">
                        <h4>💡 Tips Penanganan Tindak Lanjut (Mengurangi Sampah):</h4>
                        <ul>
                            <li><b>Jangan langsung dibuang ke TPA:</b> Pisahkan dari bahan makanan segar lain agar pembusukan tidak menular.</li>
                            <li><b>Kompos Organik:</b> Manfaatkan buah/sayur busuk ini menjadi pupuk kompos buatan rumah untuk tanaman Anda.</li>
                            <li><b>Bioreaktor/Maggot BSF:</b> Jika Anda memiliki peternakan mini, bahan ini sangat baik untuk pakan maggot.</li>
                        </ul>
                    </div>
                    """, unsafe_allow_html=True)