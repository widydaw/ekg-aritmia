"""Titik masuk aplikasi. Jalankan dengan:  streamlit run app.py

Menu: Beranda, Deteksi Aritmia, Tentang. Setiap tombol dan angka punya tombol ⓘ yang memunculkan penjelasan,
rumus, dan hitungannya. Aritmia dideteksi dengan aturan (src/arrhythmia.py), tanpa machine learning.
Halaman lama (Analisis Sinyal, Deteksi R, Klasifikasi) disimpan di cadangan-web-lama/pages/;
belajar.py dan deteksi.py adalah versi satu halaman sebelumnya dan tidak dipakai.
"""
import streamlit as st

pages = [
    st.Page("beranda.py", title="Beranda", icon=":material/home:", default=True),
    st.Page("pages/3_Deteksi_Aritmia.py", title="Deteksi Aritmia", icon=":material/ecg_heart:", url_path="Deteksi_Aritmia"),
    st.Page("pages/5_Tentang.py", title="Tentang", icon=":material/info:", url_path="Tentang"),
]
st.navigation(pages).run()
