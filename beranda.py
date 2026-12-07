"""Halaman Beranda (dipanggil dari app.py lewat st.navigation): identitas, penjelasan proyek, dan diagram alur."""
import numpy as np
import streamlit as st

from src import ui
import streamlit.components.v1 as components

import importlib

from src import diagram

diagram = importlib.reload(diagram)   # selalu pakai versi terbaru src/diagram.py tanpa perlu menjalankan ulang server
from src.identitas import ANGGOTA, JUDUL, KELOMPOK, MATA_KULIAH, SUBJUDUL
from src.synthetic import beat_shape, make_profile
from src.ui import jelaskan

ui.page_setup("Beranda")

# ---------------------------------------------------------------- kepala
ui.eyebrow(f"{SUBJUDUL} · {KELOMPOK}")
st.title(JUDUL)
if MATA_KULIAH:
    st.caption(f"Mata kuliah: {MATA_KULIAH}")
c1, c2 = st.columns([1, 1.25], gap="large")
with c1.container(border=True):
    st.markdown(f"**{KELOMPOK}**")
    st.markdown("\n".join(f"{k}. {nama} — {nrp}" for k, (nrp, nama) in enumerate(sorted(ANGGOTA), 1)))
with c2:
    st.markdown("""**Tentang proyek.** Aplikasi ini menerima rekaman EKG, membersihkannya dengan filter digital, menemukan setiap
detak dengan algoritma Pan-Tompkins, lalu memakai interval RR dan bentuk QRS untuk memeriksa kecepatan jantung,
detak prematur, dan keteraturan irama. Dari hasil itu aplikasi menyimpulkan **ada tanda aritmia atau tidak**.""")
    jelaskan("""- **Latar belakang:** aritmia (gangguan irama jantung) sering muncul sesekali, sehingga perlu rekaman panjang.
  Memeriksa ribuan detak satu per satu melelahkan; pengolahan sinyal digital bisa membantu menandai detak yang mencurigakan.
- **Tujuan:** memahami dan menerapkan pengolahan sinyal digital pada EKG, dari berkas rekaman sampai deteksi aritmia.
- **Data:** MIT-BIH Arrhythmia Database (PhysioNet): 48 rekaman ±30 menit, 360 Hz, beranotasi ahli jantung.
- **Metode:** filter Butterworth, deteksi puncak R Pan-Tompkins, interval RR, kemiripan bentuk QRS (korelasi), dan
  aturan sederhana. Tanpa machine learning.
- **Yang dideteksi:** bradikardia, takikardia, dugaan detak prematur, dan irama tidak teratur (curiga fibrilasi atrium).
- **Batasan:** hanya untuk pembelajaran, **bukan alat diagnosis medis**.""", "Penjelasan proyek")
    st.markdown("**Tip:** setiap tombol bertanda **ⓘ** bisa diklik untuk memunculkan penjelasan, rumus, dan hitungannya.")

# ---------------------------------------------------------------- diagram alur
st.subheader("Diagram alur proyek")
st.caption("Tiga tahap besar: bagaimana kami **membuat** aplikasi, bagaimana aplikasi **mengolah** sinyal, dan bagaimana "
           "**membaca** hasilnya. Klik sebuah kotak untuk membuka penjelasannya, atau tekan **Putar alur** untuk melihatnya "
           "satu per satu.")

components.html(diagram.flow_html(), height=diagram.flow_height(), scrolling=True)
with st.expander("Lihat diagram dalam bentuk daftar (untuk layar kecil)"):
    for code, name, who, steps in diagram.flow_list():
        st.markdown(f"**{code} · {name}** ({who})")
        st.markdown("\n".join(f"- **{n}. {t}** ({s}): {d}" for n, t, s, d in steps), unsafe_allow_html=True)
jelaskan("""Diagram dibaca dari kiri ke kanan, lalu dari atas ke bawah di setiap kolom:

- **A · Membuat aplikasi:** langkah yang kami lakukan sekali saat membangun proyek (data, rancangan filter, detektor, aturan, web).
- **B · Mengolah sinyal:** langkah yang dijalankan aplikasi **setiap kali** sebuah rekaman dipilih atau diunggah.
- **C · Membaca hasil:** cara pengguna membaca grafik dan angka di halaman Deteksi Aritmia sampai ke kesimpulan.

Hasil dari kolom A (filter, detektor, aturan) dipakai oleh kolom B; keluaran kolom B dibaca di kolom C.
Kata "Langkah 1–5" merujuk ke bagian di halaman **Deteksi Aritmia**.""", "Cara membaca diagram")

pc = st.columns(3)
pc[0].page_link("pages/3_Deteksi_Aritmia.py", label="Buka Deteksi Aritmia", icon=":material/ecg_heart:")
pc[1].page_link("pages/5_Tentang.py", label="Tentang data dan rujukan", icon=":material/info:")

# ---------------------------------------------------------------- dasar EKG
c1, c2 = st.columns([1.1, 1], gap="large")
with c1:
    st.subheader("Rumusan masalah")
    rm = [
        ("Langkah 1–2", "Bagaimana membersihkan sinyal EKG dan menemukan setiap detak dengan algoritma Pan-Tompkins?"),
        ("Langkah 2", "Seberapa akurat Pan-Tompkins buatan sendiri dibanding anotasi ahli jantung?"),
        ("Langkah 3–5", "Dapatkah interval RR dan bentuk QRS dipakai untuk menandai bradikardia, takikardia, detak prematur, "
                        "dan irama tidak teratur?"),
    ]
    for i, (page, q) in enumerate(rm, 1):
        with st.container(border=True):
            st.markdown(f"**RM {i}** · {q}  \n:gray[Lihat Deteksi Aritmia, {page}]")
with c2:
    st.subheader("Satu siklus detak")
    p = make_profile(5, hr=75, pA=0.15, pW=0.025, pr=0.17, qA=-0.1, rA=1.2, rW=0.009, sA=-0.25, tA=0.32, tW=0.05, qt=0.4)
    y = np.zeros(int(1.7 * 360))
    beat_shape(y, 0.42, "N", 0.8, p)
    beat_shape(y, 1.22, "N", 0.8, p)
    fig = ui.ecg_figure(0, 1.7, height=260)
    fig.update_xaxes(dtick=0.2, minor=dict(dtick=0.04, showgrid=True))
    ui.add_trace(fig, y, 360, 0, 1.7, width=2)
    tc = 0.42 + (p["qt"] - 0.11) * np.sqrt(0.8)
    for x, yy, t in [(0.42 - p["pr"] + 0.01, 0.32, "P"), (0.39, -0.28, "Q"), (0.42, 1.35, "R"),
                     (0.452, -0.42, "S"), (tc, 0.5, "T"), (1.22, 1.35, "R")]:
        fig.add_annotation(x=x, y=yy, text=f"<b>{t}</b>", showarrow=False, font=dict(color=ui.ACCENT if t == "R" else ui.INK, size=14))
    fig.add_annotation(x=0.82, y=1.62, text="RR = 0,80 s → HR 75 bpm", showarrow=False, font=dict(color=ui.INK2))
    fig.update_yaxes(range=[-0.8, 1.8])
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    jelaskan(lambda: (st.markdown("""- **Gelombang P:** atrium (serambi) teraktivasi.
- **Kompleks QRS:** ventrikel (bilik) teraktivasi; puncak tertingginya = **puncak R**.
- **Gelombang T:** ventrikel memulihkan muatan.
- **Interval RR:** jarak antardua puncak R."""),
        st.latex(r"HR=\dfrac{60}{RR}=\dfrac{60}{0{,}80}=75\text{ bpm}"),
        st.markdown("**Aritmia** = irama terlalu lambat (< 60 bpm), terlalu cepat (> 100 bpm), ada detak yang datang lebih awal "
                    "(prematur), atau jarak antardetak acak.")), "Penjelasan gambar")

st.subheader("Cara memakai")
st.markdown(
    "1. Pilih sumber rekaman di panel kiri: **MIT-BIH**, **contoh sintetis**, atau **unggah berkas** EKG Anda sendiri.\n"
    "2. Buka **Deteksi Aritmia**. Kesimpulan (ada tanda aritmia atau tidak) ada di bagian atas.\n"
    "3. Gulir ke bawah untuk melihat lima langkah: filter → puncak R → RR dan HR → detak prematur → keteraturan.\n"
    "4. Klik tombol **ⓘ** kapan saja untuk membaca penjelasan, rumus, dan hitungannya."
)
st.caption("Untuk pembelajaran, bukan alat diagnosis medis.")
