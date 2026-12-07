"""Aplikasi pembelajaran satu halaman: Deteksi Aritmia pada Sinyal EKG (Kelompok 6).

Setiap tahap berisi tujuan, teori, rumus, hitungan dengan angka rekaman yang diunggah, grafik, dan hasil.
Perhitungan memakai fungsi yang sama dengan modul di src/, jadi angkanya sama dengan hasil deteksi.
"""
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import arrhythmia as ar
from src import ui
from src.monitor import ecg_monitor
from src.preprocessing import MODES, STANDARD, filter_metrics, spectrum
from src.qrs_detection import match_beats
from src.synthetic import beat_shape, make_profile

# ---------------------------------------------------------------- identitas (ubah di sini saja)
JUDUL = "Deteksi Aritmia pada Sinyal EKG"
SUBJUDUL = "Aplikasi pembelajaran pengolahan sinyal digital"
KELOMPOK = "Kelompok 6"
ANGGOTA = [                      # (NRP, nama), diurutkan menurut NRP
    ("5049251009", "Widy Puspa Ningrum"),
    ("5049251023", "Yeni Septian Ramadani"),
    ("5049251081", "Nabila Rahmadiansyah"),
    ("5049251089", "Lidwina Nalida Vania Widiadhari"),
    ("5049251097", "Ahmad Axel Danendra"),
    ("5049251107", "Nasywa Cahya Luthfia"),
]
MATA_KULIAH = ""                 # contoh: "Pengolahan Sinyal Digital"

COL = {"biasa": "#2b7a76", "awal": "#c17a07", "bentuk": "#8d2e86"}
NAME = {"biasa": "detak biasa", "awal": "datang lebih awal", "bentuk": "bentuk QRS berbeda"}
GRID = "#ecdfe1"
fmt = lambda v, n=2: f"{v:,.{n}f}".replace(",", "_").replace(".", ",").replace("_", ".")
fint = lambda v: f"{int(v):,}".replace(",", ".")

ui.page_setup(f"{JUDUL} · {KELOMPOK}")
st.markdown("""<style>
.flow{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px 22px;margin:.4rem 0 .2rem}
.flow a{position:relative;display:block;text-decoration:none;color:#1b2130;border:1px solid #dcc9cd;border-radius:10px;padding:8px 10px;background:#fff;min-height:74px}
.flow a:hover{border-color:#b3243f}
.flow a:not(:nth-child(5n))::after{content:"→";position:absolute;right:-17px;top:24px;color:#868c9c}
.flow b{display:block;font-size:.9rem}.flow small{display:block;color:#4b5366;font-size:.78rem;line-height:1.3}
.flow i{font-style:normal;font-size:.68rem;border-radius:6px;padding:1px 6px;margin-top:4px;display:inline-block}
.flow i.b{background:#e6f1fb;color:#0c447c}.flow i.s{background:#f6e6e9;color:#8a1c33}
.tahap{font:600 .78rem ui-monospace,Consolas,monospace;letter-spacing:.1em;color:#b3243f;text-transform:uppercase;margin-bottom:-.6rem}
.hit{background:#fbf3f4;border-left:4px solid #b3243f;padding:.6rem .9rem;border-radius:0;margin:.3rem 0 .6rem}
@media (max-width:760px){.flow{grid-template-columns:repeat(2,minmax(0,1fr))}.flow a::after{display:none}}
</style>""", unsafe_allow_html=True)


def tahap(n, judul, tujuan):
    st.markdown(f'<div class="tahap">Tahap {n}</div>', unsafe_allow_html=True)
    st.header(judul, anchor=f"tahap-{n}")
    st.markdown(f"**Tujuan:** {tujuan}")


def hitung(md):
    st.markdown(f'<div class="hit">{md}</div>', unsafe_allow_html=True)


def plot_layout(fig, h=280, ytitle=None):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor=ui.PAPER, paper_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=1.14), xaxis=dict(gridcolor=GRID), yaxis=dict(gridcolor=GRID, title=ytitle))
    return fig


def butuh_rekaman():
    st.info("Unggah rekaman di panel kiri untuk melihat hitungan tahap ini dengan angka rekaman Anda.")


# ================================================================ KEPALA
st.title(JUDUL)
st.markdown(f"#### {SUBJUDUL} · {KELOMPOK}")
if MATA_KULIAH:
    st.caption(f"Mata kuliah: {MATA_KULIAH}")
with st.container(border=True):
    st.markdown(f"**{KELOMPOK}**")
    st.markdown("\n".join(f"{k}. {nama} — {nrp}" for k, (nrp, nama) in enumerate(sorted(ANGGOTA), 1)))
st.write("Aplikasi ini mengajarkan cara sebuah rekaman EKG diolah sampai menjadi kesimpulan **ada tanda aritmia atau tidak**. "
         "Setiap tahap menampilkan tujuan, teori, rumus, hitungan dengan angka rekaman yang Anda unggah, grafik, dan hasilnya. "
         "Ikuti tahap 0 sampai 9 secara berurutan, atau klik peta alur untuk melompat.")
belajar = st.toggle("Mode belajar: buka semua penjelasan", value=True,
                    help="Bila menyala, semua kotak penjelasan, rumus, dan hitungan terbuka. Matikan untuk tampilan ringkas saat demo.")
with st.expander("Tentang aplikasi ini", expanded=False):
    st.markdown(f"""
- **Judul:** {JUDUL}
- **Pembuat:** {KELOMPOK} ({len(ANGGOTA)} anggota)
- **Tujuan:** memahami pengolahan sinyal EKG, dari berkas rekaman sampai deteksi aritmia, lewat hitungan yang bisa dilihat langsung.
- **Data:** MIT-BIH Arrhythmia Database (PhysioNet): 48 rekaman ±30 menit, 360 Hz, beranotasi ahli jantung. Dataset disediakan terpisah dan diunggah saat demo.
- **Metode:** filter band-pass, deteksi puncak R Pan-Tompkins, interval RR, kemiripan bentuk QRS, dan aturan sederhana. Tanpa machine learning.
- **Yang dideteksi:** bradikardia, takikardia, dugaan detak prematur, dan irama sangat tidak teratur (curiga fibrilasi atrium).
- **Batasan:** hanya untuk pembelajaran, bukan alat diagnosis medis.
""")

st.subheader("Peta alur aplikasi")
st.caption("Klik sebuah tahap untuk melompat. Label biru = dijalankan di browser Anda; label merah = dihitung oleh server Python.")
ALUR = [(0, "Pengantar", "EKG, aritmia, kelompok", "b", "Browser"), (1, "Membaca rekaman", ".hea .dat .atr → mV", "s", "Python · wfdb"),
        (2, "Filter", "band-pass, notch", "s", "Python · SciPy"), (3, "Mencari detak", "Pan-Tompkins", "s", "Python · NumPy"),
        (4, "Interval RR dan HR", "HR = 60 ÷ RR", "s", "Python"), (5, "Bentuk QRS", "korelasi r", "s", "Python"),
        (6, "Detak prematur", "0,88 dan 1,2×", "s", "Python"), (7, "Keteraturan irama", "per 30 detak", "s", "Python"),
        (8, "Kesimpulan", "gabungan tanda", "s", "Python"), (9, "Uji pemahaman", "kuis singkat", "b", "Browser")]
st.markdown('<div class="flow">' + "".join(f'<a href="#tahap-{n}"><b>{n} · {j}</b><small>{s}</small><i class="{c}">{w}</i></a>' for n, j, s, c, w in ALUR)
            + "</div>", unsafe_allow_html=True)
with st.expander("Bagaimana aplikasi ini berjalan?", expanded=belajar):
    st.markdown("""
1. **Browser** menampilkan halaman dan mengirim berkas yang Anda unggah ke server.
2. **Server Python (Streamlit)** menjalankan skrip halaman ini dari atas ke bawah: membaca berkas → filter → Pan-Tompkins → aturan.
3. Hasil hitungan **disimpan sementara (cache)** per berkas, sehingga saat Anda menggeser penggeser atau menekan tombol, hanya tampilannya yang diperbarui.
4. Browser menggambar grafik dengan **Plotly** (bisa diperbesar dan diarahkan kursor). Berkas tidak disimpan oleh aplikasi.
""")

# ================================================================ PANEL KIRI
sb = st.sidebar
sb.markdown(f"**{JUDUL}**  \n{KELOMPOK}")
sb.header("Unggah rekaman")
with sb.expander("Penjelasan panel ini", expanded=False):
    st.markdown("""
- **Berkas EKG:** untuk MIT-BIH pilih tiga berkas bernomor sama: `.hea` (keterangan), `.dat` (sinyal), `.atr` (anotasi ahli, opsional).
- **Frekuensi sampling:** hanya dipakai untuk CSV/MAT; WFDB, EDF, dan HL7 membacanya dari berkas.
- **Sadapan:** kanal yang dianalisis. Pilih MLII karena ambang aturan disetel pada sadapan ini.
- **Jendela waktu:** bagian sinyal yang digambar (lebar 5–30 detik, mulai detik ke berapa). Hitungan memakai seluruh rekaman.
""")
rec = ui._upload_section(sb)
if rec is not None:
    sb.caption(rec.description)
    t0, t1 = ui.window_controls(rec)
    det = ui.cached_detection(rec.uid, rec)
    clean, peaks, pt = det["clean"], det["peaks"], det["pt"]
    if len(peaks) < 3:
        st.error("Terlalu sedikit detak terdeteksi untuk dianalisis. Periksa berkas atau sadapannya.")
        rec = None
    else:
        d = ar.detect(clean, peaks, rec.fs)
        rr = d["rr"]
        sbw = sb.container()

# ================================================================ TAHAP 0
st.divider()
tahap(0, "Pengantar: EKG dan aritmia", "mengenal sinyal yang akan diolah dan apa yang dicari.")
c1, c2 = st.columns([1, 1.1], gap="large")
with c1:
    st.markdown("""
**EKG (elektrokardiogram)** merekam aktivitas listrik jantung. Satu detak terdiri dari:
- **Gelombang P:** atrium (serambi) teraktivasi.
- **Kompleks QRS:** ventrikel (bilik) teraktivasi; puncak tertingginya disebut **puncak R**.
- **Gelombang T:** ventrikel memulihkan muatan.

**Aritmia** adalah gangguan irama jantung: terlalu lambat, terlalu cepat, atau tidak teratur. Aplikasi ini mencari empat tanda:
1. **Bradikardia** (HR < 60 bpm) dan **takikardia** (HR > 100 bpm).
2. **Dugaan detak prematur:** detak yang datang lebih awal atau bentuknya berbeda.
3. **Irama sangat tidak teratur:** dicurigai fibrilasi atrium.
""")
with c2:
    p = make_profile(5, hr=75, pA=0.15, pW=0.025, pr=0.17, qA=-0.1, rA=1.2, rW=0.009, sA=-0.25, tA=0.32, tW=0.05, qt=0.4)
    y = np.zeros(int(1.7 * 360)); beat_shape(y, 0.42, "N", 0.8, p); beat_shape(y, 1.22, "N", 0.8, p)
    fig = ui.ecg_figure(0, 1.7, height=260); fig.update_xaxes(dtick=0.2, minor=dict(dtick=0.04, showgrid=True))
    ui.add_trace(fig, y, 360, 0, 1.7, width=2)
    for x, yy, t in [(0.26, 0.32, "P"), (0.42, 1.35, "R"), (0.45, -0.42, "S"), (0.72, 0.5, "T"), (1.22, 1.35, "R")]:
        fig.add_annotation(x=x, y=yy, text=f"<b>{t}</b>", showarrow=False, font=dict(color=ui.ACCENT if t == "R" else ui.INK, size=14))
    fig.add_annotation(x=0.82, y=1.62, text="RR = 0,80 s → HR = 60 ÷ 0,80 = 75 bpm", showarrow=False, font=dict(color=ui.INK2))
    fig.update_yaxes(range=[-0.8, 1.8]); st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.caption("Ilustrasi dua detak. Jarak antardua puncak R disebut interval RR.")
if rec is None:
    st.warning("**Mulai di panel kiri:** klik **Upload**, buka folder satu rekaman di Dataset MIT-BIH (misalnya 100), tekan Ctrl+A, lalu Open. "
               "Tahap 1–8 akan terisi dengan angka rekaman tersebut.")

# ================================================================ TAHAP 1
st.divider()
tahap(1, "Membaca rekaman", "mengubah isi berkas menjadi deretan angka sinyal dalam milivolt (mV).")
with st.expander("Teori: isi berkas MIT-BIH", expanded=belajar):
    st.markdown("""
Satu rekaman MIT-BIH terdiri dari tiga berkas bernomor sama:

| Berkas | Isi |
| --- | --- |
| `.hea` (header) | Teks keterangan: jumlah kanal, frekuensi sampling, penguatan, titik nol, nama sadapan, usia, obat |
| `.dat` (data) | Sinyal mentah dalam satuan ADC, dua kanal bergantian, format 212 (dua angka 12 bit dalam 3 byte) |
| `.atr` (anotasi) | Posisi setiap detak dan jenisnya menurut ahli jantung |

Aplikasi memakai pustaka **wfdb** untuk membaca, memilih sadapan **MLII**, lalu menyamakan frekuensi ke **360 Hz**.
""")
    st.latex(r"\text{mV} = \dfrac{\text{nilai ADC} - \text{titik nol}}{\text{penguatan}}")
if rec is None:
    butuh_rekaman()
else:
    files = st.session_state.get("upload", ())
    hea = next((b for n, b in files if n.lower().endswith(".hea")), None)
    dat = next((b for n, b in files if n.lower().endswith(".dat")), None)
    if hea is not None:
        txt = hea.decode("utf-8", errors="replace")
        st.markdown("**Isi berkas .hea yang Anda unggah:**")
        st.code(txt.strip(), language=None)
        lines = [l for l in txt.splitlines() if l.strip()]
        head = lines[0].split(); sig = [l.split() for l in lines[1:] if not l.startswith("#")]
        try:
            nsig, fs0, nsamp = int(head[1]), float(head[2].split("/")[0]), int(head[3])
            hitung(f"Baris pertama: <b>{head[0]}</b> = nama rekaman, <b>{nsig}</b> kanal, <b>{fmt(fs0, 0)} Hz</b>, "
                   f"<b>{fint(nsamp)}</b> titik per kanal → durasi = {fint(nsamp)} ÷ {fmt(fs0, 0)} = <b>{fmt(nsamp / fs0, 1)} detik</b>.")
            k = [s[-1] for s in sig].index(rec.lead) if rec.lead in [s[-1] for s in sig] else 0
            g = sig[k]; fmt_dat = g[1].split("x")[0].split(":")[0]
            gain = float(re.match(r"[-\d.]+", g[2]).group()); m0 = re.search(r"\(([-\d]+)\)", g[2])
            zero = int(m0.group(1)) if m0 else int(g[4])
            hitung(f"Baris kanal <b>{g[-1]}</b>: format <b>{fmt_dat}</b>, penguatan <b>{fmt(gain, 0)}</b> satuan per mV, titik nol <b>{zero}</b>.")
            if dat is not None and fmt_dat == "212" and len(dat) >= 3 and nsig == 2:
                b0, b1, b2 = dat[0], dat[1], dat[2]; s0 = b0 | ((b1 & 0x0F) << 8); s1 = b2 | ((b1 & 0xF0) << 4)
                v = (s0, s1)[k]
                if v > 2047: v -= 4096
                st.markdown("**Membaca titik pertama dari berkas .dat (format 212):**")
                hitung(f"Tiga byte pertama: <b>{b0:02x} {b1:02x} {b2:02x}</b> (heksadesimal).<br>"
                       f"Kanal 1 = byte1 + (4 bit bawah byte2) × 256 = 0x{b0:02x} + {b1 & 0x0F} × 256 = <b>{s0}</b><br>"
                       f"Kanal 2 = byte3 + (4 bit atas byte2) × 256 = 0x{b2:02x} + {(b1 & 0xF0) >> 4} × 256 = <b>{s1}</b><br>"
                       f"Sadapan {g[-1]}: ({v} − {zero}) ÷ {fmt(gain, 0)} = <b>{fmt((v - zero) / gain, 3)} mV</b>")
        except (ValueError, IndexError, AttributeError):
            st.caption("Sebagian isi .hea tidak dalam bentuk yang umum, jadi uraiannya dilewati.")
    else:
        st.markdown(f"Berkas yang diunggah bukan WFDB. Aplikasi membaca sinyalnya dan mengubahnya ke mV: {rec.description}")
    if rec.r_peaks is not None and len(rec.r_peaks):
        st.markdown("**Anotasi ahli (.atr), lima detak pertama:**")
        st.dataframe(pd.DataFrame({"titik ke-": rec.r_peaks[:5], "detik": np.round(rec.r_peaks[:5] / rec.fs, 3), "kelas": rec.labels[:5]}),
                     hide_index=True, width="content")
    c = st.columns(3)
    c[0].metric("Jumlah titik", fint(len(rec.signal)), help="Banyaknya angka sinyal pada sadapan terpilih.")
    c[1].metric("Frekuensi sampling", f"{fmt(rec.fs, 0)} Hz", help="Titik per detik setelah disamakan ke 360 Hz.")
    c[2].metric("Durasi", f"{fmt(rec.duration / 60, 1)} menit", help="Jumlah titik ÷ frekuensi sampling.")

# ================================================================ TAHAP 2
st.divider()
tahap(2, "Filter: membersihkan sinyal", "membuang derau (garis dasar yang bergeser, gangguan listrik, getaran otot) tanpa merusak bentuk detak.")
with st.expander("Teori: derau dan filter", expanded=belajar):
    st.markdown("""
- **Garis dasar bergeser** (< 0,5 Hz): karena napas atau gerakan. Dibuang oleh batas bawah band-pass.
- **Derau cepat dan otot** (> 40 Hz): dibuang oleh batas atas band-pass.
- **Gangguan listrik** 50 Hz (Indonesia) atau 60 Hz (Amerika, tempat MIT-BIH direkam): dibuang khusus oleh filter **notch**.

Filter **Butterworth** dipilih karena pita lolosnya rata. Filter dijalankan **dua arah** (maju lalu mundur) sehingga posisi gelombang tidak bergeser.
""")
    st.latex(r"|H(f)|^2=\dfrac{1}{1+\left(\dfrac{f}{f_c}\right)^{2n}}\qquad n=\text{orde},\; f_c=\text{frekuensi batas}")
    st.latex(r"H_{\text{notch}}(z)=\dfrac{1-2\cos\omega_0\,z^{-1}+z^{-2}}{1-2r\cos\omega_0\,z^{-1}+r^2z^{-2}},\qquad \omega_0=\dfrac{2\pi f_0}{f_s}")
    st.markdown("Penurunan derau diukur dalam **desibel**: turun 10 dB = dayanya tinggal 1/10; turun 20 dB = tinggal 1/100.")
    st.latex(r"\Delta\text{dB}=10\log_{10}\dfrac{P_{\text{sebelum}}}{P_{\text{sesudah}}}")
if rec is None:
    butuh_rekaman()
else:
    st.markdown("**Coba sendiri:** pilih pengaturan, baca penjelasannya, lalu tekan **Terapkan filter**. Deteksi di tahap berikutnya tetap memakai filter standar (band-pass 0,5–40 Hz), supaya hasilnya konsisten.")
    cc = st.columns([1.6, 1, 1, 1, 1])
    mode = cc[0].radio("Jenis filter", list(MODES), format_func=MODES.get, key="f_mode",
                       help="Band-pass: meloloskan 0,5–40 Hz. Band-pass + notch: ditambah pembuang satu frekuensi listrik. Median: garis dasar diperkirakan dengan filter median lalu dikurangkan.")
    low = cc[1].number_input("Batas bawah (Hz)", 0.05, 5.0, 0.5, 0.05, key="f_low", disabled=mode == "median",
                             help="Frekuensi di bawah ini dibuang. Naikkan untuk membuang garis dasar lebih kuat; terlalu tinggi bisa merusak gelombang T.")
    high = cc[2].number_input("Batas atas (Hz)", 10.0, 150.0, 40.0, 1.0, key="f_high",
                              help="Frekuensi di atas ini dibuang. Terlalu rendah (misalnya 25 Hz) membuat QRS tumpul.")
    order = cc[3].selectbox("Orde", [2, 4, 6], index=1, key="f_order", help="Ketajaman filter. Orde lebih tinggi = potongan lebih tajam.")
    notch = cc[4].selectbox("Notch (Hz)", [50, 60], index=1, key="f_notch", disabled=mode != "bandpass_notch",
                            help="50 Hz untuk rekaman di Indonesia, 60 Hz untuk MIT-BIH (Amerika).")
    with st.container(border=True):
        st.markdown("**Penjelasan pengaturan yang dipilih (dibaca sebelum diterapkan):**")
        if mode == "bandpass":
            st.markdown(f"Band-pass Butterworth orde {order}, {fmt(low, 2)}–{fmt(high, 0)} Hz, dua arah. Komponen di bawah {fmt(low, 2)} Hz "
                        f"(garis dasar) dan di atas {fmt(high, 0)} Hz (derau cepat) diredam; gelombang P, QRS, dan T dipertahankan.")
        elif mode == "bandpass_notch":
            st.markdown(f"Band-pass {fmt(low, 2)}–{fmt(high, 0)} Hz, lalu **notch {notch} Hz** (Q = 30) yang membuang satu frekuensi sempit di sekitar {notch} Hz. "
                        f"Pada rekaman ini, band-pass {fmt(high, 0)} Hz biasanya sudah menekan {notch} Hz, jadi perubahannya kecil.")
        else:
            st.markdown(f"Garis dasar diperkirakan dengan **filter median** 200 ms lalu 600 ms, dikurangkan dari sinyal, lalu **low-pass {fmt(high, 0)} Hz**. "
                        "Cocok untuk garis dasar yang bergeser tidak teratur.")
        if st.button("Terapkan filter", type="primary", help="Menjalankan filter yang dipilih dan memperbarui grafik serta angka di bawah."):
            st.session_state["f_applied"] = (mode, float(low), float(high), int(order), float(notch) if mode == "bandpass_notch" else None)
    fa = st.session_state.get("f_applied", ("bandpass", 0.5, 40.0, 4, None))
    st.caption(f"Ditampilkan: {MODES[fa[0]]}" + (f", {fmt(fa[1], 2)}–{fmt(fa[2], 0)} Hz" if fa[0] != "median" else f", low-pass {fmt(fa[2], 0)} Hz")
               + f", orde {fa[3]}" + (f", notch {fa[4]:g} Hz" if fa[4] else ""))
    yf = ui.cached_preprocess(rec.uid, rec, *fa)
    fig = ui.add_trace(ui.ecg_figure(t0, t1, 220), rec.signal, rec.fs, t0, t1, color=ui.RAW, width=1.1, name="sebelum")
    st.markdown("**Sebelum filter**"); st.plotly_chart(fig, width="stretch")
    st.markdown("**Sesudah filter**"); st.plotly_chart(ui.add_trace(ui.ecg_figure(t0, t1, 220), yf, rec.fs, t0, t1, name="sesudah"), width="stretch")
    f, Pr = spectrum(rec.signal, rec.fs); _, Pc = spectrum(yf, rec.fs); sel = (f > 0) & (f <= min(100, rec.fs / 2))
    fig = go.Figure(); fig.add_vrect(x0=0 if fa[0] == "median" else fa[1], x1=fa[2], fillcolor=ui.ACCENT, opacity=.07, line_width=0)
    fig.add_trace(go.Scatter(x=f[sel], y=10 * np.log10(Pr[sel] + 1e-14), name="sebelum", line=dict(color=ui.RAW)))
    fig.add_trace(go.Scatter(x=f[sel], y=10 * np.log10(Pc[sel] + 1e-14), name="sesudah", line=dict(color=ui.ACCENT)))
    st.markdown("**Spektrum daya (metode Welch)**: daerah merah muda = pita yang diloloskan.")
    st.plotly_chart(plot_layout(fig, 260, "dB").update_xaxes(title="Frekuensi (Hz)"), width="stretch")
    m = filter_metrics(rec.signal, yf, rec.fs)
    c = st.columns(3)
    c[0].metric("Garis dasar < 0,5 Hz", f"turun {fmt(m['baseline_db'], 1)} dB", help="Penurunan daya di bawah 0,5 Hz, sebelum dibanding sesudah.")
    c[1].metric("Jala-jala 50/60 Hz", f"turun {fmt(m['mains_db'], 1)} dB", help="Penurunan daya di sekitar 50 dan 60 Hz.")
    c[2].metric("Derau > 40 Hz", f"turun {fmt(m['hf_db'], 1)} dB", help="Penurunan daya di atas 40 Hz.")
    hitung(f"Contoh: daya di bawah 0,5 Hz turun {fmt(m['baseline_db'], 1)} dB, artinya tinggal 10<sup>−{fmt(m['baseline_db'] / 10, 2)}</sup> ≈ "
           f"<b>1/{fint(round(10 ** (m['baseline_db'] / 10)))}</b> dari semula.")

# ================================================================ TAHAP 3
st.divider()
tahap(3, "Mencari detak: algoritma Pan-Tompkins", "menemukan posisi setiap puncak R pada sinyal bersih.")
with st.expander("Teori dan rumus Pan-Tompkins", expanded=belajar):
    st.markdown("Pan dan Tompkins (1985) menonjolkan QRS lewat lima langkah:")
    st.latex(r"\text{(a) band-pass 5–15 Hz}\qquad\text{(b) } y[n]=\tfrac{f_s}{8}\big(2x[n{+}1]+x[n{+}2]-x[n{-}2]-2x[n{-}1]\big)")
    st.latex(r"\text{(c) } z[n]=y[n]^2\qquad\text{(d) } m[n]=\tfrac{1}{W}\sum_{k}z[n-k],\; W=150\text{ ms}=54\text{ titik}")
    st.latex(r"\text{(e) } \text{THR}=\text{NPKI}+0{,}25\,(\text{SPKI}-\text{NPKI})")
    st.latex(r"\text{puncak}>\text{THR}:\;\text{SPKI}\leftarrow0{,}125\,\text{puncak}+0{,}875\,\text{SPKI}\qquad\text{lainnya: NPKI}\leftarrow0{,}125\,\text{puncak}+0{,}875\,\text{NPKI}")
    st.markdown("- **SPKI** = perkiraan tinggi puncak detak; **NPKI** = perkiraan tinggi puncak derau. Karena terus diperbarui, ambangnya menyesuaikan diri.\n"
                "- **Refrakter 200 ms:** dua detak tidak boleh lebih dekat dari 200 ms.\n"
                "- **Cek gelombang T:** puncak < 360 ms setelah detak dengan kemiringan < 50% QRS sebelumnya dianggap gelombang T.\n"
                "- **Pencarian mundur:** bila tidak ada detak selama > 166% rata-rata 8 RR terakhir, dicari lagi dengan ambang setengahnya.")
if rec is None:
    butuh_rekaman()
else:
    STG = {"a · Band-pass 5–15 Hz": ("bandpassed", "Menonjolkan frekuensi QRS dan menekan P, T, serta garis dasar."),
           "b · Turunan": ("derivative", "Menonjolkan bagian yang naik-turunnya curam, seperti QRS."),
           "c · Kuadrat": ("squared", "Membuat semua nilai positif dan memperbesar bagian yang curam."),
           "d–e · Integrasi + ambang": ("integrated", "Merata-rata 150 ms sehingga tiap QRS menjadi satu gundukan; garis putus-putus adalah ambang adaptif.")}
    stage = st.radio("Pilih langkah untuk dilihat", list(STG), index=3, horizontal=True, key="pt_stage",
                     help="Setiap pilihan menampilkan sinyal pada langkah itu, sebelum puncak dipilih.")
    st.info(f"**{stage}:** {STG[stage][1]}")
    yv = getattr(pt, STG[stage][0]); tt, yy = ui.window_slice(yv, rec.fs, t0, t1)
    fig = go.Figure(go.Scatter(x=tt, y=yy, mode="lines", line=dict(color=ui.ACCENT if stage.startswith("d") else ui.INK, width=1.3), name=stage))
    if stage.startswith("d"):
        ti, tv = pt.threshold_idx / rec.fs, pt.threshold_val; mm = (ti >= t0 - 2) & (ti <= t1)
        fig.add_trace(go.Scatter(x=ti[mm], y=tv[mm], mode="lines", line=dict(color=ui.INK2, dash="dash", shape="hv"), name="ambang adaptif"))
    for q in peaks[(peaks >= t0 * rec.fs) & (peaks <= t1 * rec.fs)]:
        fig.add_vline(x=q / rec.fs, line=dict(color=ui.ACCENT, width=1), opacity=.25)
    st.plotly_chart(plot_layout(fig, 260).update_xaxes(range=[t0, t1], ticksuffix=" s"), width="stretch")
    mwi = pt.integrated; lw = min(len(mwi), int(2 * rec.fs)); spki0, npki0 = mwi[:lw].max() / 3, mwi[:lw].mean() / 2
    hitung(f"Ambang awal dari 2 detik pertama: SPKI = maksimum ÷ 3 = {fmt(spki0, 1)}; NPKI = rata-rata ÷ 2 = {fmt(npki0, 1)}<br>"
           f"THR = {fmt(npki0, 1)} + 0,25 × ({fmt(spki0, 1)} − {fmt(npki0, 1)}) = <b>{fmt(npki0 + .25 * (spki0 - npki0), 1)}</b> (satuan sinyal integrasi).")
    c = st.columns(3)
    c[0].metric("Puncak R ditemukan", fint(len(peaks)))
    if det["match"] is not None:
        _, tp, fp, fn = det["match"]
        c[1].metric("Sensitivitas", f"{fmt(100 * tp / (tp + fn), 2)}%", help=f"TP ÷ (TP + FN) = {tp} ÷ ({tp} + {fn}). Toleransi 150 ms dari anotasi.")
        c[2].metric("Presisi", f"{fmt(100 * tp / (tp + fp), 2)}%", help=f"TP ÷ (TP + FP) = {tp} ÷ ({tp} + {fp}).")
        hitung(f"Dibandingkan dengan anotasi ahli: <b>{tp}</b> cocok (TP), <b>{fp}</b> deteksi palsu (FP), <b>{fn}</b> terlewat (FN).")
    fig = ui.add_trace(ui.ecg_figure(t0, t1, 260), clean, rec.fs, t0, t1, name="sinyal bersih")
    w = peaks[(peaks >= t0 * rec.fs) & (peaks <= t1 * rec.fs)]
    fig.add_trace(go.Scatter(x=w / rec.fs, y=clean[w], mode="markers", marker=dict(color=ui.ACCENT, size=8), name="puncak R"))
    st.markdown("**Hasil:** puncak R pada sinyal bersih"); st.plotly_chart(fig, width="stretch")

# ================================================================ TAHAP 4
st.divider()
tahap(4, "Interval RR dan detak jantung (HR)", "mengukur jarak antardetak dan kecepatan jantung.")
with st.expander("Teori dan rumus", expanded=belajar):
    st.latex(r"RR_i=\dfrac{R_i-R_{i-1}}{f_s}\;\text{(detik)}\qquad HR=\dfrac{60}{\overline{RR}}\;\text{(bpm)}")
    st.latex(r"\text{SDNN}=\sqrt{\tfrac{1}{N-1}\textstyle\sum(RR_i-\overline{RR})^2}\qquad \text{RMSSD}=\sqrt{\tfrac{1}{N-1}\textstyle\sum(RR_{i+1}-RR_i)^2}")
    st.markdown("| HR rata-rata | Hasil |\n| --- | --- |\n| < 60 bpm | Bradikardia |\n| 60–100 bpm | Normal |\n| > 100 bpm | Takikardia |")
if rec is None:
    butuh_rekaman()
else:
    k = min(6, len(peaks))
    tab = pd.DataFrame({"detak": np.arange(1, k + 1), "posisi R (titik)": peaks[:k], "detik": np.round(peaks[:k] / rec.fs, 3),
                        "RR (s)": ["–"] + [fmt(v, 3) for v in rr[:k - 1]], "HR sesaat (bpm)": ["–"] + [fmt(60 / v, 1) for v in rr[:k - 1]]})
    st.markdown("**Hitungan lima interval pertama:**"); st.dataframe(tab, hide_index=True, width="content")
    hitung(f"RR detak 2 = ({fint(peaks[1])} − {fint(peaks[0])}) ÷ {fmt(rec.fs, 0)} = <b>{fmt(rr[0], 3)} s</b><br>"
           f"Rata-rata semua {fint(len(rr))} RR = <b>{fmt(rr.mean(), 4)} s</b> → HR = 60 ÷ {fmt(rr.mean(), 4)} = <b>{fmt(d['hr'], 1)} bpm</b>")
    hr = det["hr"]; rate = "bradikardia" if d["hr"] < ar.BRADY else "takikardia" if d["hr"] > ar.TACHY else "normal"
    c = st.columns(3)
    c[0].metric("HR rata-rata", f"{d['hr']:.0f} bpm", rate, delta_color="off", delta_arrow="off")
    c[1].metric("SDNN", f"{fmt(hr['sdnn'], 0)} ms", help="Simpangan baku semua RR: ukuran variasi keseluruhan.")
    c[2].metric("RMSSD", f"{fmt(hr['rmssd'], 0)} ms", help="Variasi antar-RR berurutan; naik bila banyak detak prematur.")
    tt = peaks[1:] / rec.fs
    fig = go.Figure(go.Scatter(x=tt, y=rr * 1000, mode="lines", line=dict(color=ui.ACCENT, width=1.1), name="RR"))
    fig.add_vrect(x0=t0, x1=t1, fillcolor=ui.ACCENT, opacity=.08, line_width=0)
    st.markdown("**Interval RR sepanjang rekaman** (daerah merah muda = jendela waktu yang dipilih):")
    st.plotly_chart(plot_layout(fig, 240, "RR (ms)").update_xaxes(ticksuffix=" s"), width="stretch")

# ================================================================ TAHAP 5
st.divider()
tahap(5, "Bentuk QRS", "menemukan detak yang bentuknya berbeda dari detak khas pasien (biasanya detak dari ventrikel).")
with st.expander("Teori dan rumus", expanded=belajar):
    st.markdown("Setiap detak dipotong dari −200 sampai +400 ms di sekitar puncak R. **Detak khas** = median semua potongan (mewakili detak normal pasien). "
                "Daerah QRS (−50 sampai +100 ms) setiap detak dibandingkan dengan detak khas memakai **korelasi Pearson**:")
    st.latex(r"r=\dfrac{\sum(a_k-\bar a)(b_k-\bar b)}{\sqrt{\sum(a_k-\bar a)^2\,\sum(b_k-\bar b)^2}}\qquad r<0{,}90\Rightarrow\text{bentuk QRS berbeda}")
    st.markdown("r = 1 berarti bentuknya sama persis; r = 0 tidak mirip; r negatif berarti berlawanan arah.")
if rec is None:
    butuh_rekaman()
else:
    corr = ar.qrs_similarity(clean, peaks, rec.fs)
    B, A = int(round(.2 * rec.fs)), int(round(.4 * rec.fs))
    idx = np.clip(peaks[:, None] + np.arange(-B, A)[None, :], 0, len(clean) - 1); seg = clean[idx]
    tmpl = np.median(seg - np.median(seg, axis=1, keepdims=True), axis=0)
    flagged = np.flatnonzero(d["kind"] == "bentuk")
    default = int(flagged[0]) + 1 if len(flagged) else 1
    j = st.number_input("Pilih nomor detak untuk dibandingkan", 1, len(peaks), default, key="qrs_j",
                        help=f"Rekaman ini punya {len(flagged)} detak berbentuk berbeda" + (f"; yang pertama detak ke-{default}." if len(flagged) else ".")) - 1
    q = slice(B - int(round(.05 * rec.fs)), B + int(round(.1 * rec.fs)))
    a = seg[j, q] - seg[j, q].mean(); bb = tmpl[q] - tmpl[q].mean()
    num, da, db_ = float((a * bb).sum()), float((a ** 2).sum()), float((bb ** 2).sum())
    hitung(f"Detak ke-{j + 1} (detik {fmt(peaks[j] / rec.fs, 2)}): Σ(a−ā)(b−b̄) = {fmt(num, 3)}; Σ(a−ā)² = {fmt(da, 3)}; Σ(b−b̄)² = {fmt(db_, 3)}<br>"
           f"r = {fmt(num, 3)} ÷ √({fmt(da, 3)} × {fmt(db_, 3)}) = <b>{fmt(corr[j], 3)}</b> → "
           + ("<b>bentuk QRS berbeda</b> (r &lt; 0,90)" if corr[j] < ar.CORR_MIN else "<b>bentuk normal</b> (r ≥ 0,90)"))
    ms = (np.arange(-B, A)) / rec.fs * 1000
    fig = go.Figure()
    fig.add_vrect(x0=-50, x1=100, fillcolor=ui.ACCENT, opacity=.07, line_width=0)
    fig.add_trace(go.Scatter(x=ms, y=tmpl, name="detak khas (median)", line=dict(color=ui.INK, width=3)))
    fig.add_trace(go.Scatter(x=ms, y=seg[j] - np.median(seg[j]), name=f"detak ke-{j + 1}", line=dict(color=COL["bentuk"] if corr[j] < ar.CORR_MIN else COL["biasa"], width=2)))
    st.plotly_chart(plot_layout(fig, 280, "mV").update_xaxes(title="ms dari puncak R"), width="stretch")
    c = st.columns(2)
    c[0].metric("Median r semua detak", fmt(float(np.median(corr)), 3))
    c[1].metric("Detak berbentuk berbeda", fint(d["n_shape"]), help="Jumlah detak dengan r < 0,90.")

# ================================================================ TAHAP 6
st.divider()
tahap(6, "Detak prematur", "menemukan detak yang datang lebih awal dari jadwalnya, lalu diikuti jeda.")
with st.expander("Teori dan rumus", expanded=belajar):
    st.latex(r"RR_{\text{lokal}}=\operatorname{median}(RR_{i-8},\dots,RR_{i+8})")
    st.latex(r"\text{syarat 1: } RR_{\text{sebelum}}<0{,}88\times RR_{\text{lokal}}\qquad \text{syarat 2: } RR_{\text{sesudah}}>1{,}2\times RR_{\text{sebelum}}")
    st.latex(r"\text{dugaan detak prematur}=(\text{syarat 1 dan 2})\;\textbf{atau}\;(r<0{,}90)")
    st.markdown("Bila jumlahnya **≥ 1%** dari semua detak, aplikasi menganggapnya tanda aritmia. Di potongan yang sangat tidak teratur (Tahap 7), "
                "syarat \"datang lebih awal\" tidak dipakai, karena semua jarak memang acak.")
if rec is None:
    butuh_rekaman()
else:
    early_idx = [i for i in range(1, len(peaks) - 1) if d["kind"][i] != "biasa"]
    opts = ["(pilih nomor sendiri)"] + [f"detak ke-{i + 1} · detik {fmt(peaks[i] / rec.fs, 2)} · {NAME[d['kind'][i]]}" for i in early_idx[:300]]
    pick = st.selectbox("Pilih detak yang ditandai aplikasi", opts, index=1 if len(opts) > 1 else 0, key="pre_pick",
                        help="Daftar detak yang ditandai (maksimal 300 pertama). Pilih salah satu untuk melihat hitungannya.")
    i = early_idx[opts.index(pick) - 1] if pick != opts[0] else st.number_input("Nomor detak", 2, len(peaks) - 1, 2, key="pre_i") - 1
    lo = max(0, (i - 1) - ar.HALF); loc = float(np.median(rr[lo:(i - 1) + ar.HALF + 1]))
    pre, post = rr[i - 1], rr[i]; s1, s2 = pre < ar.EARLY * loc, post > ar.POST_MIN * pre
    ok = lambda b: "✔ terpenuhi" if b else "✘ tidak"
    hitung(f"Detak ke-{i + 1} (detik {fmt(peaks[i] / rec.fs, 2)})<br>"
           f"RR sebelum = <b>{fmt(pre, 3)} s</b>; RR lokal = median 17 RR = <b>{fmt(loc, 3)} s</b><br>"
           f"Syarat 1: {fmt(pre, 3)} &lt; 0,88 × {fmt(loc, 3)} = {fmt(ar.EARLY * loc, 3)} → {ok(s1)} (rasio {fmt(pre / loc, 3)})<br>"
           f"Syarat 2: RR sesudah {fmt(post, 3)} &gt; 1,2 × {fmt(pre, 3)} = {fmt(ar.POST_MIN * pre, 3)} → {ok(s2)}<br>"
           f"Bentuk: r = {fmt(corr[i], 3)} → {'berbeda' if corr[i] < ar.CORR_MIN else 'normal'}<br>"
           f"<b>Hasil aplikasi: {NAME[d['kind'][i]]}</b>")
    if rec.r_peaks is not None and det["match"] is not None:
        mp = dict(det["match"][0])
        if i in mp:
            st.caption(f"Anotasi ahli untuk detak ini: kelas **{rec.labels[mp[i]]}** (N = normal, S = prematur atas ventrikel, V = prematur ventrikel).")
    w0 = max(0, peaks[i] / rec.fs - 4)
    fig = ui.add_trace(ui.ecg_figure(w0, w0 + 8, 260), clean, rec.fs, w0, w0 + 8, name="sinyal bersih")
    vis = (peaks >= w0 * rec.fs) & (peaks <= (w0 + 8) * rec.fs)
    for kk in COL:
        s_ = peaks[vis & (d["kind"] == kk)]
        if len(s_): fig.add_trace(go.Scatter(x=s_ / rec.fs, y=clean[s_], mode="markers", name=NAME[kk], marker=dict(color=COL[kk], size=9)))
    fig.add_vline(x=peaks[i] / rec.fs, line=dict(color=ui.ACCENT, dash="dot")); fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.14))
    st.plotly_chart(fig, width="stretch")
    c = st.columns(3)
    c[0].metric("Datang lebih awal", fint(d["n_early"])); c[1].metric("Bentuk berbeda", fint(d["n_shape"]))
    c[2].metric("Dugaan detak prematur", fint(d["premature"].sum()), f"{fmt(d['premature_pct'], 2)}% detak", delta_color="off", delta_arrow="off")
    hitung(f"{fint(d['n_early'])} + {fint(d['n_shape'])} = {fint(d['premature'].sum())} detak; {fint(d['premature'].sum())} ÷ {fint(d['n'])} = "
           f"<b>{fmt(d['premature_pct'], 2)}%</b> → " + ("≥ 1%: <b>tanda aritmia</b>" if d["premature_pct"] >= ar.PREMATURE_PCT else "&lt; 1%: belum dianggap tanda aritmia"))

# ================================================================ TAHAP 7
st.divider()
tahap(7, "Keteraturan irama", "menilai apakah jarak antardetak acak, seperti pada fibrilasi atrium.")
with st.expander("Teori dan rumus", expanded=belajar):
    st.markdown("Rekaman dipotong per **30 interval RR**. RR di sekitar detak berbentuk berbeda dibuang, supaya detak ventrikel yang berselang-seling (bigemini) "
                "tidak terbaca acak. Potongan dengan kurang dari 10 selisih yang tersisa tidak dinilai.")
    st.latex(r"\text{nilai}=\dfrac{\operatorname{median}|RR_{i+1}-RR_i|}{\operatorname{median}(RR)}\qquad \text{nilai}>0{,}09\Rightarrow\text{potongan tidak teratur}")
    st.markdown("| Potongan tidak teratur (dari yang dinilai) | Hasil |\n| --- | --- |\n| ≥ 50% | Irama sangat tidak teratur (curiga fibrilasi atrium) |\n| 20% sampai < 50% | Ada periode tidak teratur |\n| < 20% | Teratur |")
if rec is None:
    butuh_rekaman()
elif not d["windows"]:
    st.info("Rekaman terlalu pendek atau terlalu banyak detak berbentuk berbeda, sehingga tidak ada potongan yang bisa dinilai.")
else:
    W = d["windows"]; size = ar.WINDOW if len(rr) >= ar.WINDOW else len(rr)
    labels = [f"potongan {k + 1} · detik {fmt(w['t0'], 0)}–{fmt(w['t1'], 0)} · nilai {fmt(w['value'], 3)}" + (" · tidak teratur" if w["irregular"] else "") for k, w in enumerate(W)]
    first_bad = next((k for k, w in enumerate(W) if w["irregular"]), 0)
    kx = labels.index(st.selectbox("Pilih potongan untuk dihitung", labels, index=first_bad, key="win_pick",
                                   help="Daftar potongan yang bisa dinilai. Potongan pertama yang tidak teratur dipilih otomatis bila ada."))
    wsel = W[kx]; ws = int(np.searchsorted(peaks, wsel["t0"] * rec.fs)); s = rr[ws:ws + size]
    okm = ~(d["kind"][ws:ws + size + 1] == "bentuk"); okr = okm[:-1] & okm[1:]
    dd = np.abs(np.diff(s))[okr[1:] & okr[:-1]]
    hitung(f"Potongan {kx + 1}: {len(s)} RR, {len(dd)} selisih dipakai<br>"
           f"median |ΔRR| = <b>{fmt(np.median(dd), 4)} s</b>; median RR = <b>{fmt(np.median(s[okr]), 4)} s</b><br>"
           f"nilai = {fmt(np.median(dd), 4)} ÷ {fmt(np.median(s[okr]), 4)} = <b>{fmt(wsel['value'], 3)}</b> → "
           + ("&gt; 0,09: <b>tidak teratur</b>" if wsel["irregular"] else "≤ 0,09: <b>teratur</b>"))
    vals = [w["value"] for w in W]
    fig = go.Figure(go.Bar(x=np.arange(1, len(W) + 1), y=vals, marker_color=[ui.ACCENT if w["irregular"] else COL["biasa"] for w in W], name="nilai"))
    fig.add_hline(y=ar.IRREG_THR, line=dict(color=ui.INK, dash="dash"), annotation_text="ambang 0,09")
    st.plotly_chart(plot_layout(fig, 240, "nilai").update_xaxes(title="nomor potongan"), width="stretch")
    nb = sum(w["irregular"] for w in W)
    hitung(f"{nb} dari {len(W)} potongan tidak teratur = <b>{fmt(100 * nb / len(W), 1)}%</b> ({d['n_windows'] - len(W)} potongan tidak dinilai) → "
           + ("<b>curiga fibrilasi atrium</b>" if nb / len(W) >= ar.AF_FRAC else "<b>ada periode tidak teratur</b>" if nb / len(W) >= ar.PERIOD_FRAC else "<b>teratur</b>"))

# ================================================================ TAHAP 8
st.divider()
tahap(8, "Kesimpulan", "menggabungkan semua tanda menjadi satu kesimpulan.")
with st.expander("Cara menggabungkan", expanded=belajar):
    st.markdown("Setiap pemeriksaan menghasilkan satu tanda. Bila ada satu atau lebih tanda, kesimpulannya **\"Ada tanda aritmia\"** beserta daftarnya; "
                "bila tidak ada, **\"Tidak ditemukan tanda aritmia\"** (untuk jenis yang diperiksa saja).")
if rec is None:
    butuh_rekaman()
else:
    frac = d["irregular_frac"]
    rows = [["Kecepatan (Tahap 4)", f"HR {fmt(d['hr'], 1)} bpm", "< 60 atau > 100 bpm", "bradikardia" if d["hr"] < ar.BRADY else "takikardia" if d["hr"] > ar.TACHY else "normal"],
            ["Detak prematur (Tahap 5–6)", f"{fmt(d['premature_pct'], 2)}% detak", "≥ 1%", "tanda" if d["premature_pct"] >= ar.PREMATURE_PCT else "tidak"],
            ["Keteraturan (Tahap 7)", "–" if frac is None else f"{fmt(100 * frac, 1)}% potongan", "≥ 20% / ≥ 50%",
             "tidak dinilai" if frac is None else "curiga fibrilasi atrium" if frac >= ar.AF_FRAC else "periode tidak teratur" if frac >= ar.PERIOD_FRAC else "teratur"]]
    st.dataframe(pd.DataFrame(rows, columns=["Pemeriksaan", "Nilai rekaman ini", "Batas", "Hasil"]), hide_index=True, width="stretch")
    if d["signs"]:
        st.warning("### Ada tanda aritmia\n" + "\n".join(f"- {s}" for s in d["signs"]))
    else:
        st.success("### Tidak ditemukan tanda aritmia\nMenurut aturan aplikasi ini. Jenis aritmia lain tidak diperiksa.")
    with st.expander("Keterbatasan yang perlu diingat", expanded=belajar):
        st.markdown("- Detak prematur yang **beruntun** sering terlewat, karena tidak ada yang tampak lebih awal dari tetangganya.\n"
                    "- Sinyal **berderau** dan bentuk normal yang berganti-ganti bisa menimbulkan tanda palsu.\n"
                    "- \"Curiga fibrilasi atrium\" berarti irama tidak teratur; flutter dan irama nodal juga bisa lolos.\n"
                    "- HR yang dinilai hanya rata-rata; episode singkat tidak dilaporkan.\n"
                    "- Hanya untuk pembelajaran, **bukan alat diagnosis medis**.")
    if st.toggle("Tampilkan monitor berjalan", help="Memutar sinyal seperti monitor rumah sakit (25 mm/detik, 10 mm/mV) mulai dari jendela waktu yang dipilih."):
        ecg_monitor(clean, rec.fs, peaks, None, start=t0, duration=120, title=rec.name)

# ================================================================ TAHAP 9
st.divider()
tahap(9, "Uji pemahaman", "mengecek apakah alurnya sudah dipahami.")
SOAL = [("Berkas mana yang berisi sinyal EKG?", [".dat", ".hea", ".atr"], ".hea berisi keterangan, .atr berisi anotasi ahli."),
        ("Mengapa sinyal disaring band-pass 0,5–40 Hz?", ["Membuang garis dasar dan derau tanpa merusak P, QRS, T", "Membuat sinyal lebih tinggi", "Menghapus detak prematur"], "Batas 0,5 Hz membuang garis dasar, batas 40 Hz membuang derau cepat."),
        ("Apa fungsi ambang adaptif di Pan-Tompkins?", ["Menyesuaikan batas detak dengan tinggi sinyal dan derau", "Menghitung HR", "Menyaring 50 Hz"], "Ambang = NPKI + 0,25 (SPKI − NPKI) dan terus diperbarui."),
        ("Bila rata-rata RR = 1,2 detik, HR-nya...", ["50 bpm, bradikardia", "72 bpm, normal", "120 bpm, takikardia"], "HR = 60 ÷ 1,2 = 50 bpm, di bawah 60."),
        ("Detak dianggap datang lebih awal bila...", ["RR sebelum < 0,88 × RR lokal dan RR sesudah > 1,2 × RR sebelum", "r < 0,90", "HR > 100 bpm"], "Dua syarat itu harus terpenuhi bersamaan."),
        ("Korelasi r = 0,4 antara sebuah detak dan detak khas berarti...", ["Bentuk QRS berbeda", "Bentuk sama persis", "Detak terlewat"], "Batasnya 0,90; r = 1 berarti sama persis."),
        ("Kapan muncul tanda \"curiga fibrilasi atrium\"?", ["≥ 50% potongan tidak teratur", "Ada satu detak prematur", "HR < 60 bpm"], "Potongan tidak teratur bila median |ΔRR| ÷ median RR > 0,09."),
        ("Bolehkah hasil aplikasi dipakai untuk diagnosis?", ["Tidak, hanya untuk pembelajaran", "Boleh bila HR normal", "Boleh bila ada anotasi"], "Aplikasi ini alat belajar.")]
with st.form("kuis"):
    jaw = [st.radio(f"{k + 1}. {q}", o, index=None, key=f"kuis_{k}") for k, (q, o, _) in enumerate(SOAL)]
    kirim = st.form_submit_button("Periksa jawaban")
if kirim:
    if any(j is None for j in jaw):
        st.error("Jawab semua soal dulu.")
    else:
        benar = sum(j == o[0] for j, (_, o, _) in zip(jaw, SOAL))
        st.metric("Nilai", f"{benar} / {len(SOAL)}")
        for k, (j, (q, o, e)) in enumerate(zip(jaw, SOAL)):
            (st.success if j == o[0] else st.error)(f"**{k + 1}.** {'Benar' if j == o[0] else 'Kurang tepat; jawaban: ' + o[0]}. {e}")

st.divider()
st.caption(f"{JUDUL} · {KELOMPOK} · Data: MIT-BIH Arrhythmia Database (PhysioNet) · Untuk pembelajaran, bukan alat diagnosis medis.")
