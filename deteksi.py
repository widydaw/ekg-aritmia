"""Satu-satunya halaman aplikasi: deteksi aritmia dari sinyal EKG."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src import arrhythmia as ar
from src import ui
from src.monitor import ecg_monitor

COL = {"biasa": "#2b7a76", "awal": "#c17a07", "bentuk": "#8d2e86"}
NAME = {"biasa": "detak biasa", "awal": "datang lebih awal", "bentuk": "bentuk QRS berbeda"}

ui.page_setup("Deteksi Aritmia")
st.title("Deteksi Aritmia pada Sinyal EKG")
st.sidebar.header("Unggah data EKG")
rec = ui._upload_section(st.sidebar)
if rec is None:
    st.info("**Unggah rekaman EKG di panel kiri untuk mulai.** Untuk data MIT-BIH, pilih tiga berkas dengan nomor yang sama "
            "sekaligus, misalnya 100.hea, 100.dat, dan 100.atr.")
    st.stop()
st.sidebar.caption(rec.description)
t0, t1 = ui.window_controls(rec)

det = ui.cached_detection(rec.uid, rec)
peaks, clean = det["peaks"], det["clean"]
if len(peaks) < 3:
    st.warning("Terlalu sedikit detak terdeteksi untuk dianalisis.")
    st.stop()
d = ar.detect(clean, peaks, rec.fs)

# ---------- 1. hasil ----------
if d["signs"]:
    st.warning("**Ada tanda aritmia:** " + ", ".join(d["signs"]) + ".")
else:
    st.success("**Tidak ditemukan tanda aritmia** menurut aturan aplikasi ini. Jenis aritmia lain tidak diperiksa.")
c = st.columns(4)
rate = "bradikardia" if d["hr"] < ar.BRADY else "takikardia" if d["hr"] > ar.TACHY else "normal"
c[0].metric("Detak terdeteksi", f"{d['n']:,}".replace(",", "."))
c[1].metric("HR rata-rata", f"{d['hr']:.0f} bpm", rate, delta_color="off", delta_arrow="off")
c[2].metric("Dugaan detak prematur", f"{int(d['premature'].sum()):,}".replace(",", "."),
            f"{d['premature_pct']:.1f}% detak".replace(".", ","), delta_color="off", delta_arrow="off",
            help=f"{d['n_early']} datang lebih awal, {d['n_shape']} berbentuk QRS berbeda")
n_bad = sum(w["irregular"] for w in d["windows"])
c[3].metric("Potongan tidak teratur", "–" if not d["windows"] else f"{n_bad} dari {len(d['windows'])}",
            "tidak bisa dinilai" if not d["windows"] else f"{d['n_windows'] - len(d['windows'])} potongan tidak dinilai",
            delta_color="off", delta_arrow="off",
            help="Satu potongan = 30 interval RR. Potongan yang penuh detak berbentuk lain tidak dinilai.")

# ---------- 2. sinyal ----------
st.subheader("Sinyal dan detak yang ditandai")
if st.toggle("Tampilkan sinyal asli (sebelum filter)"):
    st.plotly_chart(ui.add_trace(ui.ecg_figure(t0, t1, 220), rec.signal, rec.fs, t0, t1, color=ui.RAW, width=1.1), width="stretch")
fig = ui.add_trace(ui.ecg_figure(t0, t1, 320), clean, rec.fs, t0, t1, name="sinyal bersih")
vis = (peaks >= t0 * rec.fs) & (peaks <= t1 * rec.fs)
for k in COL:
    s = peaks[vis & (d["kind"] == k)]
    if len(s):
        fig.add_trace(go.Scatter(x=s / rec.fs, y=clean[s], mode="markers", name=NAME[k], marker=dict(color=COL[k], size=9),
                                 hovertemplate=NAME[k] + " %{x:.2f} s<extra></extra>"))
fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.12))
st.plotly_chart(fig, width="stretch")

# ---------- 3. interval RR ----------
st.subheader("Interval RR sepanjang rekaman")
t = peaks / rec.fs
fig = go.Figure(go.Scatter(x=t[1:], y=d["rr"] * 1000, mode="lines", line=dict(color=ui.RAW, width=1), name="RR",
                           hovertemplate="%{x:.1f} s · RR %{y:.0f} ms<extra></extra>"))
for k in ("awal", "bentuk"):
    m = d["kind"][1:] == k
    if m.any():
        fig.add_trace(go.Scatter(x=t[1:][m], y=d["rr"][m] * 1000, mode="markers", name=NAME[k], marker=dict(color=COL[k], size=5)))
for w in d["windows"]:
    if w["irregular"]:
        fig.add_vrect(x0=w["t0"], x1=w["t1"], fillcolor=ui.ACCENT, opacity=0.10, line_width=0)
fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor=ui.PAPER, paper_bgcolor="rgba(0,0,0,0)",
                  showlegend=True, legend=dict(orientation="h", y=1.14), xaxis=dict(ticksuffix=" s", gridcolor="#ecdfe1"),
                  yaxis=dict(title="RR (ms)", gridcolor="#ecdfe1"))
st.plotly_chart(fig, width="stretch")
st.caption("Garis rata = teratur. Titik berwarna = dugaan detak prematur. Daerah merah muda = potongan tidak teratur.")

# ---------- 4. monitor dan keterangan ----------
if st.toggle("Tampilkan monitor berjalan"):
    ecg_monitor(clean, rec.fs, peaks, None, start=t0, duration=120, title=rec.name)
with st.expander("Aturan dan keterbatasan"):
    st.markdown(
        f"- **Alur:** filter band-pass 0,5–40 Hz → puncak R dengan Pan-Tompkins → interval RR dan bentuk QRS → aturan.\n"
        f"- **Kecepatan:** HR = 60 / rata-rata RR (detik); < {ar.BRADY} bpm bradikardia, > {ar.TACHY} bpm takikardia.\n"
        f"- **Datang lebih awal:** RR < {ar.EARLY:.0%} RR lokal, lalu RR berikutnya > {str(ar.POST_MIN).replace('.', ',')}× RR itu.\n"
        f"- **Bentuk QRS berbeda:** korelasi dengan detak khas < {str(ar.CORR_MIN).replace('.', ',')}. Gangguan gerak juga bisa tertandai.\n"
        f"- **Dugaan detak prematur** menjadi tanda aritmia bila ≥ {ar.PREMATURE_PCT:g}% detak.\n"
        f"- **Keteraturan:** per {ar.WINDOW} RR; tidak teratur bila median selisih RR > {ar.IRREG_THR:.0%} median RR. "
        f"≥ {ar.AF_FRAC:.0%} potongan yang dinilai → curiga fibrilasi atrium; {ar.PERIOD_FRAC:.0%}–{ar.AF_FRAC:.0%} → ada periode tidak teratur.\n"
        "- **Keterbatasan:** hanya tanda di atas yang diperiksa. Blok jantung, flutter yang teratur, dan detak prematur yang "
        "muncul terus-menerus bisa terlewat. Data: MIT-BIH Arrhythmia Database (PhysioNet).")
st.caption("Untuk pembelajaran, bukan alat diagnosis medis.")
