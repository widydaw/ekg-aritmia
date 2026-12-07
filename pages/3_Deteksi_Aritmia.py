"""Deteksi aritmia berbasis aturan (tanpa machine learning): HR, detak prematur, dan keteraturan irama."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import importlib

import streamlit as st
import streamlit.components.v1 as components

from src import arrhythmia as ar
from src import simulasi
from src import ui

simulasi = importlib.reload(simulasi)   # selalu pakai versi terbaru src/simulasi.py tanpa menjalankan ulang server
from src.monitor import ecg_monitor
from src.ui import fint, fmt, hitung, jelaskan

COL = {"biasa": "#2b7a76", "awal": "#c17a07", "bentuk": "#8d2e86"}
NAME = {"biasa": "detak biasa", "awal": "datang lebih awal", "bentuk": "bentuk QRS berbeda"}
GRID = "#ecdfe1"
PCT = lambda v: f"{v:.0%}"


def layout(fig, h=280, ytitle=None):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor=ui.PAPER, paper_bgcolor="rgba(0,0,0,0)",
                      showlegend=True, legend=dict(orientation="h", y=1.14), xaxis=dict(gridcolor=GRID), yaxis=dict(gridcolor=GRID, title=ytitle))
    return fig


def langkah(n, judul, tujuan):
    st.divider()
    ui.eyebrow(f"Langkah {n} dari 5")
    st.header(judul, anchor=f"langkah-{n}")
    st.markdown(f"**Tujuan:** {tujuan}")


ui.page_setup("Deteksi Aritmia")
rec = ui.sidebar_record()
if rec is None:
    st.stop()
t0, t1 = ui.window_controls(rec)

ui.eyebrow("Deteksi aritmia · tanpa machine learning")
st.title("Deteksi aritmia dari interval RR dan bentuk QRS")
st.write("Hasilnya ada di bagian atas. Di bawahnya, lima langkah menunjukkan bagaimana hasil itu didapat: "
         "[1 Filter](#langkah-1) → [2 Puncak R](#langkah-2) → [3 RR dan HR](#langkah-3) → "
         "[4 Detak prematur](#langkah-4) → [5 Keteraturan](#langkah-5).")
jelaskan(f"""**Aritmia** = gangguan irama jantung. Aplikasi ini memeriksa:

1. **Kecepatan:** HR rata-rata < {ar.BRADY} bpm = bradikardia, > {ar.TACHY} bpm = takikardia.
2. **Dugaan detak prematur:** detak yang **datang lebih awal** lalu diikuti jeda, atau yang **bentuk QRS-nya berbeda**
   dari detak khas pasien. Menjadi tanda aritmia bila ≥ {ar.PREMATURE_PCT:g}% semua detak.
3. **Keteraturan:** rekaman dipotong per {ar.WINDOW} interval RR. Bila jarak antardetak acak di ≥ {PCT(ar.AF_FRAC)} potongan →
   curiga fibrilasi atrium; {PCT(ar.PERIOD_FRAC)}–{PCT(ar.AF_FRAC)} → ada periode tidak teratur.

Ambang aturan disetel pada 22 rekaman DS1 MIT-BIH. Hanya untuk pembelajaran, bukan diagnosis medis.""", "Teori deteksi aritmia")

det = ui.cached_detection(rec.uid, rec)
peaks, clean = det["peaks"], det["clean"]
if len(peaks) < 3:
    st.warning("Terlalu sedikit detak terdeteksi untuk dianalisis.")
    st.stop()
d = ar.detect(clean, peaks, rec.fs)
rr = d["rr"]
corr = ar.qrs_similarity(clean, peaks, rec.fs)
W = d["windows"]
nb = sum(w["irregular"] for w in W)
rate = "bradikardia" if d["hr"] < ar.BRADY else "takikardia" if d["hr"] > ar.TACHY else "normal"

# ---------- 1. kesimpulan ----------
if d["signs"]:
    st.warning("**Ada tanda aritmia:** " + ", ".join(d["signs"]) + ".")
else:
    st.success("**Tidak ditemukan tanda aritmia** menurut aturan aplikasi ini. Jenis aritmia lain tidak diperiksa.")


def b_kesimpulan():
    frac = d["irregular_frac"]
    rows = [["Kecepatan", f"HR {fmt(d['hr'], 1)} bpm", f"< {ar.BRADY} atau > {ar.TACHY} bpm", rate],
            ["Detak prematur", f"{fmt(d['premature_pct'], 2)}% detak", f"≥ {ar.PREMATURE_PCT:g}%",
             "tanda" if d["premature_pct"] >= ar.PREMATURE_PCT else "bukan tanda"],
            ["Keteraturan", "–" if frac is None else f"{fmt(100 * frac, 1)}% potongan", f"≥ {PCT(ar.PERIOD_FRAC)} / ≥ {PCT(ar.AF_FRAC)}",
             "tidak dinilai" if frac is None else "curiga fibrilasi atrium" if frac >= ar.AF_FRAC
             else "periode tidak teratur" if frac >= ar.PERIOD_FRAC else "teratur"]]
    st.markdown("Kesimpulan menggabungkan tiga pemeriksaan. Bila ada satu atau lebih tanda → **Ada tanda aritmia**.")
    st.dataframe(pd.DataFrame(rows, columns=["Pemeriksaan", "Nilai rekaman ini", "Batas", "Hasil"]), hide_index=True)
    st.caption("Keterbatasan: detak prematur yang beruntun bisa terlewat; derau bisa menimbulkan tanda palsu; flutter yang teratur "
               "dan blok jantung tidak diperiksa.")


jelaskan(b_kesimpulan, "Bagaimana kesimpulan ini dihitung?")

c = st.columns(4)
ui.metric(c[0], "Detak terdeteksi", fint(d["n"]),
          f"Jumlah puncak R dari Pan-Tompkins di seluruh rekaman ({fmt(rec.duration / 60, 1)} menit). Lihat **Langkah 2**.")


def b_hr():
    st.latex(r"HR=\dfrac{60}{\overline{RR}}")
    hitung(f"Rata-rata {fint(len(rr))} RR = {fmt(rr.mean(), 4)} s → HR = 60 ÷ {fmt(rr.mean(), 4)} = <b>{fmt(d['hr'], 1)} bpm</b> → <b>{rate}</b>")
    st.markdown(f"| HR | Hasil |\n| --- | --- |\n| < {ar.BRADY} bpm | bradikardia |\n| {ar.BRADY}–{ar.TACHY} bpm | normal |\n| > {ar.TACHY} bpm | takikardia |")


ui.metric(c[1], "HR rata-rata", f"{d['hr']:.0f} bpm", b_hr, rate, delta_color="off", delta_arrow="off")


def b_prem():
    st.latex(r"\text{dugaan prematur}=\text{datang lebih awal}\;\textbf{atau}\;\text{bentuk QRS berbeda}")
    hitung(f"{fint(d['n_early'])} datang lebih awal + {fint(d['n_shape'])} bentuk berbeda = {fint(d['premature'].sum())} detak<br>"
           f"{fint(d['premature'].sum())} ÷ {fint(d['n'])} × 100% = <b>{fmt(d['premature_pct'], 2)}%</b> → "
           + (f"≥ {ar.PREMATURE_PCT:g}%: <b>tanda aritmia</b>" if d["premature_pct"] >= ar.PREMATURE_PCT else f"&lt; {ar.PREMATURE_PCT:g}%: belum dianggap tanda"))
    st.caption("Rincian cara menandai satu detak ada di bagian \"Periksa satu detak\" di bawah.")


ui.metric(c[2], "Dugaan detak prematur", fint(d["premature"].sum()), b_prem,
          f"{fmt(d['premature_pct'], 1)}% detak", delta_color="off", delta_arrow="off")


def b_irr():
    st.markdown(f"Rekaman dipotong per **{ar.WINDOW} interval RR**. RR di sekitar detak berbentuk berbeda dibuang supaya detak ventrikel "
                "yang berselang-seling tidak terbaca acak. Potongan dengan kurang dari 10 selisih tersisa tidak dinilai.")
    st.latex(r"\text{nilai}=\dfrac{\operatorname{median}|RR_{i+1}-RR_i|}{\operatorname{median}(RR)}\quad>"
             + f"{ar.IRREG_THR}".replace(".", "{,}") + r"\Rightarrow\text{tidak teratur}")
    if W:
        hitung(f"{nb} dari {len(W)} potongan tidak teratur = <b>{fmt(100 * nb / len(W), 1)}%</b> "
               f"({d['n_windows'] - len(W)} potongan tidak dinilai)")
    else:
        hitung("Tidak ada potongan yang bisa dinilai (rekaman terlalu pendek atau terlalu banyak detak berbentuk berbeda).")


ui.metric(c[3], "Potongan tidak teratur", "–" if not W else f"{nb} dari {len(W)}", b_irr,
          "tidak bisa dinilai" if not W else f"{d['n_windows'] - len(W)} tidak dinilai", delta_color="off", delta_arrow="off")

ui.judul("Jalur keputusan", f"""Gambar ini menunjukkan **bagaimana aplikasi sampai ke kesimpulan** untuk rekaman yang sedang dibuka.

- Kotak **Rekaman** → tiga **belah ketupat** (pertanyaan) → **Kesimpulan**.
- Di bawah setiap belah ketupat ada jawabannya: **kuning = ya** (menjadi tanda aritmia), **hijau = tidak**.
- Garis putus-putus kuning membawa setiap tanda ke kotak Kesimpulan. Satu tanda saja sudah cukup untuk **Ada tanda aritmia**.
- Klik sebuah kotak untuk melihat rumus dan hitungannya, atau tekan **Putar keputusan** untuk menampilkannya satu per satu.""",
          "Cara membaca")
components.html(simulasi.jalur_keputusan_html(d, rec.duration / 60), height=400)

# ================================================================ LANGKAH 1: FILTER
langkah(1, "Membersihkan sinyal (filter)", "membuang derau tanpa merusak bentuk detak.")
jelaskan(lambda: (
    st.markdown("""Sinyal dari elektroda bercampur derau:

| Derau | Frekuensi | Penyebab |
| --- | --- | --- |
| Garis dasar bergeser | < 0,5 Hz | napas, gerakan badan |
| Jala-jala listrik | 50 Hz (Indonesia) / 60 Hz (AS) | kabel listrik di sekitar alat |
| Getaran otot | > 40 Hz | otot tegang |

Aplikasi memakai **band-pass Butterworth orde 4, 0,5–40 Hz**, disaring dua arah (maju lalu mundur) sehingga gelombang tidak
bergeser waktu. Isi EKG yang penting (P, QRS, T) berada di pita ini."""),
    st.latex(r"|H(f)|^2=\dfrac{1}{1+\left(f/f_c\right)^{2n}}\qquad n=4,\;f_c=0{,}5\text{ dan }40\text{ Hz}")), "Teori filter")
show_raw = st.toggle("Tampilkan sinyal asli (sebelum filter) untuk dibandingkan")
if show_raw:
    st.plotly_chart(ui.add_trace(ui.ecg_figure(t0, t1, 220), rec.signal, rec.fs, t0, t1, color=ui.RAW, width=1.1, name="sebelum"),
                    width="stretch")
    st.caption("Sinyal asli: garis dasar naik-turun dan garis tampak 'berbulu'. Bandingkan dengan sinyal bersih di Langkah 2.")

# ================================================================ LANGKAH 2: PUNCAK R
langkah(2, "Mencari detak: algoritma Pan-Tompkins", "menemukan posisi setiap puncak R (satu puncak R = satu detak).")
jelaskan(lambda: (
    st.markdown("Pan dan Tompkins (1985) menonjolkan QRS lewat lima langkah:"),
    st.latex(r"\text{(a) band-pass 5–15 Hz}\quad\text{(b) } y[n]=\tfrac{f_s}{8}\big(2x[n{+}1]+x[n{+}2]-x[n{-}2]-2x[n{-}1]\big)"),
    st.latex(r"\text{(c) } z[n]=y[n]^2\quad\text{(d) } m[n]=\tfrac{1}{W}\textstyle\sum_{k=0}^{W-1}z[n-k],\;W=150\text{ ms}"),
    st.latex(r"\text{(e) THR}=\text{NPKI}+0{,}25\,(\text{SPKI}-\text{NPKI})"),
    st.markdown("- **SPKI** = perkiraan tinggi puncak detak, **NPKI** = perkiraan tinggi puncak derau; keduanya diperbarui tiap puncak "
                "(0,125 × puncak baru + 0,875 × nilai lama), jadi ambangnya menyesuaikan diri.\n"
                "- **Refrakter 200 ms:** dua detak tidak boleh lebih dekat dari 200 ms.\n"
                "- **Cek gelombang T:** puncak < 360 ms setelah detak dengan kemiringan < 50% dianggap gelombang T.\n"
                "- **Pencarian mundur:** bila tak ada detak > 166% rata-rata RR, dicari lagi dengan ambang setengahnya.")), "Teori Pan-Tompkins")
pt = det["pt"]
stages = {"a · Band-pass 5–15 Hz": pt.bandpassed, "b · Turunan": pt.derivative,
          "c · Kuadrat": pt.squared, "d–e · Integrasi 150 ms + ambang": pt.integrated}
cc = st.columns([5, 1], vertical_alignment="center")
stage = cc[0].radio("Langkah Pan-Tompkins", list(stages), index=3, horizontal=True)
jelaskan({"a": "**Band-pass 5–15 Hz** meloloskan frekuensi tempat energi QRS paling besar, sehingga gelombang P, T, dan garis dasar ditekan.",
          "b": "**Turunan lima titik** mengukur kecuraman. QRS naik-turun sangat curam, jadi nilainya besar; P dan T landai, jadi kecil.",
          "c": "**Kuadrat** $z[n]=y[n]^2$ membuat semua nilai positif dan memperbesar yang besar (2² = 4, tetapi 10² = 100).",
          "d": "**Integrasi jendela bergerak 150 ms** (54 titik pada 360 Hz) membuat satu QRS menjadi satu gundukan. "
               "Garis putus-putus = ambang adaptif; gundukan yang melewatinya dianggap detak."}[stage[0]], "Langkah ini", cc[1])
win = peaks[(peaks >= t0 * rec.fs) & (peaks <= t1 * rec.fs)]
tt, yy = ui.window_slice(stages[stage], rec.fs, t0, t1)
fig = go.Figure(go.Scatter(x=tt, y=yy, mode="lines", line=dict(color=ui.ACCENT if stage.startswith("d") else ui.INK, width=1.3), name=stage))
if stage.startswith("d"):
    ti, tv = pt.threshold_idx / rec.fs, pt.threshold_val
    mm = (ti >= t0 - 2) & (ti <= t1)
    fig.add_trace(go.Scatter(x=ti[mm], y=tv[mm], mode="lines", line=dict(color=ui.INK2, dash="dash", shape="hv"), name="ambang adaptif"))
for p in win:
    fig.add_vline(x=p / rec.fs, line=dict(color=ui.ACCENT, width=1), opacity=0.25)
st.plotly_chart(layout(fig, 240).update_layout(showlegend=False).update_xaxes(range=[t0, t1], ticksuffix=" s"), width="stretch")
if stage.startswith("d"):
    mwi = pt.integrated
    lw = min(len(mwi), int(2 * rec.fs))
    spki0, npki0 = mwi[:lw].max() / 3, mwi[:lw].mean() / 2
    hitung(f"Ambang awal dari 2 detik pertama: SPKI = maksimum ÷ 3 = {fmt(spki0, 1)}; NPKI = rata-rata ÷ 2 = {fmt(npki0, 1)}<br>"
           f"THR = {fmt(npki0, 1)} + 0,25 × ({fmt(spki0, 1)} − {fmt(npki0, 1)}) = <b>{fmt(npki0 + .25 * (spki0 - npki0), 1)}</b>")

ui.judul("Sinyal bersih dan puncak R", """- **Garis hitam** = sinyal setelah filter (Langkah 1).
- **Titik merah** = puncak R yang ditemukan aplikasi.
- **Garis tegak abu-abu di atas** = posisi detak menurut ahli jantung (hanya bila ada berkas .atr).
- **Lingkaran oranye** = detak asli yang terlewat (FN); **silang oranye** = deteksi palsu (FP).""")
fig = ui.add_trace(ui.ecg_figure(t0, t1, 300), clean, rec.fs, t0, t1)
fig.add_trace(go.Scatter(x=win / rec.fs, y=clean[win], mode="markers", name="puncak R", marker=dict(color=ui.ACCENT, size=8),
                         hovertemplate="R %{x:.3f} s<extra></extra>"))
if det["match"] is not None:
    pairs, tp, fp, fn = det["match"]
    md, mr = {a for a, _ in pairs}, {b for _, b in pairs}
    ref = rec.r_peaks
    fn_idx = np.array([r for j, r in enumerate(ref) if j not in mr and t0 * rec.fs <= r <= t1 * rec.fs], int)
    fp_idx = np.array([p for j, p in enumerate(peaks) if j not in md and t0 * rec.fs <= p <= t1 * rec.fs], int)
    if len(fn_idx):
        fig.add_trace(go.Scatter(x=fn_idx / rec.fs, y=clean[fn_idx], mode="markers", name="terlewat (FN)",
                                 marker=dict(symbol="circle-open", color="#a86400", size=16, line=dict(width=2))))
    if len(fp_idx):
        fig.add_trace(go.Scatter(x=fp_idx / rec.fs, y=clean[fp_idx], mode="markers", name="deteksi palsu (FP)",
                                 marker=dict(symbol="x", color="#a86400", size=12)))
    ann = ref[(ref >= t0 * rec.fs) & (ref <= t1 * rec.fs)]
    ytop = clean[int(t0 * rec.fs):int(t1 * rec.fs)].max() * 1.12
    fig.add_trace(go.Scatter(x=ann / rec.fs, y=np.full(len(ann), ytop), mode="markers", name="anotasi ahli",
                             marker=dict(symbol="line-ns-open", color=ui.INK3, size=10, line=dict(width=2))))
fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.12))
st.plotly_chart(fig, width="stretch")
if det["match"] is not None:
    c = st.columns(3)

    def b_se():
        st.markdown("Berapa bagian detak asli (anotasi ahli) yang berhasil ditemukan. Cocok bila berjarak ≤ 150 ms dari anotasi.")
        st.latex(r"Se=\dfrac{TP}{TP+FN}")
        hitung(f"TP (cocok) = {tp}, FN (terlewat) = {fn}<br>Se = {tp} ÷ ({tp} + {fn}) = <b>{fmt(100 * tp / (tp + fn), 2)}%</b>")

    def b_ppv():
        st.markdown("Berapa bagian deteksi yang memang detak sungguhan (bukan derau atau gelombang T).")
        st.latex(r"PPV=\dfrac{TP}{TP+FP}")
        hitung(f"TP = {tp}, FP (deteksi palsu) = {fp}<br>PPV = {tp} ÷ ({tp} + {fp}) = <b>{fmt(100 * tp / (tp + fp), 2)}%</b>")
    ui.metric(c[0], "Sensitivitas", f"{fmt(100 * tp / (tp + fn), 2)}%", b_se)
    ui.metric(c[1], "Presisi (PPV)", f"{fmt(100 * tp / (tp + fp), 2)}%", b_ppv)
    ui.metric(c[2], "Terlewat / palsu", f"{fn} / {fp}",
              f"**{fn}** detak asli tidak ditemukan (FN) dan **{fp}** deteksi bukan detak (FP), dari {fint(len(rec.r_peaks))} detak anotasi.")
else:
    st.caption("Sensitivitas dan presisi hanya bisa dihitung bila rekaman disertai anotasi ahli (berkas .atr).")

# ================================================================ LANGKAH 3: RR DAN HR
langkah(3, "Interval RR dan detak jantung (HR)", "mengukur jarak antardetak dan kecepatan jantung.")
k0 = int(np.searchsorted(peaks, t0 * rec.fs))
ix = np.arange(max(1, k0), min(len(peaks), max(1, k0) + 6))
cc = st.columns([4, 1], vertical_alignment="bottom")
cc[0].markdown("**Hitungan RR dan HR untuk detak di jendela waktu:**")
jelaskan(lambda: (st.latex(r"RR_i=\dfrac{R_i-R_{i-1}}{f_s}\;\text{(detik)}\qquad HR_{\text{sesaat}}=\dfrac{60}{RR_i}\qquad "
                           r"HR=\dfrac{60}{\overline{RR}}"),
                  st.markdown("Posisi R dalam nomor titik; dibagi fs (360 titik per detik) menjadi detik.")), "Rumus", cc[1])
if len(ix):
    st.dataframe(pd.DataFrame({"detak ke-": ix + 1, "posisi R (titik)": peaks[ix], "waktu (s)": np.round(peaks[ix] / rec.fs, 3),
                               "RR (s)": [fmt(v, 3) for v in rr[ix - 1]], "HR sesaat (bpm)": [fmt(60 / v, 1) for v in rr[ix - 1]]}),
                 hide_index=True, width="content")
    hitung(f"Contoh: RR detak ke-{ix[0] + 1} = ({fint(peaks[ix[0]])} − {fint(peaks[ix[0] - 1])}) ÷ {fmt(rec.fs, 0)} = <b>{fmt(rr[ix[0] - 1], 3)} s</b><br>"
           f"Rata-rata semua {fint(len(rr))} RR = {fmt(rr.mean(), 4)} s → HR = 60 ÷ {fmt(rr.mean(), 4)} = <b>{fmt(d['hr'], 1)} bpm</b> → <b>{rate}</b>")
ui.judul("Interval RR sepanjang rekaman", """Setiap titik = jarak antardua detak (ms) terhadap waktu.

- **Garis rata** = irama teratur. Makin tinggi garis, makin lambat jantung (HR = 60.000 ÷ RR ms).
- **Titik berwarna** = dugaan detak prematur (lonjakan turun lalu naik), lihat Langkah 4.
- **Daerah merah muda** = potongan yang dinilai tidak teratur, lihat Langkah 5.""")
t = peaks / rec.fs
fig = go.Figure(go.Scatter(x=t[1:], y=rr * 1000, mode="lines", line=dict(color=ui.RAW, width=1), name="RR",
                           hovertemplate="%{x:.1f} s · RR %{y:.0f} ms<extra></extra>"))
for k in ("awal", "bentuk"):
    m = d["kind"][1:] == k
    if m.any():
        fig.add_trace(go.Scatter(x=t[1:][m], y=rr[m] * 1000, mode="markers", name=NAME[k], marker=dict(color=COL[k], size=5)))
for w in W:
    if w["irregular"]:
        fig.add_vrect(x0=w["t0"], x1=w["t1"], fillcolor=ui.ACCENT, opacity=0.10, line_width=0)
st.plotly_chart(layout(fig, 260, "RR (ms)").update_xaxes(ticksuffix=" s"), width="stretch")

# ================================================================ LANGKAH 4: DETAK PREMATUR
langkah(4, "Dugaan detak prematur", "menemukan detak yang datang lebih awal atau bentuk QRS-nya berbeda.")
ui.judul("Sinyal dan detak yang ditandai", """Sinyal bersih (band-pass 0,5–40 Hz) dengan titik di setiap puncak R:

- **Hijau toska** = detak biasa.
- **Jingga** = datang lebih awal (RR pendek lalu jeda).
- **Ungu** = bentuk QRS berbeda dari detak khas (biasanya detak dari ventrikel).

Geser *Mulai* di panel kiri untuk melihat bagian lain.""")
fig = ui.add_trace(ui.ecg_figure(t0, t1, 320), clean, rec.fs, t0, t1, name="sinyal bersih")
vis = (peaks >= t0 * rec.fs) & (peaks <= t1 * rec.fs)
for k in COL:
    s = peaks[vis & (d["kind"] == k)]
    if len(s):
        fig.add_trace(go.Scatter(x=s / rec.fs, y=clean[s], mode="markers", name=NAME[k], marker=dict(color=COL[k], size=9),
                                 hovertemplate=NAME[k] + " %{x:.2f} s<extra></extra>"))
fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.12))
st.plotly_chart(fig, width="stretch")

# ---------- 4. periksa satu detak ----------
ui.judul("Periksa satu detak", lambda: (
    st.markdown("**Syarat datang lebih awal** (keduanya harus terpenuhi):"),
    st.latex(r"RR_{\text{lokal}}=\operatorname{median}(RR_{i-8},\dots,RR_{i+8})"),
    st.latex(r"RR_{\text{sebelum}}<" + f"{ar.EARLY}".replace(".", "{,}") + r"\times RR_{\text{lokal}}\quad\text{dan}\quad RR_{\text{sesudah}}>"
             + f"{ar.POST_MIN}".replace(".", "{,}") + r"\times RR_{\text{sebelum}}"),
    st.markdown("**Bentuk QRS berbeda:** daerah QRS (−50 sampai +100 ms) dibandingkan dengan **detak khas** (median semua detak) "
                "memakai korelasi Pearson:"),
    st.latex(r"r=\dfrac{\sum(a-\bar a)(b-\bar b)}{\sqrt{\sum(a-\bar a)^2\sum(b-\bar b)^2}}\quad r<"
             + f"{ar.CORR_MIN}".replace(".", "{,}") + r"\Rightarrow\text{bentuk berbeda}"),
    st.caption("r = 1 sama persis; r = 0 tidak mirip. Pada potongan yang tidak teratur, syarat datang lebih awal tidak dipakai.")),
    "Rumus")
flag = [i for i in range(1, len(peaks) - 1) if d["kind"][i] != "biasa"]
opts = ["(pilih nomor sendiri)"] + [f"detak ke-{i + 1} · detik {fmt(peaks[i] / rec.fs, 2)} · {NAME[d['kind'][i]]}" for i in flag[:300]]
cc = st.columns([3, 1], vertical_alignment="bottom")
pick = cc[0].selectbox("Pilih detak yang ditandai aplikasi", opts, index=1 if len(opts) > 1 else 0)
jelaskan("Daftar berisi detak yang ditandai aplikasi (maksimal 300 pertama). Pilih salah satu, atau pilih "
         "*(pilih nomor sendiri)* untuk memeriksa detak mana pun. Hitungan di bawah memakai angka rekaman ini.", "Penjelasan", cc[1])
i = flag[opts.index(pick) - 1] if pick != opts[0] else st.number_input("Nomor detak", 2, len(peaks) - 1, 2) - 1
lo = max(0, (i - 1) - ar.HALF)
loc = float(np.median(rr[lo:(i - 1) + ar.HALF + 1]))
pre, post = rr[i - 1], rr[i]
s1, s2 = pre < ar.EARLY * loc, post > ar.POST_MIN * pre
ok = lambda b: "✔ terpenuhi" if b else "✘ tidak"
hitung(f"Detak ke-{i + 1} (detik {fmt(peaks[i] / rec.fs, 2)})<br>"
       f"RR sebelum = <b>{fmt(pre, 3)} s</b>; RR lokal = median 17 RR = <b>{fmt(loc, 3)} s</b><br>"
       f"Syarat 1: {fmt(pre, 3)} &lt; {fmt(ar.EARLY, 2)} × {fmt(loc, 3)} = {fmt(ar.EARLY * loc, 3)} → {ok(s1)}<br>"
       f"Syarat 2: RR sesudah {fmt(post, 3)} &gt; {fmt(ar.POST_MIN, 1)} × {fmt(pre, 3)} = {fmt(ar.POST_MIN * pre, 3)} → {ok(s2)}<br>"
       f"Bentuk: r = {fmt(corr[i], 3)} → {'berbeda' if corr[i] < ar.CORR_MIN else 'normal'} (batas {fmt(ar.CORR_MIN, 2)})<br>"
       f"<b>Hasil aplikasi: {NAME[d['kind'][i]]}</b>")
if rec.r_peaks is not None and det["match"] is not None:
    mp = dict(det["match"][0])
    if i in mp:
        st.caption(f"Anotasi ahli untuk detak ini: kelas **{rec.labels[mp[i]]}** (N = normal, S = prematur atas ventrikel, "
                   "V = prematur ventrikel).")
B, A = int(round(.2 * rec.fs)), int(round(.4 * rec.fs))
idx = np.clip(peaks[:, None] + np.arange(-B, A)[None, :], 0, len(clean) - 1)
seg = clean[idx]
tmpl = np.median(seg - np.median(seg, axis=1, keepdims=True), axis=0)
ms = np.arange(-B, A) / rec.fs * 1000
fig = go.Figure()
fig.add_vrect(x0=-50, x1=100, fillcolor=ui.ACCENT, opacity=.07, line_width=0)
fig.add_trace(go.Scatter(x=ms, y=tmpl, name="detak khas (median)", line=dict(color=ui.INK, width=3)))
fig.add_trace(go.Scatter(x=ms, y=seg[i] - np.median(seg[i]), name=f"detak ke-{i + 1}",
                         line=dict(color=COL["bentuk"] if corr[i] < ar.CORR_MIN else COL["biasa"], width=2)))
st.plotly_chart(layout(fig, 260, "mV").update_xaxes(title="ms dari puncak R"), width="stretch")
st.caption("Garis hitam = detak khas pasien. Daerah merah muda = daerah QRS yang dibandingkan.")

ui.judul(f"Simulasi hitung tangan: detak ke-{i + 1}", f"""Simulasi ini mengikuti **detak yang dipilih di atas** dari angka mentah sampai keputusan,
dalam 8 langkah: **puncak R → interval RR → HR sesaat → RR lokal → syarat 1 → syarat 2 → bentuk QRS → keputusan**.

- **Berikutnya ▶ / ◀** maju-mundur satu langkah; tombol bernomor melompat ke langkah tertentu; **Putar** berjalan sendiri (5 detik per langkah).
- Grafik atas: sinyal bersih di sekitar detak, angka = nomor detak, lingkaran besar = detak yang diperiksa.
- Tabel kiri terisi bertahap (RR lalu HR). Baris merah muda = {2 * ar.HALF + 1} RR yang dipakai untuk RR lokal.
- Panel kanan: rumus dan hitungan langkah itu. Semua angka bisa dicek ulang dengan kalkulator.

Pilih detak lain di kotak **Pilih detak yang ditandai aplikasi** untuk mengulang simulasi pada detak itu.""", "Cara memakai")
components.html(simulasi.hitung_detak_html(clean, peaks, rec.fs, d, corr, i, seg, tmpl), height=640)

# ================================================================ LANGKAH 5: KETERATURAN
langkah(5, "Keteraturan irama", "menilai apakah jarak antardetak acak, seperti pada fibrilasi atrium.")
if not W:
    st.info("Rekaman terlalu pendek atau terlalu banyak detak berbentuk berbeda, sehingga tidak ada potongan yang bisa dinilai.")
else:
    ui.judul("Keteraturan tiap potongan", f"""Setiap batang = satu potongan {ar.WINDOW} interval RR. Tinggi batang = nilai
ketidakteraturan (median selisih RR ÷ median RR). Batang **merah** melewati ambang {fmt(ar.IRREG_THR, 2)} (garis putus-putus) =
potongan tidak teratur. Pilih sebuah potongan untuk melihat hitungannya.""")
    labels = [f"potongan {k + 1} · detik {fmt(w['t0'], 0)}–{fmt(w['t1'], 0)} · nilai {fmt(w['value'], 3)}"
              + (" · tidak teratur" if w["irregular"] else "") for k, w in enumerate(W)]
    kx = labels.index(st.selectbox("Pilih potongan", labels, index=next((k for k, w in enumerate(W) if w["irregular"]), 0)))
    size = ar.WINDOW if len(rr) >= ar.WINDOW else len(rr)
    ws = int(np.searchsorted(peaks, W[kx]["t0"] * rec.fs))
    s = rr[ws:ws + size]
    okm = ~(d["kind"][ws:ws + size + 1] == "bentuk")
    okr = okm[:-1] & okm[1:]
    dd = np.abs(np.diff(s))[okr[1:] & okr[:-1]]
    hitung(f"Potongan {kx + 1}: {len(s)} RR, {len(dd)} selisih dipakai<br>"
           f"median |ΔRR| = {fmt(np.median(dd), 4)} s; median RR = {fmt(np.median(s[okr]), 4)} s<br>"
           f"nilai = {fmt(np.median(dd), 4)} ÷ {fmt(np.median(s[okr]), 4)} = <b>{fmt(W[kx]['value'], 3)}</b> → "
           + (f"&gt; {fmt(ar.IRREG_THR, 2)}: <b>tidak teratur</b>" if W[kx]["irregular"] else f"≤ {fmt(ar.IRREG_THR, 2)}: <b>teratur</b>"))
    fig = go.Figure(go.Bar(x=np.arange(1, len(W) + 1), y=[w["value"] for w in W], name="nilai",
                           marker_color=[ui.ACCENT if w["irregular"] else COL["biasa"] for w in W]))
    fig.add_hline(y=ar.IRREG_THR, line=dict(color=ui.INK, dash="dash"), annotation_text=f"ambang {fmt(ar.IRREG_THR, 2)}")
    st.plotly_chart(layout(fig, 240, "nilai").update_layout(showlegend=False).update_xaxes(title="nomor potongan"), width="stretch")

# ================================================================ PENUTUP
st.divider()
ui.judul("Monitor berjalan", """Sinyal bersih diputar seperti monitor rumah sakit (25 mm/detik, 10 mm/mV), mulai dari posisi
*Mulai* di panel kiri, 2 menit, berulang. Titik merah = puncak R; angka HR = 60 ÷ RR terakhir.""")
if st.toggle("Tampilkan monitor berjalan"):
    ecg_monitor(clean, rec.fs, peaks, None, start=t0, duration=120, title=rec.name)

with st.expander("Unduh hasil per detak (CSV)"):
    st.caption("Berisi waktu tiap detak, RR sebelumnya, korelasi bentuk QRS, dan tanda dari aplikasi. Bisa dibuka dengan Excel.")
    df = pd.DataFrame({"waktu_s": np.round(peaks / rec.fs, 3), "rr_sebelum_s": np.r_[np.nan, np.round(rr, 3)],
                       "korelasi_qrs": np.round(corr, 3), "tanda": [NAME[k] for k in d["kind"]]})
    st.download_button("Unduh CSV", df.to_csv(index=False).encode(), file_name=f"deteksi_{rec.uid}.csv", mime="text/csv")
st.caption("Untuk pembelajaran, bukan alat diagnosis medis.")
