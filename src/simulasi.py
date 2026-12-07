"""Visual interaktif untuk menjelaskan perhitungan dan keputusan (dipasang lewat streamlit.components.v1.html).

- jalur_keputusan_html(): tiga pemeriksaan rekaman (kecepatan, detak prematur, keteraturan) → kesimpulan.
- hitung_detak_html(): simulasi hitung tangan satu detak, langkah demi langkah, dari puncak R sampai keputusan.

Semua angka dihitung dengan aturan yang sama dengan src/arrhythmia.py, sehingga sama dengan yang tampil di halaman.
"""
from __future__ import annotations

import html
import json

import numpy as np

from . import arrhythmia as ar

ACC, TEAL, AMBER, PURPLE, INK, INK2 = "#b3243f", "#2b7a76", "#c17a07", "#8d2e86", "#1b2130", "#4b5366"


def f(v, n=2):
    return f"{v:,.{n}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def fi(v):
    return f"{int(v):,}".replace(",", ".")


# Bagian bersama: gaya, ukuran bingkai otomatis (iframe satu asal dengan halaman Streamlit).
BASE_CSS = """
*{box-sizing:border-box} body{margin:0;font-family:"Source Sans Pro","Segoe UI",sans-serif;color:#1b2130;background:transparent;font-size:15px}
button{font:inherit;cursor:pointer;border:1px solid #d9c9cc;background:#fff;border-radius:8px;padding:5px 12px;color:#1b2130}
button:hover{border-color:#b3243f;color:#b3243f} button.on{background:#b3243f;color:#fff;border-color:#b3243f}
.bar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:2px 0 10px}
.hint{color:#4b5366;font-size:13px}
.calc{background:#fbf3f4;border-left:4px solid #b3243f;padding:8px 12px;margin:6px 0;line-height:1.55}
.ok{color:#2b7a76;font-weight:700} .no{color:#b3243f;font-weight:700}
"""
FIT_JS = """
function fitFrame(){let fe=null;try{fe=window.frameElement}catch(e){}
 if(!fe)return;const h=Math.ceil(document.getElementById('root').getBoundingClientRect().height)+12+'px';
 if(fe.style.height!==h){fe.style.height=h;fe.setAttribute('height',parseInt(h));
  if(fe.parentElement){fe.parentElement.style.height=h;fe.parentElement.style.minHeight=h;}}}
window.addEventListener('resize',fitFrame);setInterval(fitFrame,700);
"""


# ============================================================== 1. jalur keputusan rekaman
def jalur_keputusan_html(d: dict, minutes: float) -> str:
    rr, W = d["rr"], d["windows"]
    nb, frac = sum(w["irregular"] for w in W), d["irregular_frac"]
    hr, pct = d["hr"], d["premature_pct"]
    n_prem = int(d["premature"].sum())
    k1 = "bradikardia" if hr < ar.BRADY else "takikardia" if hr > ar.TACHY else None
    k2 = pct >= ar.PREMATURE_PCT
    k3 = None if frac is None else ("curiga fibrilasi atrium" if frac >= ar.AF_FRAC else "periode tidak teratur" if frac >= ar.PERIOD_FRAC else "")
    nodes = {
        "n0": ("Rekaman", [f"{fi(d['n'])} detak", f"{f(minutes, 1)} menit"],
               f"<b>Masukan:</b> {fi(d['n'])} puncak R dari Pan-Tompkins (Langkah 2), sehingga ada {fi(len(rr))} interval RR. "
               "Tiga pemeriksaan di kanan dijalankan semuanya; setiap pemeriksaan yang menjawab <b>ya</b> menambah satu tanda."),
        "d1": ("HR < 60 atau > 100?", [f"HR = {f(hr, 1)} bpm"],
               f"<b>Kecepatan jantung.</b> HR = 60 ÷ rata-rata RR = 60 ÷ {f(rr.mean(), 4)} s = <b>{f(hr, 1)} bpm</b>.<br>"
               f"Batas: &lt; {ar.BRADY} bpm = bradikardia, &gt; {ar.TACHY} bpm = takikardia. "
               + (f"<span class='no'>Ya → {k1}</span>" if k1 else f"<span class='ok'>Tidak → kecepatan normal ({ar.BRADY}–{ar.TACHY} bpm)</span>")),
        "d2": ("Detak prematur ≥ 1%?", [f"{fi(n_prem)} ÷ {fi(d['n'])} = {f(pct, 2)}%"],
               f"<b>Dugaan detak prematur</b> = datang lebih awal ({fi(d['n_early'])}) + bentuk QRS berbeda ({fi(d['n_shape'])}) = {fi(n_prem)} detak.<br>"
               f"{fi(n_prem)} ÷ {fi(d['n'])} × 100% = <b>{f(pct, 2)}%</b>. Batas: ≥ {ar.PREMATURE_PCT:g}%. "
               + ("<span class='no'>Ya → tanda: dugaan detak prematur</span>" if k2 else "<span class='ok'>Tidak → belum dianggap tanda</span>")
               + "<br>Cara menandai satu detak bisa diikuti di <b>Simulasi hitung tangan</b> (Langkah 4)."),
        "d3": ("Tidak teratur ≥ 20%?", ["tidak dinilai"] if frac is None else [f"{nb} ÷ {len(W)} = {f(100 * frac, 1)}%"],
               ("<b>Keteraturan.</b> Tidak ada potongan yang bisa dinilai, jadi pemeriksaan ini dilewati." if frac is None else
                f"<b>Keteraturan.</b> Rekaman dipotong per {ar.WINDOW} RR; potongan tidak teratur bila median |ΔRR| ÷ median RR &gt; "
                f"{f(ar.IRREG_THR, 2)}.<br>{nb} dari {len(W)} potongan tidak teratur = <b>{f(100 * frac, 1)}%</b> "
                f"({d['n_windows'] - len(W)} potongan tidak dinilai). Batas: ≥ 20% = periode tidak teratur, ≥ 50% = curiga fibrilasi atrium. "
                + (f"<span class='no'>Ya → {k3}</span>" if k3 else "<span class='ok'>Tidak → irama teratur</span>"))),
        "n4": ("Kesimpulan", ["Ada tanda aritmia" if d["signs"] else "Tidak ada tanda"],
               (f"<b>{len(d['signs'])} tanda</b> ditemukan: " + ", ".join(d["signs"]) + ". Satu tanda saja sudah cukup → <b>Ada tanda aritmia</b> (kotak kuning)."
                if d["signs"] else "Tidak ada pemeriksaan yang menjawab ya → <b>Tidak ditemukan tanda aritmia</b> (kotak hijau). "
                                   "Jenis aritmia lain tidak diperiksa.")),
    }
    pills = {"p1": (bool(k1), f"ya → {k1}" if k1 else "tidak → normal"),
             "p2": (k2, "ya → detak prematur" if k2 else "tidak → bukan tanda"),
             "p3": (bool(k3), "tidak dinilai" if frac is None else (f"ya → {k3}" if k3 else "tidak → teratur"))}

    X = {"n0": 90, "d1": 315, "d2": 555, "d3": 795, "n4": 1035}
    Y, PY = 105, 255
    s = []
    for a, b in [("n0", "d1"), ("d1", "d2"), ("d2", "d3"), ("d3", "n4")]:
        x0 = X[a] + (75 if a == "n0" else 98); x1 = X[b] - (98 if b != "n4" else 112)
        s.append(f'<line class="e" data-to="{b}" x1="{x0}" y1="{Y}" x2="{x1 - 4}" y2="{Y}" marker-end="url(#ah)"/>')
    for k in ("n0", "n4"):
        t, sub, _ = nodes[k]
        warn = k == "n4" and d["signs"]
        fill = "#fff7e0" if warn else "#eaf5f3" if k == "n4" else "#fff"
        stroke = AMBER if warn else TEAL if k == "n4" else INK2
        w = 150 if k == "n0" else 224
        s.append(f'<g class="nd" data-id="{k}"><rect x="{X[k] - w / 2}" y="{Y - 40}" width="{w}" height="80" rx="{40 if k == "n4" else 10}" '
                 f'fill="{fill}" stroke="{stroke}" stroke-width="2"/><text x="{X[k]}" y="{Y - 6}" class="t">{html.escape(t)}</text>'
                 f'<text x="{X[k]}" y="{Y + 18}" class="s">{html.escape(sub[0])}</text>'
                 + (f'<text x="{X[k]}" y="{Y + 34}" class="s">{html.escape(sub[1])}</text>' if len(sub) > 1 else "") + "</g>")
    for i, k in enumerate(("d1", "d2", "d3"), 1):
        t, sub, _ = nodes[k]
        x = X[k]; yes, lab = pills[f"p{i}"]
        s.append(f'<g class="nd" data-id="{k}"><polygon points="{x},{Y - 62} {x + 98},{Y} {x},{Y + 62} {x - 98},{Y}" fill="#fff" stroke="{INK2}" stroke-width="2"/>'
                 f'<text x="{x}" y="{Y - 6}" class="t sm">{html.escape(t)}</text><text x="{x}" y="{Y + 16}" class="s">{html.escape(sub[0])}</text></g>')
        col = AMBER if yes else "#9aa1b2" if lab == "tidak dinilai" else TEAL
        s.append(f'<line class="e" data-to="p{i}" x1="{x}" y1="{Y + 64}" x2="{x}" y2="{PY - 26}" marker-end="url(#ah)"/>'
                 f'<text class="yn" data-to="p{i}" x="{x + 8}" y="{Y + 96}">{"ya" if yes else "tidak" if lab != "tidak dinilai" else "–"}</text>')
        s.append(f'<g class="nd pill" data-id="d{i}" data-p="p{i}"><rect x="{x - 105}" y="{PY - 22}" width="210" height="44" rx="22" fill="{col}22" stroke="{col}" stroke-width="2"/>'
                 f'<text x="{x}" y="{PY + 5}" class="pl" fill="{col}">{html.escape(lab)}</text></g>')
        if yes:
            bx, by = X["n4"] - 36 + i * 18, PY + 30 + i * 9
            s.append(f'<path class="e bus" data-to="n4" d="M{x},{PY + 22} L{x},{by} L{bx},{by} L{bx},{Y + 44}" '
                     f'stroke="{AMBER}" marker-end="url(#ahw)"/>')
    svg = (f'<svg viewBox="0 0 1160 320" id="svg"><defs>'
           f'<marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="{INK2}"/></marker>'
           f'<marker id="ahw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="{AMBER}"/></marker>'
           f'</defs>{"".join(s)}</svg>')
    info = {k: v[2] for k, v in nodes.items()}
    order = ["n0", "d1", "p1", "d2", "p2", "d3", "p3", "n4"]
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{BASE_CSS}
svg{{width:100%;height:auto;display:block}}
.t{{font-size:17px;font-weight:700;text-anchor:middle;fill:{INK}}} .t.sm{{font-size:14.5px}} .s{{font-size:14px;text-anchor:middle;fill:{INK2}}}
.pl{{font-size:15px;font-weight:700;text-anchor:middle}} .yn{{font-size:14px;fill:{INK2};font-style:italic}}
.e{{stroke:{INK2};stroke-width:2;fill:none}} .bus{{stroke-dasharray:6 5;stroke-width:2}}
.nd{{cursor:pointer;transition:opacity .35s}} .nd:hover rect,.nd:hover polygon{{stroke-width:3.5}}
.nd.sel rect,.nd.sel polygon{{stroke:{ACC};stroke-width:4}}
.play .nd,.play .e,.play .yn{{opacity:.12}} .play .show{{opacity:1!important}}
#panel{{min-height:92px}}
</style></head><body><div id="root">
<div class="bar"><button id="play">▶ Putar keputusan</button><span class="hint">Klik kotak atau belah ketupat untuk melihat hitungannya.</span></div>
{svg}<div id="panel" class="calc"></div></div>
<script>
const INFO={json.dumps(info, ensure_ascii=False)}, ORDER={json.dumps(order)};
const root=document.getElementById('root'),panel=document.getElementById('panel');
function sel(id){{document.querySelectorAll('.nd').forEach(g=>g.classList.toggle('sel',g.dataset.id===id&&!g.dataset.p));panel.innerHTML=INFO[id];}}
document.querySelectorAll('.nd').forEach(g=>g.addEventListener('click',()=>{{stop();sel(g.dataset.id)}}));
let tm=null;
function stop(){{clearInterval(tm);tm=null;root.classList.remove('play');document.querySelectorAll('.show').forEach(e=>e.classList.remove('show'));
 document.getElementById('play').textContent='▶ Putar keputusan';}}
document.getElementById('play').onclick=()=>{{if(tm){{stop();return}}
 root.classList.add('play');document.getElementById('play').textContent='❚❚ Berhenti';let k=0;
 const step=()=>{{if(k>=ORDER.length){{stop();sel('n4');return}}const id=ORDER[k];
  const els=id.startsWith('p')?[...document.querySelectorAll(`[data-p="${{id}}"],[data-to="${{id}}"]`)]:[...document.querySelectorAll(`.nd[data-id="${{id}}"]:not(.pill),[data-to="${{id}}"]`)];
  els.forEach(e=>e.classList.add('show'));sel(id.startsWith('p')?'d'+id[1]:id);k++;}};
 step();tm=setInterval(step,1900);}};
sel('n4');
{FIT_JS}
</script></body></html>"""


# ============================================================== 2. simulasi hitung tangan satu detak
def nilai_detak(peaks, fs: float, d: dict, corr, i: int) -> dict:
    """Hitungan keputusan satu detak (indeks i, 1 ≤ i ≤ n−2), ditulis ulang langkah demi langkah dari ar.detect."""
    peaks = np.asarray(peaks, int); rr = d["rr"]
    lo, hi = max(0, (i - 1) - ar.HALF), min(len(rr), (i - 1) + ar.HALF + 1)
    loc = float(np.median(rr[lo:hi]))
    pre, post = float(rr[i - 1]), float(rr[i])
    s1, s2 = bool(pre < ar.EARLY * loc), bool(post > ar.POST_MIN * pre)
    r = float(corr[i]); shape = r < ar.CORR_MIN
    size = ar.WINDOW if len(rr) >= ar.WINDOW else len(rr)
    in_irr = False
    for w in d["windows"]:
        if w["irregular"]:
            k0 = int(np.searchsorted(peaks, round(w["t0"] * fs)))
            in_irr |= k0 <= i < k0 + size
    kind = "bentuk" if shape else "awal" if (s1 and s2 and not in_irr) else "biasa"
    return dict(lo=lo, hi=hi, loc=loc, pre=pre, post=post, s1=s1, s2=s2, r=r, shape=shape, in_irr=in_irr, kind=kind)


def hitung_detak_html(clean, peaks, fs: float, d: dict, corr, i: int, seg, tmpl) -> str:
    """Langkah demi langkah untuk detak ke-(i+1): R → RR → HR → RR lokal → syarat 1 → syarat 2 → bentuk → keputusan."""
    peaks = np.asarray(peaks, int); rr = d["rr"]; n = len(peaks)
    v = nilai_detak(peaks, fs, d, corr, i)
    lo, hi, loc, pre, post = v["lo"], v["hi"], v["loc"], v["pre"], v["post"]
    s1, s2, r, shape, in_irr = v["s1"], v["s2"], v["r"], v["shape"], v["in_irr"]
    kind = d["kind"][i]           # tes memastikan v["kind"] selalu sama dengan hasil aplikasi
    b0, b1 = lo, min(n - 1, hi)
    rows = list(range(b0, b1 + 1))

    # ---- grafik sinyal (koordinat SVG 1000 × 230)
    t0, t1 = peaks[b0] / fs - 0.35, peaks[b1] / fs + 0.35
    a, z = max(0, int(t0 * fs)), min(len(clean), int(t1 * fs))
    y = np.asarray(clean[a:z], float); step = max(1, len(y) // 1400)
    ymin, ymax = float(y.min()), float(y.max())
    pad = (ymax - ymin) * 0.12 + 1e-9
    X = lambda t: 20 + (t - t0) / (t1 - t0) * 960
    Yf = lambda v: 205 - (v - ymin + pad) / (ymax - ymin + 2 * pad) * 170
    pts = " ".join(f"{X((a + k) / fs):.1f},{Yf(y[k]):.1f}" for k in range(0, len(y), step))
    ch = [f'<polyline points="{pts}" fill="none" stroke="{INK}" stroke-width="1.3"/>']
    win_x0, win_x1 = X(peaks[lo] / fs), X(peaks[min(n - 1, hi)] / fs)
    ch.insert(0, f'<rect class="win" x="{win_x0:.1f}" y="18" width="{win_x1 - win_x0:.1f}" height="195" fill="{ACC}" opacity="0"/>')
    qx0, qx1 = X(peaks[i] / fs - 0.05), X(peaks[i] / fs + 0.10)
    ch.insert(0, f'<rect class="qrs" x="{qx0:.1f}" y="18" width="{qx1 - qx0:.1f}" height="195" fill="{PURPLE}" opacity="0"/>')
    for b in rows:
        px, py = X(peaks[b] / fs), Yf(clean[peaks[b]])
        tgt = " tgt" if b == i else ""
        ch.append(f'<g class="rp{tgt}"><circle cx="{px:.1f}" cy="{py:.1f}" r="{6.5 if b == i else 4.5}" fill="{ACC}"/>'
                  f'<text x="{px:.1f}" y="{(py - 10) if py < 150 else min(212, py + 22):.1f}" class="bn">{b + 1}</text></g>')
    for cls, bb, lab in (("pre", i, f"RR sebelum {f(pre, 3)} s"), ("post", i + 1, f"RR sesudah {f(post, 3)} s")):
        xa, xb = X(peaks[bb - 1] / fs), X(peaks[bb] / fs)
        ch.append(f'<g class="br {cls}"><path d="M{xa:.1f},222 L{xa:.1f},214 L{xb:.1f},214 L{xb:.1f},222" fill="none" stroke="{AMBER}" stroke-width="2.5"/>'
                  f'<text x="{(xa + xb) / 2:.1f}" y="238" class="brl">{lab}</text></g>')
    chart = f'<svg viewBox="0 0 1000 245" id="chart">{"".join(ch)}</svg>'

    # ---- tabel
    tr = []
    for j, b in enumerate(rows):
        has = b >= 1
        inw = lo + 1 <= b <= hi
        cls = ("tgt " if b == i else "") + ("inw" if inw else "")
        rrv = f(rr[b - 1], 3) if has else "–"
        calc = f"({fi(peaks[b])} − {fi(peaks[b - 1])}) ÷ {fs:g}" if has else ""
        tr.append(f'<tr class="{cls}" style="--d:{j}"><td>{b + 1}</td><td>{fi(peaks[b])}</td><td>{f(peaks[b] / fs, 3)}</td>'
                  f'<td class="c-rr"><span title="{calc}">{rrv}</span></td><td class="c-hr"><span>{f(60 / rr[b - 1], 1) if has else "–"}</span></td></tr>')
    table = ('<table><thead><tr><th>detak</th><th>posisi R (titik)</th><th>waktu (s)</th><th class="c-rr">RR (s)</th>'
             f'<th class="c-hr">HR (bpm)</th></tr></thead><tbody>{"".join(tr)}</tbody></table>')

    # ---- isi tiap langkah
    win_rr = rr[lo:hi]; srt = np.sort(win_rr); m = len(srt)
    mid = [m // 2] if m % 2 else [m // 2 - 1, m // 2]
    sorted_html = " ".join(f'<span class="chip{" med" if k in mid else ""}">{f(v, 3)}</span>' for k, v in enumerate(srt))

    def bars(lv, lt, rv, rt, ok, less):
        mx = max(lv, rv) * 1.15
        row = lambda v, t, c: (f'<div class="brow"><div class="blab">{t}</div><div class="btrack"><div class="bfill" style="width:{100 * v / mx:.1f}%;background:{c}"></div>'
                               f'</div><div class="bval">{f(v, 3)} s</div></div>')
        return (row(lv, lt, AMBER) + row(rv, rt, INK2)
                + f'<div class="verdict {"ok" if ok else "no"}">{f(lv, 3)} {"&lt;" if less else "&gt;"} {f(rv, 3)} → {"✔ terpenuhi" if ok else "✘ tidak terpenuhi"}</div>')

    q = slice(int(round(0.2 * fs)) - int(round(0.05 * fs)), int(round(0.2 * fs)) + int(round(0.1 * fs)))
    aa = seg[i, q] - seg[i, q].mean(); bb_ = tmpl[q] - tmpl[q].mean()
    sab, saa, sbb = float(aa @ bb_), float(aa @ aa), float(bb_ @ bb_)
    ms = (np.arange(q.start, q.stop) - int(round(0.2 * fs))) / fs * 1000
    lim = max(np.abs(aa).max(), np.abs(bb_).max()) * 1.1 + 1e-9
    px = lambda v: 30 + (v + 50) / 150 * 440
    py = lambda v: 80 - v / lim * 62
    pl = lambda arr: " ".join(f"{px(u):.1f},{py(v):.1f}" for u, v in zip(ms, arr))
    shp_col = PURPLE if shape else TEAL
    mini = (f'<svg viewBox="0 0 500 165" class="mini"><line x1="30" y1="80" x2="470" y2="80" stroke="#ddd"/>'
            f'<polyline points="{pl(bb_)}" fill="none" stroke="{INK}" stroke-width="3"/>'
            f'<polyline points="{pl(aa)}" fill="none" stroke="{shp_col}" stroke-width="2.2"/>'
            f'<text x="30" y="160" class="ax">−50 ms</text><text x="250" y="160" class="ax" text-anchor="middle">puncak R</text>'
            f'<text x="470" y="160" class="ax" text-anchor="end">+100 ms</text>'
            f'<text x="36" y="14" class="ax" fill="{INK}">— detak khas (b)</text><text x="200" y="14" class="ax" fill="{shp_col}">— detak ke-{i + 1} (a)</text></svg>')

    NAME = {"bentuk": ("bentuk QRS berbeda", PURPLE), "awal": ("datang lebih awal", AMBER), "biasa": ("detak biasa", TEAL)}
    q1 = ("ya" if shape else "tidak")
    q2 = "ya" if (s1 and s2) else "tidak"
    path = [(f"Bentuk QRS berbeda? r = {f(r, 3)} {'&lt;' if shape else '≥'} {f(ar.CORR_MIN, 2)}", q1, shape)]
    if not shape:
        path.append((f"Datang lebih awal? syarat 1 {'✔' if s1 else '✘'}, syarat 2 {'✔' if s2 else '✘'}", q2, s1 and s2))
        if s1 and s2:
            path.append(("Berada di potongan yang tidak teratur?", "ya" if in_irr else "tidak", in_irr))
    flow = "".join(f'<div class="fq"><span>{t}</span><b class="{"no" if hit else "ok"}">{ans}</b></div><div class="arw">↓</div>' for t, ans, hit in path)
    nm, col = NAME[kind]
    flow += f'<div class="res" style="border-color:{col};color:{col};background:{col}18">Hasil: {nm}</div>'
    note = ("<div class='hint'>Pada potongan yang tidak teratur, syarat datang lebih awal tidak dipakai, karena pada irama acak "
            "semua detak tampak awal.</div>" if (s1 and s2 and in_irr and not shape) else "")

    steps = [
        ("Puncak R", f"""Pan-Tompkins (Langkah 2) memberi <b>posisi setiap puncak R</b> dalam nomor titik. Detak yang diperiksa:
<b>detak ke-{i + 1}</b> (lingkaran besar). Waktu = posisi ÷ fs.
<div class="calc">detak ke-{i + 1}: posisi R = titik {fi(peaks[i])} → waktu = {fi(peaks[i])} ÷ {fs:g} = <b>{f(peaks[i] / fs, 3)} s</b></div>"""),
        ("Interval RR", f"""RR = jarak antardua puncak R berurutan, dalam detik. Kolom RR di tabel terisi satu per satu.
<div class="calc">RR<sub>i</sub> = (R<sub>i</sub> − R<sub>i−1</sub>) ÷ fs<br>
RR sebelum detak ke-{i + 1} = ({fi(peaks[i])} − {fi(peaks[i - 1])}) ÷ {fs:g} = <b>{f(pre, 3)} s</b><br>
RR sesudahnya = ({fi(peaks[i + 1])} − {fi(peaks[i])}) ÷ {fs:g} = <b>{f(post, 3)} s</b></div>"""),
        ("HR sesaat", f"""HR sesaat = berapa detak per menit bila jarak RR itu terus berulang.
<div class="calc">HR = 60 ÷ RR<br>detak ke-{i + 1}: 60 ÷ {f(pre, 3)} = <b>{f(60 / pre, 1)} bpm</b>
(rata-rata seluruh rekaman: <b>{f(d['hr'], 1)} bpm</b>)</div>"""),
        ("RR lokal", f"""RR lokal = <b>median</b> {len(win_rr)} RR di sekitar detak ini (8 sebelum sampai 8 sesudah; baris merah muda di tabel).
Median dipakai karena tidak terpengaruh satu-dua RR yang ekstrem. Diurutkan dari kecil ke besar:
<div class="chips">{sorted_html}</div>
<div class="calc">Nilai tengah{" (rata-rata dua nilai tengah)" if len(mid) == 2 else ""} = <b>RR lokal = {f(loc, 3)} s</b></div>"""),
        ("Syarat 1", f"""<b>Datang lebih awal:</b> RR sebelum harus lebih pendek dari {f(ar.EARLY, 2)} × RR lokal.
<div class="calc">{f(ar.EARLY, 2)} × {f(loc, 3)} = <b>{f(ar.EARLY * loc, 3)} s</b></div>
{bars(pre, "RR sebelum", ar.EARLY * loc, f"{f(ar.EARLY, 2)} × RR lokal", s1, True)}"""),
        ("Syarat 2", f"""<b>Ada jeda sesudahnya:</b> RR sesudah harus lebih panjang dari {f(ar.POST_MIN, 1)} × RR sebelum.
<div class="calc">{f(ar.POST_MIN, 1)} × {f(pre, 3)} = <b>{f(ar.POST_MIN * pre, 3)} s</b></div>
{bars(post, "RR sesudah", ar.POST_MIN * pre, f"{f(ar.POST_MIN, 1)} × RR sebelum", s2, False)}"""),
        ("Bentuk QRS", f"""Daerah QRS (−50 sampai +100 ms, {len(aa)} titik) dibandingkan dengan <b>detak khas</b> (median semua detak)
memakai korelasi Pearson. Kedua kurva dikurangi rata-ratanya dulu.
{mini}
<div class="calc">Σab = {f(sab, 3)}; Σa² = {f(saa, 3)}; Σb² = {f(sbb, 3)}<br>
r = Σab ÷ √(Σa² × Σb²) = {f(sab, 3)} ÷ √({f(saa, 3)} × {f(sbb, 3)}) = <b>{f(r, 3)}</b> →
{"<span class='no'>&lt; 0,90: bentuk berbeda</span>" if shape else "<span class='ok'>≥ 0,90: bentuk normal</span>"}</div>"""),
        ("Keputusan", f"""Aplikasi memutuskan jenis detak dengan urutan ini (jalur yang dilalui detak ke-{i + 1}):
<div class="flow">{flow}</div>{note}"""),
    ]
    chips = "".join(f'<button class="st" data-k="{k}">{k + 1}. {t}</button>' for k, (t, _) in enumerate(steps))
    panels = "".join(f'<div class="pn" data-k="{k}"><h4>Langkah {k + 1} dari {len(steps)} · {t}</h4>{body}</div>' for k, (t, body) in enumerate(steps))
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{BASE_CSS}
#chart{{width:100%;height:auto;display:block;background:#fffdfc;border:1px solid #ecdfe1;border-radius:10px}}
.bn{{font-size:12px;text-anchor:middle;fill:{INK2}}} .rp{{opacity:0;transition:opacity .4s}} .rp.tgt circle{{stroke:#fff;stroke-width:2}}
.rp.tgt .bn{{font-weight:700;fill:{ACC};font-size:14px}}
.br{{opacity:0;transition:opacity .4s}} .brl{{font-size:13px;text-anchor:middle;fill:{AMBER};font-weight:700}}
.win,.qrs{{transition:opacity .4s}}
.ge0 .rp{{opacity:1}} .ge1 .br{{opacity:1}} .ge1 .br.post{{opacity:.35}} .s1 .br.post,.s5 .br.post{{opacity:1}}
.s3 .win{{opacity:.08}} .s6 .qrs{{opacity:.15}} .s6 .br{{opacity:.2}}
.grid{{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.15fr);gap:16px;margin-top:10px}}
@media (max-width:760px){{.grid{{grid-template-columns:1fr}}}}
.tw{{max-height:370px;overflow:auto;border:1px solid #ecdfe1;border-radius:8px}}
table{{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}}
th,td{{padding:4px 8px;text-align:right;border-bottom:1px solid #f1e7e9}} th{{background:#faf5f6;position:sticky;top:0}}
tr.tgt td{{background:#fbe9ec;font-weight:700}} .s3 tr.inw td{{background:#fdf1f3}} .s3 tr.tgt td{{background:#f6d5db}}
.c-rr span,.c-hr span{{opacity:0;transition:opacity .25s}} .ge1 .c-rr span{{opacity:1;transition-delay:calc(var(--d)*90ms)}}
.ge2 .c-hr span{{opacity:1;transition-delay:calc(var(--d)*90ms)}}
.pn{{display:none;line-height:1.5}} .pn h4{{margin:0 0 6px;color:{ACC}}}
.chips{{display:flex;flex-wrap:wrap;gap:4px;margin:6px 0}} .chip{{background:#f3eef0;border-radius:6px;padding:1px 6px;font-size:13px;font-variant-numeric:tabular-nums}}
.chip.med{{background:{ACC};color:#fff;font-weight:700}}
.brow{{display:grid;grid-template-columns:150px 1fr 70px;gap:8px;align-items:center;margin:6px 0}} .blab{{font-size:14px}}
.btrack{{background:#f1e7e9;border-radius:6px;height:18px}} .bfill{{height:18px;border-radius:6px;transition:width .6s}} .bval{{font-size:14px;text-align:right}}
.verdict{{margin-top:6px}} .mini{{width:100%;max-width:520px;height:auto}} .ax{{font-size:12px;fill:{INK2}}}
.flow{{margin-top:6px}} .fq{{display:flex;justify-content:space-between;gap:10px;border:1.5px solid #d9c9cc;border-radius:8px;padding:6px 10px;background:#fff}}
.arw{{text-align:center;color:{INK2};line-height:1.1}} .res{{border:2px solid;border-radius:20px;padding:6px 12px;font-weight:700;text-align:center}}
.st{{font-size:13px;padding:4px 9px}}
</style></head><body><div id="root">
<div class="bar"><button id="prev">◀</button><button id="next">Berikutnya ▶</button><button id="play">▶ Putar</button><button id="reset">↺ Ulang</button>
<span class="hint">Detak ke-{i + 1} · detik {f(peaks[i] / fs, 2)}</span></div>
<div class="bar">{chips}</div>
{chart}
<div class="grid"><div class="tw">{table}</div><div>{panels}</div></div></div>
<script>
const N={len(steps)};let cur=0,tm=null;const root=document.getElementById('root');
function go(k){{cur=Math.max(0,Math.min(N-1,k));
 root.className=Array.from({{length:N}},(_,j)=>j<=cur?'ge'+j:'').join(' ')+' s'+cur;
 document.querySelectorAll('.pn').forEach(p=>p.style.display=(+p.dataset.k===cur)?'block':'none');
 document.querySelectorAll('.st').forEach(b=>b.classList.toggle('on',+b.dataset.k===cur));
 document.getElementById('next').disabled=cur===N-1;document.getElementById('prev').disabled=cur===0;
 const row=document.querySelector('tr.tgt'),tw=document.querySelector('.tw');   // gulir tabel saja, bukan halaman
 if(row&&tw)tw.scrollTo({{top:row.offsetTop-tw.clientHeight/2,behavior:'smooth'}});}}
function stop(){{clearInterval(tm);tm=null;document.getElementById('play').textContent='▶ Putar';}}
document.getElementById('next').onclick=()=>{{stop();go(cur+1)}};document.getElementById('prev').onclick=()=>{{stop();go(cur-1)}};
document.getElementById('reset').onclick=()=>{{stop();go(0)}};
document.querySelectorAll('.st').forEach(b=>b.onclick=()=>{{stop();go(+b.dataset.k)}});
document.getElementById('play').onclick=()=>{{if(tm){{stop();return}}if(cur===N-1)go(0);document.getElementById('play').textContent='❚❚ Berhenti';
 tm=setInterval(()=>{{if(cur>=N-1){{stop();return}}go(cur+1)}},5000);}};
go(0);
{FIT_JS}
</script></body></html>"""
