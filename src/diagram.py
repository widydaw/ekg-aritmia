"""Diagram alur proyek berbentuk gambar (SVG): tiga jalur A membuat, B mengolah, C membaca.

Setiap kotak bisa diklik untuk memunculkan penjelasan; tombol "Putar alur" menyorot kotak satu per satu.
Isi penjelasan juga dipakai untuk versi daftar (lihat beranda.py).
"""
from __future__ import annotations

import html
import json

from .data_loader import DS1, DS2

W = 1140                                   # lebar gambar (satuan viewBox)
LANE_X = {"A": 190, "B": 570, "C": 950}    # titik tengah tiap jalur
LANE = {
    "A": ("Membuat aplikasi", "yang kami kerjakan", "#2563a8", "#eaf2fb"),
    "B": ("Mengolah sinyal", "yang dikerjakan aplikasi", "#b3243f", "#fbf1f3"),
    "C": ("Membaca hasil", "yang dilakukan pengguna", "#2b7a76", "#e8f3f1"),
}

# id: (jalur, baris, bentuk, judul, keterangan singkat, penjelasan HTML, dx)
NODES = {
    "A1": ("A", 0, "rect", "Menentukan masalah", "rumusan masalah",
           "Kami menetapkan tiga rumusan masalah: (1) membersihkan sinyal EKG dan menemukan setiap detak, (2) mengukur ketepatan "
           "detektor terhadap anotasi ahli, (3) memakai interval RR dan bentuk QRS untuk menyimpulkan ada tanda aritmia atau tidak."),
    "A2": ("A", 1, "rect", "Mengumpulkan data", "MIT-BIH · PhysioNet",
           f"MIT-BIH Arrhythmia Database (PhysioNet): 48 rekaman ±30 menit, 360 Hz, dua kanal, beranotasi ahli jantung. "
           f"Empat rekaman alat pacu (102, 104, 107, 217) dibuang, sisa {len(DS1 + DS2)}. Dibagi per pasien: <b>DS1</b> "
           f"({len(DS1)} rekaman) untuk menyetel ambang aturan, <b>DS2</b> ({len(DS2)} rekaman, pasien lain) untuk menguji."),
    "A3": ("A", 2, "rect", "Mempelajari data", ".hea · .dat · .atr",
           "Berkas dibaca dengan pustaka <i>wfdb</i>: <b>.hea</b> berisi keterangan (fs, penguatan, sadapan), <b>.dat</b> berisi sinyal "
           "mentah (format 212), <b>.atr</b> berisi posisi dan jenis tiap detak. Nilai ADC diubah ke mV: (nilai − titik nol) ÷ penguatan. "
           "Anotasi ahli dipakai sebagai kunci jawaban."),
    "A4": ("A", 3, "rect", "Merancang filter", "band-pass 0,5–40 Hz",
           "Kami mencoba band-pass Butterworth, band-pass + notch, dan filter median, lalu membandingkan spektrumnya. Dipilih "
           "band-pass Butterworth orde 4, 0,5–40 Hz, disaring dua arah agar gelombang tidak bergeser."),
    "A5": ("A", 4, "rect", "Membuat detektor R", "Pan-Tompkins (1985)",
           "Pan-Tompkins ditulis sendiri dengan NumPy/SciPy: band-pass 5–15 Hz, turunan, kuadrat, integrasi 150 ms, ambang adaptif. "
           "Hasilnya dicocokkan dengan anotasi ahli (toleransi 150 ms) untuk menghitung sensitivitas dan presisi."),
    "A6": ("A", 6, "rect", "Menyusun aturan aritmia", "RR · bentuk QRS · keteraturan",
           "Aturan sederhana tanpa machine learning: HR &lt; 60 / &gt; 100 bpm; detak datang lebih awal bila RR &lt; 0,88 × RR lokal lalu "
           "ada jeda; bentuk QRS berbeda bila korelasi &lt; 0,90; keteraturan per 30 RR. Ambang disetel hanya pada DS1."),
    "A7": ("A", 7, "rect", "Membangun web", "Streamlit · Plotly · pytest",
           "Halaman web dibuat dengan Streamlit (Python) dan grafik interaktif Plotly: unggah berkas, monitor berjalan, dan tombol ⓘ "
           "penjelasan. Fungsi pengolahan diuji otomatis dengan pytest."),
    "A8": ("A", 8, "rect", "Menerbitkan", "GitHub · Streamlit Cloud",
           "Kode diunggah ke GitHub, lalu dijalankan di Streamlit Community Cloud sehingga bisa dibuka dari browser tanpa memasang apa pun."),

    "B1": ("B", 0, "oval", "Mulai", "rekaman EKG",
           "Titik awal pengolahan: satu rekaman EKG."),
    "B2": ("B", 1, "input", "Masukan rekaman", "unggah · MIT-BIH · sintetis",
           "Pengguna memilih rekaman MIT-BIH, contoh sintetis, atau mengunggah berkas sendiri (WFDB, EDF, HL7 aECG, MAT, CSV) "
           "di panel kiri."),
    "B3": ("B", 2, "rect", "Membaca dan menyeragamkan", "→ mV · sadapan MLII · 360 Hz",
           "Isi berkas diubah ke milivolt, sadapan dipilih (MLII bila ada), frekuensi disamakan ke 360 Hz, panjang dibatasi 30 menit."),
    "B4": ("B", 3, "rect", "Filter", "band-pass 0,5–40 Hz · Langkah 1",
           "Membuang garis dasar bergeser (&lt; 0,5 Hz) serta derau otot dan listrik (&gt; 40 Hz) tanpa merusak gelombang P, QRS, T."),
    "B5": ("B", 4, "rect", "Mencari puncak R", "Pan-Tompkins · Langkah 2",
           "Menemukan posisi setiap detak pada sinyal bersih. Bila ada .atr, hasilnya dibandingkan dengan anotasi ahli."),
    "B6": ("B", 5, "rect", "Interval RR dan HR", "HR = 60 ÷ RR · Langkah 3",
           "RR = jarak antardua puncak R (detik). HR rata-rata = 60 ÷ rata-rata RR."),
    "B7": ("B", 6, "rect", "Detak prematur", "datang awal · bentuk QRS · Langkah 4",
           "Detak ditandai dugaan prematur bila datang lebih awal (RR &lt; 0,88 × RR lokal dan RR sesudah &gt; 1,2 × RR sebelum) atau "
           "bentuk QRS-nya berbeda dari detak khas (korelasi r &lt; 0,90)."),
    "B8": ("B", 7, "rect", "Keteraturan irama", "per 30 RR · Langkah 5",
           "Rekaman dipotong per 30 RR. Potongan tidak teratur bila median |ΔRR| ÷ median RR &gt; 0,09."),
    "B9": ("B", 8, "diamond", "Ada tanda aritmia?", "HR · prematur ≥ 1% · tidak teratur ≥ 20%",
           "Keputusan: <b>ya</b> bila HR &lt; 60 atau &gt; 100 bpm, atau dugaan detak prematur ≥ 1% detak, atau ≥ 20% potongan tidak "
           "teratur (≥ 50% → curiga fibrilasi atrium). Selain itu <b>tidak</b>."),
    "B10": ("B", 9, "oval", "Ada tanda aritmia", "beserta jenisnya",
            "Kotak kuning: ada tanda aritmia, beserta jenisnya (bradikardia, takikardia, dugaan detak prematur, irama tidak teratur).", -100),
    "B11": ("B", 9, "oval", "Tidak ada tanda", "untuk jenis yang diperiksa",
            "Kotak hijau: tidak ditemukan tanda aritmia menurut aturan aplikasi. Jenis aritmia lain tidak diperiksa.", 100),

    "C1": ("C", 3, "rect", "Cek kebersihan sinyal", "Langkah 1",
           "Nyalakan sakelar sinyal asli dan bandingkan dengan sinyal bersih: garis dasar harus rata dan QRS tetap tajam."),
    "C2": ("C", 4, "rect", "Cek detak yang ditemukan", "Langkah 2 · Se dan PPV",
           "Titik merah harus berada di setiap puncak QRS. Sensitivitas dan presisi mendekati 100% berarti detektor jarang meleset."),
    "C3": ("C", 5, "rect", "Baca grafik RR", "rata · lonjakan · acak",
           "Garis rata = teratur. Lonjakan turun lalu naik = detak prematur. Titik berserakan acak = irama tidak teratur. "
           "HR 60–100 bpm = normal."),
    "C4": ("C", 6, "rect", "Baca detak yang ditandai", "Langkah 4 · warna titik",
           "Hijau toska = detak biasa, jingga = datang lebih awal, ungu = bentuk QRS berbeda. Pilih satu detak untuk melihat "
           "hitungan kedua syarat dan nilai r-nya."),
    "C5": ("C", 9, "oval", "Baca kesimpulan", "bukan diagnosis medis",
           "Hijau = tidak ditemukan tanda aritmia; kuning = ada tanda aritmia beserta jenisnya. Ini alat belajar, bukan diagnosis medis."),
}

# (dari, ke, jenis, label): jenis "alur" = garis utama, "pakai" = hasil kolom A dipakai, "baca" = dibaca pengguna
EDGES = ([(f"A{i}", f"A{i + 1}", "alur", "") for i in range(1, 8)]
         + [(f"B{i}", f"B{i + 1}", "alur", "") for i in range(1, 9)]
         + [("B9", "B10", "alur", "ya"), ("B9", "B11", "alur", "tidak")]
         + [("C1", "C2", "alur", ""), ("C2", "C3", "alur", ""), ("C3", "C4", "alur", ""), ("C4", "C5", "alur", "")]
         + [("A2", "B2", "pakai", "data"), ("A4", "B4", "pakai", "rancangan"), ("A5", "B5", "pakai", "detektor"),
            ("A6", "B7", "pakai", "aturan"),
            ("B4", "C1", "baca", ""), ("B5", "C2", "baca", ""), ("B6", "C3", "baca", ""), ("B7", "C4", "baca", ""),
            ("B10", "C5", "baca", ""), ("B11", "C5", "baca", "")])

SIZE = {"rect": (250, 56), "input": (250, 56), "oval": (190, 52), "diamond": (300, 112)}


def _y(row: int) -> float:
    return 112 + row * 88 + (22 if row >= 8 else 0) + (34 if row >= 9 else 0)


def _pos(nid):
    lane, row, shape = NODES[nid][:3]
    dx = NODES[nid][6] if len(NODES[nid]) > 6 else 0
    return LANE_X[lane] + dx, _y(row), shape


def _wrap(s: str, n: int):
    """Pecah teks menjadi baris pendek untuk SVG."""
    out, cur = [], ""
    for w in s.split():
        if cur and len(cur) + 1 + len(w) > n:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return out + ([cur] if cur else [])


def _edge(a, b, kind, label):
    ax, ay, sa = _pos(a)
    bx, by, sb = _pos(b)
    wa, ha = SIZE[sa]
    wb, hb = SIZE[sb]
    if kind == "alur" and NODES[a][0] == NODES[b][0]:
        if sa == "diamond":                      # dari titik bawah belah ketupat ke kiri/kanan bawah
            d = f"M{ax},{ay + ha / 2} L{bx},{by - hb / 2 - 2}"
            lx, ly = (ax + bx) / 2 + (-14 if bx < ax else 14), (ay + ha / 2 + by - hb / 2) / 2
        else:
            d = f"M{ax},{ay + ha / 2} L{bx},{by - hb / 2 - 2}"
            lx, ly = ax + 10, (ay + by) / 2
    elif a == "B10":                             # "ada tanda" → kesimpulan: lewat bawah
        yb = ay + ha / 2 + 22
        d = f"M{ax},{ay + ha / 2} L{ax},{yb} L{bx},{yb} L{bx},{by + hb / 2 + 2}"
        lx, ly = 0, 0
    elif b == "C5":                              # "tidak ada tanda" → kesimpulan
        d = f"M{ax + wa / 2},{ay} L{bx - wb / 2 - 2},{by}"
        lx, ly = 0, 0
    else:                                        # antarjalur: siku tiga ruas
        x1, x2 = ax + wa / 2, bx - wb / 2 - 2
        xm = (x1 + x2) / 2
        d = f"M{x1},{ay} L{xm},{ay} L{xm},{by} L{x2},{by}"
        lx, ly = xm, min(ay, by) - 6
    col = {"alur": "#5b6273", "pakai": "#2563a8", "baca": "#2b7a76"}[kind]
    cls = "e alur" if kind == "alur" else "e sisi"
    t = (f'<text x="{lx}" y="{ly}" class="el" text-anchor="middle" fill="{col}">{html.escape(label)}</text>' if label else "")
    return (f'<path d="{d}" class="{cls}" data-a="{a}" data-b="{b}" stroke="{col}" marker-end="url(#ekgf-{kind})"/>' + t)


def _node(nid):
    lane, row, shape, title, sub = NODES[nid][:5]
    x, y, _ = _pos(nid)
    w, h = SIZE[shape]
    col, bg = LANE[lane][2], LANE[lane][3]
    fill = "#fff"
    if nid == "B10":
        fill, col = "#fff4d6", "#a86400"
    if nid == "B11":
        fill, col = "#e3f4e6", "#2e7d4f"
    if shape == "rect":
        sh = f'<rect x="{x - w / 2}" y="{y - h / 2}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{col}"/>'
    elif shape == "input":
        k = 14
        sh = (f'<polygon points="{x - w / 2 + k},{y - h / 2} {x + w / 2},{y - h / 2} {x + w / 2 - k},{y + h / 2} '
              f'{x - w / 2},{y + h / 2}" fill="{fill}" stroke="{col}"/>')
    elif shape == "oval":
        sh = f'<rect x="{x - w / 2}" y="{y - h / 2}" width="{w}" height="{h}" rx="{h / 2}" fill="{fill}" stroke="{col}"/>'
    else:
        sh = (f'<polygon points="{x},{y - h / 2} {x + w / 2},{y} {x},{y + h / 2} {x - w / 2},{y}" '
              f'fill="#fff" stroke="{col}"/>')
    if shape == "diamond":
        lines = [f'<text x="{x}" y="{y - 8}" class="nt" text-anchor="middle">{html.escape(title)}</text>']
        for k, s in enumerate(_wrap(sub, 26)):
            lines.append(f'<text x="{x}" y="{y + 10 + 13 * k}" class="ns" text-anchor="middle">{html.escape(s)}</text>')
        badge = ""
    else:
        lines = [f'<text x="{x}" y="{y - 3}" class="nt" text-anchor="middle">{html.escape(title)}</text>',
                 f'<text x="{x}" y="{y + 14}" class="ns" text-anchor="middle">{html.escape(sub)}</text>']
        bx = x - w / 2
        badge = (f'<circle cx="{bx}" cy="{y - h / 2}" r="12" fill="{col}"/>'
                 f'<text x="{bx}" y="{y - h / 2 + 4}" class="nb" text-anchor="middle">{nid}</text>') if shape != "oval" else ""
    return f'<g class="n" id="ekgf-{nid}" data-id="{nid}" style="--c:{col}">{sh}{"".join(lines)}{badge}</g>'


def flow_height() -> int:
    """Tinggi gambar (satuan viewBox) ditambah bilah tombol; dipakai sebagai tinggi iframe."""
    return int(_y(max(r for _, r, *_ in NODES.values())) + 80) + 46


def flow_html() -> str:
    """Dokumen HTML lengkap untuk streamlit.components.v1.html (iframe, agar SVG dan skrip tidak disaring)."""
    rows = max(r for _, r, *_ in NODES.values())
    H = int(_y(rows) + 80)
    parts = []
    for k, (name, who, col, bg) in LANE.items():
        x = LANE_X[k]
        parts.append(f'<rect x="{x - 180}" y="8" width="360" height="{H - 16}" rx="16" fill="{bg}"/>'
                     f'<rect x="{x - 170}" y="18" width="340" height="50" rx="10" fill="{col}"/>'
                     f'<text x="{x}" y="40" class="lh" text-anchor="middle">{k} · {name}</text>'
                     f'<text x="{x}" y="58" class="lw" text-anchor="middle">{who}</text>')
    defs = "".join(f'<marker id="ekgf-{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
                   f'<path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
                   for k, c in (("alur", "#5b6273"), ("pakai", "#2563a8"), ("baca", "#2b7a76")))
    edges = "".join(_edge(*e) for e in EDGES)
    nodes = "".join(_node(n) for n in NODES)
    info = {n: {"t": f"{n} · {v[3]}", "s": v[4], "d": v[5], "lane": v[0], "c": LANE[v[0]][2]} for n, v in NODES.items()}
    order = list(NODES)
    svg = (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Diagram alur proyek"><defs>{defs}</defs>'
           f'{"".join(parts)}{edges}{nodes}</svg>')
    return f"""
<style>
html,body {{margin:0;background:transparent;overflow:hidden}}
#ekgf {{position:relative;font-family:"Source Sans Pro","Segoe UI",sans-serif}}
#ekgf svg {{display:block;margin:0 auto}}
#ekgf .lh {{fill:#fff;font-weight:700;font-size:17px}} #ekgf .lw {{fill:#fff;opacity:.85;font-size:12px}}
#ekgf .nt {{font-weight:700;font-size:13.5px;fill:#1b2130;pointer-events:none}}
#ekgf .ns {{font-size:11.5px;fill:#4b5366;pointer-events:none}}
#ekgf .nb {{font-size:10px;font-weight:700;fill:#fff;pointer-events:none}}
#ekgf .el {{font-size:11px;font-weight:600}}
#ekgf .n {{cursor:pointer}} #ekgf .n rect,#ekgf .n polygon {{stroke-width:1.6;transition:all .2s}}
#ekgf .n:hover rect,#ekgf .n:hover polygon,#ekgf .n.on rect,#ekgf .n.on polygon {{stroke-width:3;filter:drop-shadow(0 3px 6px rgba(0,0,0,.18))}}
#ekgf .n.on rect,#ekgf .n.on polygon {{fill:#fffbe6}}
#ekgf .e {{fill:none;stroke-width:1.8}}
#ekgf .e.alur {{stroke-dasharray:7 5;animation:ekgfd 1.2s linear infinite}}
#ekgf .e.sisi {{stroke-dasharray:3 4;opacity:.75}}
@keyframes ekgfd {{to {{stroke-dashoffset:-24}}}}
#ekgf .bar {{display:flex;gap:.5rem;align-items:center;flex-wrap:wrap;margin-bottom:.4rem;font-size:.85rem;color:#4b5366}}
#ekgf button {{font:inherit;border:1px solid #dcc9cd;background:#fff;border-radius:8px;padding:4px 12px;cursor:pointer;color:#1b2130}}
#ekgf button:hover {{border-color:#b3243f;color:#b3243f}}
#ekgf .lg {{display:inline-flex;align-items:center;gap:4px;margin-left:8px}}
#ekgf .lg i {{display:inline-block;width:22px;border-top:2px dashed;}}
#ekgf .card {{position:absolute;width:300px;background:#fff;border:2px solid var(--c);border-radius:12px;padding:.6rem .8rem;
  box-shadow:0 8px 24px rgba(0,0,0,.16);font-size:.88rem;line-height:1.45;color:#1b2130;display:none;z-index:5;
  max-height:calc(100vh - 16px);overflow:auto;box-sizing:border-box}}
#ekgf .card b.t {{display:block;color:var(--c);font-size:.98rem}} #ekgf .card small {{color:#4b5366}}
#ekgf .card .x {{position:absolute;right:6px;top:2px;border:0;padding:0 6px;font-size:1.1rem;color:#868c9c}}
</style>
<div id="ekgf">
  <div class="bar"><button id="ekgf-play">▶ Putar alur</button>
    <span>Klik kotak mana saja untuk penjelasan.</span>
    <span class="lg"><i style="border-color:#5b6273"></i>urutan</span>
    <span class="lg"><i style="border-color:#2563a8"></i>hasil pembuatan dipakai</span>
    <span class="lg"><i style="border-color:#2b7a76"></i>hasil dibaca pengguna</span></div>
  <div id="ekgf-svg"></div>
  <div class="card" id="ekgf-card"><button class="x" id="ekgf-x">×</button><div id="ekgf-isi"></div></div>
</div>
<script>
(function() {{
  const INFO = {json.dumps(info, ensure_ascii=False)}, ORDER = {json.dumps(order)};
  document.getElementById('ekgf-svg').innerHTML = {json.dumps(svg, ensure_ascii=False)};
  // Gambar diperkecil agar SELURUHNYA muat di dalam bingkai (lebar dan tinggi), apa pun ukuran layar dan zoom browser.
  const svgEl = document.querySelector('#ekgf-svg svg');
  function fit() {{
    const bar = document.querySelector('#ekgf .bar').offsetHeight + 8;
    let fe = null;
    try {{ fe = window.frameElement; }} catch (e) {{ fe = null; }}
    let s;
    if (fe) {{
      // Bingkai bisa diatur dari sini: gambar mengikuti lebar, lalu tinggi bingkai disesuaikan dengan gambar.
      s = Math.min(window.innerWidth / {W}, 1.15);
      const hh = Math.ceil(bar + {H} * s + 6) + 'px';
      fe.style.height = hh;
      fe.setAttribute('height', parseInt(hh));
      if (fe.parentElement) {{ fe.parentElement.style.height = hh; fe.parentElement.style.minHeight = hh; }}
    }} else {{
      s = Math.min(window.innerWidth / {W}, (window.innerHeight - bar) / {H});
    }}
    svgEl.style.width = ({W} * s) + 'px'; svgEl.style.height = ({H} * s) + 'px';
  }}
  fit(); window.addEventListener('resize', fit);
  setInterval(fit, 1000);   // Streamlit kadang mengembalikan tinggi bingkai; ukur ulang tiap detik
  const root = document.getElementById('ekgf'), card = document.getElementById('ekgf-card'), isi = document.getElementById('ekgf-isi');
  let timer = null, k = 0;
  function show(id) {{
    root.querySelectorAll('.n').forEach(g => g.classList.toggle('on', g.dataset.id === id));
    const g = document.getElementById('ekgf-' + id), r = g.getBoundingClientRect(), R = root.getBoundingClientRect(), f = INFO[id];
    card.style.setProperty('--c', f.c);
    isi.innerHTML = '<b class="t">' + f.t + '</b><small>' + f.s + '</small><div style="margin-top:.35rem">' + f.d + '</div>';
    card.style.display = 'block';
    const cw = card.offsetWidth;
    let x = f.lane === 'C' ? r.left - R.left - cw - 10 : r.right - R.left + 10;
    if (x + cw > R.width) x = R.width - cw - 4;
    if (x < 0) x = 4;
    card.style.left = x + 'px';
    // Kartu selalu utuh di dalam bingkai: bila terlalu ke bawah, digeser naik.
    const top = Math.min(r.top - R.top - 10, window.innerHeight - R.top - card.offsetHeight - 8);
    card.style.top = Math.max(0, top) + 'px';
  }}
  function hide() {{ card.style.display = 'none'; root.querySelectorAll('.n').forEach(g => g.classList.remove('on')); }}
  function stop() {{ clearInterval(timer); timer = null; document.getElementById('ekgf-play').textContent = '▶ Putar alur'; }}
  root.querySelectorAll('.n').forEach(g => g.addEventListener('click', e => {{ stop(); show(g.dataset.id); e.stopPropagation(); }}));
  document.getElementById('ekgf-x').onclick = e => {{ hide(); e.stopPropagation(); }};
  document.getElementById('ekgf-play').onclick = () => {{
    if (timer) {{ stop(); return; }}
    document.getElementById('ekgf-play').textContent = '❚❚ Berhenti';
    k = 0; show(ORDER[k]);
    timer = setInterval(() => {{ k += 1; if (k >= ORDER.length) {{ stop(); hide(); return; }} show(ORDER[k]); }}, 2600);
  }};
}})();
</script>"""


def flow_list():
    """Isi diagram sebagai daftar (judul, keterangan, penjelasan) per jalur, untuk layar kecil."""
    out = []
    for k, (name, who, *_ ) in LANE.items():
        out.append((k, name, who, [(n, v[3], v[4], v[5]) for n, v in NODES.items() if v[0] == k]))
    return out
