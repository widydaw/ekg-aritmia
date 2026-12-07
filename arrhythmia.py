"""Deteksi aritmia berbasis aturan (tanpa machine learning): interval RR + kemiripan bentuk QRS.

Ambang CORR_MIN, EARLY, POST_MIN, dan IRREG_THR disetel hanya pada 22 rekaman DS1 MIT-BIH.
Hanya untuk pembelajaran, bukan diagnosis medis.
"""
from __future__ import annotations

import numpy as np

WINDOW = 30             # interval RR per potongan keteraturan
HALF = 8                # RR lokal = median 8 RR sebelum s.d. 8 sesudah
CORR_MIN = 0.90         # korelasi QRS dengan detak khas di bawah ini → bentuk berbeda
EARLY = 0.88            # RR < 88% RR lokal → datang lebih awal
POST_MIN = 1.2          # RR sesudah > 1,2 × RR sebelum → ada jeda
IRREG_THR = 0.09        # median |ΔRR| / median RR di atas ini → potongan tidak teratur
AF_FRAC, PERIOD_FRAC = 0.5, 0.2
PREMATURE_PCT = 1.0
BRADY, TACHY = 60, 100


def qrs_similarity(clean, peaks, fs: float) -> np.ndarray:
    """Korelasi QRS (−50 s.d. +100 ms) tiap detak dengan detak khas (median seluruh detak)."""
    x, peaks = np.asarray(clean, float), np.asarray(peaks, int)
    idx = peaks[:, None] + np.arange(-int(round(0.2 * fs)), int(round(0.4 * fs)))[None, :]
    seg = x[np.clip(idx, 0, len(x) - 1)]
    tmpl = np.median(seg - np.median(seg, axis=1, keepdims=True), axis=0)
    q = slice(int(round(0.2 * fs)) - int(round(0.05 * fs)), int(round(0.2 * fs)) + int(round(0.1 * fs)))
    a = seg[:, q] - seg[:, q].mean(axis=1, keepdims=True)
    b = tmpl[q] - tmpl[q].mean()
    return (a @ b) / (np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum()) + 1e-12)


def detect(clean, peaks, fs: float) -> dict:
    """Kembalikan tanda tiap detak, keteraturan tiap potongan, dan kesimpulan."""
    peaks = np.asarray(peaks, int)
    n = len(peaks)
    if n < 3:
        raise ValueError("Perlu minimal 3 detak.")
    rr = np.diff(peaks) / fs
    local = np.array([np.median(rr[max(0, i - HALF):i + HALF + 1]) for i in range(len(rr))])
    shape = qrs_similarity(clean, peaks, fs) < CORR_MIN
    early = np.zeros(n, bool)
    # Detak ke-i (bukan yang pertama/terakhir) punya RR sebelum rr[i-1] dan RR sesudah rr[i].
    early[1:-1] = (rr[:-1] < EARLY * local[:-1]) & (rr[1:] > POST_MIN * rr[:-1])

    ok = ~(shape[:-1] | shape[1:])  # RR di sekitar detak berbentuk lain tidak dipakai menilai keteraturan
    size = WINDOW if len(rr) >= WINDOW else len(rr)
    windows = []
    n_total = len(rr) // size
    for w in range(n_total):
        s, o = rr[w * size:(w + 1) * size], ok[w * size:(w + 1) * size]
        d = np.abs(np.diff(s))[o[1:] & o[:-1]]
        if len(d) < 10:
            continue
        v = float(np.median(d) / np.median(s[o]))
        bad = v > IRREG_THR
        windows.append({"t0": peaks[w * size] / fs, "t1": peaks[(w + 1) * size] / fs, "value": v, "irregular": bad})
        if bad:  # pada irama acak, "datang lebih awal" tidak bermakna
            early[w * size:(w + 1) * size] = False

    premature = shape | early
    hr = float(60 / rr.mean())
    frac = float(np.mean([w["irregular"] for w in windows])) if windows else None
    pct = 100 * premature.sum() / n
    signs = []
    if hr < BRADY:
        signs.append("bradikardia")
    elif hr > TACHY:
        signs.append("takikardia")
    if pct >= PREMATURE_PCT:
        signs.append("dugaan detak prematur")
    if frac is not None and frac >= AF_FRAC:
        signs.append("irama sangat tidak teratur (curiga fibrilasi atrium)")
    elif frac is not None and frac >= PERIOD_FRAC:
        signs.append("periode irama tidak teratur")
    kind = np.where(shape, "bentuk", np.where(early, "awal", "biasa"))
    return {"n": n, "rr": rr, "hr": hr, "kind": kind, "premature": premature, "n_early": int((early & ~shape).sum()),
            "n_shape": int(shape.sum()), "premature_pct": float(pct), "windows": windows, "n_windows": n_total, "irregular_frac": frac,
            "signs": signs}
