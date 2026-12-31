"""Gelände für den Wind auf dem 50-m-Raster (LV95): Schutz je Windrichtung, Kuppe oder Mulde.

  Sx(d, L)   grösster Höhenwinkel (Grad) gegen den Wind bis L Meter (Winstral): > 0 geschützt, < 0 frei
  TPI(r)     Höhe über dem Mittel im Umkreis r (m): > 0 Kuppe / Grat, < 0 Mulde / Tal
Punkte (Stationen, Meldungen) und ganze Raster rechnen dasselbe. Richtung d = woher der Wind kommt.
"""
from __future__ import annotations

import numpy as np

X0, Y1, RES = 2480000.0, 1300000.0, 50.0      # linke obere Ecke des Schweizer Rasters
SX_L = (100, 200, 300, 500, 1000, 2000)
TPI_R = (150, 300, 600, 1200, 2500)


def punkte_lv95(lon, lat):
    from pyproj import Transformer
    e, n = Transformer.from_crs(4326, 2056, always_xy=True).transform(np.asarray(lon, float), np.asarray(lat, float))
    return np.asarray(e, float), np.asarray(n, float)


def bilinear(Z, e, n):
    """Höhe an (e, n); ausserhalb NaN. Pixelmitte liegt bei (X0 + (c + .5)·RES, Y1 − (r + .5)·RES)."""
    c, r = (np.asarray(e, float) - X0) / RES - 0.5, (Y1 - np.asarray(n, float)) / RES - 0.5
    c0, r0 = np.floor(c).astype(int), np.floor(r).astype(int)
    fc, fr = c - c0, r - r0
    ok = (c0 >= 0) & (r0 >= 0) & (c0 < Z.shape[1] - 1) & (r0 < Z.shape[0] - 1)
    c0, r0 = np.clip(c0, 0, Z.shape[1] - 2), np.clip(r0, 0, Z.shape[0] - 2)
    v = (Z[r0, c0] * (1 - fc) * (1 - fr) + Z[r0, c0 + 1] * fc * (1 - fr)
         + Z[r0 + 1, c0] * (1 - fc) * fr + Z[r0 + 1, c0 + 1] * fc * fr)
    return np.where(ok, v, np.nan)


def sx_punkte(Z, e, n, z0=None, laengen=SX_L, n_dir=36, streu=(-10, 0, 10)):
    """{L: (Punkte, n_dir)} Sx in Grad. z0: Höhe des Fühlers (sonst Raster + 0)."""
    e, n = np.asarray(e, float), np.asarray(n, float)
    z0 = bilinear(Z, e, n) if z0 is None else np.asarray(z0, float)
    D = np.arange(RES, max(laengen) + 1, RES)
    out = {L: np.zeros((len(e), n_dir), np.float32) for L in laengen}
    for k in range(n_dir):
        acc = {L: 0.0 for L in laengen}
        for s in streu:
            a = np.radians(k * 360.0 / n_dir + s)
            zz = bilinear(Z, e[:, None] + D * np.sin(a), n[:, None] + D * np.cos(a))
            w = np.degrees(np.arctan2(zz - z0[:, None], D))
            for L in laengen:
                acc[L] = acc[L] + np.nanmax(w[:, D <= L], axis=1)
        for L in laengen:
            out[L][:, k] = acc[L] / len(streu)
    return out


def scheibe(Z, r):
    """Mittel im Quadrat mit Halbseite r (m), schnell über Summenfeld; Rand gespiegelt."""
    k = max(1, int(round(r / RES)))
    P = np.pad(Z.astype(np.float64), k, mode="edge")
    S = np.cumsum(np.cumsum(np.pad(P, ((1, 0), (1, 0))), axis=0), axis=1)
    w = 2 * k + 1
    return ((S[w:, w:] - S[:-w, w:] - S[w:, :-w] + S[:-w, :-w]) / (w * w)).astype(np.float32)


def tpi(Z, radien=TPI_R):
    return {r: Z - scheibe(Z, r) for r in radien}


def neigung(Z):
    """(Neigung Grad, Exposition Grad ab Nord, wohin der Hang schaut)."""
    gy, gx = np.gradient(Z.astype(np.float32), RES)
    gy = -gy                                        # Zeilen laufen nach Süden
    return np.degrees(np.arctan(np.hypot(gx, gy))), (np.degrees(np.arctan2(-gx, -gy)) + 360.0) % 360.0


def versatz(d_grad, dist):
    """Ganze Zellen (Zeile, Spalte) von einem Punkt aus gegen den Wind (Richtung d_grad, dist Meter)."""
    a = np.radians(d_grad)
    return int(round(-dist / RES * np.cos(a))), int(round(dist / RES * np.sin(a)))


def schieben(A, dr, dc):
    """B[r, c] = A[r + dr, c + dc]; ausserhalb NaN."""
    B = np.full_like(A, np.nan)
    ny, nx = A.shape
    r0, r1, c0, c1 = max(0, -dr), min(ny, ny - dr), max(0, -dc), min(nx, nx - dc)
    B[r0:r1, c0:c1] = A[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
    return B


def sx_raster(Z, d_grad, laenge=300, streu=(-15, 0, 15)):
    """Sx auf dem ganzen Raster für eine Windrichtung (Grad)."""
    acc = 0.0
    for s in streu:
        best = np.full(Z.shape, -90.0, np.float32)
        gesehen = set()
        for dist in np.arange(RES, laenge + 1, RES):
            v = versatz(d_grad + s, dist)
            if v in gesehen or v == (0, 0):
                continue
            gesehen.add(v)
            w = np.degrees(np.arctan((schieben(Z, *v) - Z) / (RES * np.hypot(*v))))
            best = np.fmax(best, w)
        acc = acc + best
    return acc / len(streu)
