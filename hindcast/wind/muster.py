"""Feste 50-m-Karte «Fang»: Was macht die Geländeform an einem Fleck mit verfrachtetem Schnee?

  fang   cm Gewinn (+) oder Verlust (-) je cm loser Schnee, den der Wind am freien Grat der Gegend bewegt.
         Kuppe um -1 (alles weg), ebener Hang um 0, Mulde und Rinne bis über +1 (sammelt aus der Umgebung).

Gelernt an gemessenen Schneehöhen: 10 Winter Flugzeugkarten bei Davos (0.5 m, gemittelt auf 50 m), nach Abzug von
Höhe, Lage, Neigung, Sonne (Nord-Süd) und Lee, geteilt durch den im Winter bewegten Schnee. Erklärt wird das Muster
nur aus der Geländeform (24 Werte aus swissALTI3D, ohne Himmelsrichtung). Die Himmelsrichtung kommt mit dem Wind des
Tages dazu: Lee und Luv am Hang (engine.netto).

Nicht enthalten: Hänge über 30 Grad halten auch ohne Wind weniger Schnee (Rutsche, Lawinen; Kurve in muster_ziel.npz).

Die Karte hängt nicht vom Wetter ab: einmal bauen (muster_bauen.py), danach nur noch lesen.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import gelaende as G

KARTE = Path(__file__).resolve().parent / "muster_50m.png"
SCHRITT, NULLPUNKT = 0.1, 20                       # Wert = (Zahl - 20) * 0.1; Zahl 0 = keine Karte (unter 1300 m)
RAND = 2000.0                                      # m, so weit reicht ein Fenster über seinen Kern hinaus

BAENDER_10 = ((20, 50), (50, 100), (100, 200), (200, 400))        # Wellenlängen in m, aus dem 10-m-Gelände
BAENDER_50 = ((400, 800), (800, 2000), (2000, 8000))              # aus dem 50-m-Gelände der ganzen Schweiz
WINKEL = {100: (20, 40, 60, 80, 100), 300: (120, 160, 200, 250, 300), 1000: (400, 550, 750, 1000)}
GLATT = (0, 100, 300, 1000)
TAN30 = float(np.tan(np.radians(30.0)))


def block(a, k):
    """Mittel über k x k Zellen."""
    return a.reshape(a.shape[0] // k, k, a.shape[1] // k, k).mean((1, 3))


def wellen(z, res, baender, rand=RAND):
    """{Band: Feld} Kuppe (+) oder Mulde (-) je Wellenlänge, ohne Richtung: Mittel von feld.stroemung über alle Achsen."""
    import scipy.fft as F
    ny, nx = z.shape
    r = max(1, min(int(rand / res), ny // 4, nx // 4))
    t = lambda n: np.minimum(1.0, np.minimum(np.arange(n), np.arange(n)[::-1]) / r).astype(np.float32)
    H = F.rfft2((z - z.mean()).astype(np.float32) * t(ny)[:, None] * t(nx)[None, :], workers=-1)
    k = np.hypot(2 * np.pi * F.fftfreq(ny, res)[:, None], 2 * np.pi * F.rfftfreq(nx, res)[None, :]).astype(np.float32)
    tief = lambda laenge: np.exp(-1.4 * (k * laenge / (2 * np.pi)) ** 2)
    return {f"b_{a}": F.irfft2(H * (tief(a) - tief(b)) * k / 2, s=z.shape, workers=-1).astype(np.float32) for a, b in baender}


def _winkel(z20, weiten):
    """(8, ny, nx) grösster Winkel nach oben (Grad) in acht Richtungen über die Entfernungen weiten (m)."""
    from scipy.ndimage import shift
    out = np.full((8, *z20.shape), -90.0, np.float32)
    for i in range(8):
        s, c = np.sin(i * np.pi / 4), np.cos(i * np.pi / 4)
        for d in weiten:
            w = shift(z20, (c * d / 20.0, -s * d / 20.0), order=1, mode="nearest", prefilter=False)
            np.maximum(out[i], np.degrees(np.arctan((w - z20) / d)), out=out[i])
    return out


def formwerte(z10, breit):
    """Die 24 Formwerte je 50-m-Zelle. z10: Gelände 10 m (Seiten durch 100 m teilbar); breit: wellen(...) der BAENDER_50
    für dieselben Zellen."""
    from scipy.ndimage import gaussian_filter, uniform_filter, zoom
    z50 = block(z10, 5)
    X = {n: block(v, 5) for n, v in wellen(z10, 10.0, BAENDER_10).items()} | dict(breit)
    gy, gx = np.gradient(z10, 10.0)
    s = np.hypot(gx, gy)
    X["steil40"], X["steil50"] = (block((s > np.tan(np.radians(g))).astype(np.float32), 5) for g in (40, 50))
    X["streu"] = np.sqrt(np.maximum(block(gx ** 2 + gy ** 2, 5) - block(gx, 5) ** 2 - block(gy, 5) ** 2, 0))
    X["tiefer"] = block(z10 - uniform_filter(z10, 11), 5)
    for m in GLATT:
        gy, gx = np.gradient(gaussian_filter(z50, m / 75.0) if m else z50, 50.0)
        X[f"hang_{m}"] = np.hypot(gx, gy) / TAN30
    z20 = block(z10, 2)
    for m, weiten in WINKEL.items():
        w = _winkel(z20, weiten)
        for n, v in (("max", w.max(0)), ("min", w.min(0)), ("mit", w.mean(0))):
            X[f"w{m}_{n}"] = zoom(v, z50.shape[0] / z20.shape[0], order=1, mode="nearest", grid_mode=True)
    return {k: v.astype(np.float32) for k, v in X.items()}


def modell():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200,
                                         l2_regularization=5.0, random_state=0)


def aus_exposition(E):
    """Ersatz ohne genaues Gelände (Ausland, unter 1300 m): mittlerer Fang je Exposition (feld.stroemung, Mittel der
    vier Achsen), an denselben Schneehöhen gemessen."""
    return np.interp(np.asarray(E, float), [-0.50, -0.34, -0.24, -0.14, -0.05, 0.05, 0.14, 0.26, 0.42, 0.58, 0.77],
                     [1.09, 0.85, 0.55, 0.29, 0.07, -0.10, -0.24, -0.43, -0.64, -0.82, -1.02])


def schreiben(fang, pfad=KARTE):
    """Karte als 8-Bit-PNG; NaN wird 0."""
    from PIL import Image
    z = np.where(np.isfinite(fang), np.clip(np.round(np.nan_to_num(fang) / SCHRITT) + NULLPUNKT, 1, 60), 0).astype(np.uint8)
    Image.fromarray(z).save(pfad, optimize=True)
    return z


def lesen(pfad=KARTE):
    """(4600, 7200) Fang auf dem Schweizer 50-m-Raster (gelaende.X0, Y1), NaN = keine Karte."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    z = np.asarray(Image.open(pfad))
    return np.where(z > 0, (z.astype(np.float32) - NULLPUNKT) * SCHRITT, np.nan).astype(np.float32)


def am_ort(fang, e, n):
    """Fang der 50-m-Zelle, in der (e, n) liegt."""
    r, c = np.floor((G.Y1 - np.asarray(n, float)) / G.RES).astype(int), np.floor((np.asarray(e, float) - G.X0) / G.RES).astype(int)
    ok = (r >= 0) & (c >= 0) & (r < fang.shape[0]) & (c < fang.shape[1])
    return np.where(ok, fang[r.clip(0, fang.shape[0] - 1), c.clip(0, fang.shape[1] - 1)], np.nan)
