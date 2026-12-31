"""Windfeld aus Bergstationen und Gelände: wie stark verfrachtet der Wind an einem 50-m-Fleck?

  1. stroemung(Z)      Wie stark beschleunigt das Gelände den Wind? Vier Achsen (N-S, NO-SW, O-W, SO-NW),
                       lineare Umströmung (Jackson & Hunt). > 0 Kuppe/Grat quer zum Wind, < 0 Mulde.
                       Gebraucht wird das Mittel der vier Achsen, eine einzige feste Karte E: an Stationen, am
                       Ausapern und an Schneehöhen ist sie so gut oder besser als E in Windrichtung.
  2. exposition()      E für eine bestimmte Windrichtung (zum Vergleichen).
                       Freie Gratstation im Mittel E0 = 0.71, Schneefeld 0.
  3. transport()       q = max(u - 5 m/s, 0)³ jeder Station, auf Gelände und Höhe des Zielorts umgerechnet,
                       dann nach Abstand gemittelt. Mittel von q, nicht von u: Böen am Grat zählen mit.
  4. richtung()        Woher der verfrachtende Wind kommt (mit q gewichtet).
  5. antrieb_icon()    Dasselbe q für Stunden ohne Messung (Vorhersage), aus dem Höhenwind des Wettermodells.

Alle Zahlen sind an IMIS und SwissMetNet geeicht (Winter 2020/21 bis 2025/26, Prüfstation jeweils weggelassen,
siehe ergebnisse.md).
"""
from __future__ import annotations

import numpy as np

U_SCHWELLE = 5.0                                   # m/s, Stundenmittel am Fühler: ab hier bewegt sich Schnee
BAENDER = {"fein": (100, 600), "mittel": (600, 2500), "gross": (2500, 12000)}      # Wellenlängen in m
GEWICHT = {"fein": 1.2, "mittel": 0.4, "gross": 0.1}
ACHSEN = (0, 45, 90, 135)
E0 = 0.71                                          # Median der Exposition freier Gratstationen
KZ = 0.9                                           # Zunahme von ln q je km Höhe
L_KM, H_M = 10.0, 600.0                            # Reichweite der Nachbarn: Abstand und Höhenunterschied
FAKTOR_MAX = 8.0                                   # eine einzelne Station wird höchstens so stark hochgerechnet
HOEHENWIND = 1.0                                   # freier Grat gegen Höhenwind auf gleicher Höhe (die App nimmt 0.6)


def _tief(k, laenge):
    return np.exp(-1.4 * (k * laenge / (2 * np.pi)) ** 2)


def stroemung(Z, res=50.0, achsen=ACHSEN, rand=100, workers=None):
    """(4, ny, nx) Exposition E je Windachse. rand: Zellen, über die das Gelände am Rand auf das Mittel ausläuft."""
    import scipy.fft as F
    Z = np.asarray(Z, np.float32)
    ny, nx = Z.shape
    h = np.where(np.isfinite(Z), Z, np.nanmean(Z))
    h = h - h.mean()
    if rand:
        r = max(1, min(rand, ny // 4, nx // 4))
        t = lambda n: np.minimum(1.0, np.minimum(np.arange(n), np.arange(n)[::-1]) / r)
        h = h * (t(ny)[:, None] * t(nx)[None, :]).astype(np.float32)
    H = F.rfft2(h.astype(np.float32), workers=workers)
    ky = 2 * np.pi * F.fftfreq(ny, res)[:, None]
    kx = 2 * np.pi * F.rfftfreq(nx, res)[None, :]
    k = np.hypot(kx, ky)
    k[0, 0] = 1.0
    band = sum(GEWICHT[b] * (_tief(k, a) - _tief(k, c)) for b, (a, c) in BAENDER.items())
    out = np.empty((len(achsen), ny, nx), np.float32)
    for i, d in enumerate(achsen):
        p = np.radians(d)
        kd = kx * np.sin(p) - ky * np.cos(p)       # Zeilen laufen nach Süden
        out[i] = F.irfft2(H * band * kd ** 2 / k, s=(ny, nx), workers=workers)
    return out


def exposition(Eachse, richtung):
    """E für die Windrichtung (Grad, woher). Eachse: (4, ...); richtung: Zahl oder Feld wie Eachse[0]."""
    a = (np.asarray(richtung, float) % 180.0) / 45.0
    i = np.floor(a).astype(int) % 4
    f = a - np.floor(a)
    if np.ndim(richtung) == 0:
        return Eachse[int(i)] * (1 - float(f)) + Eachse[(int(i) + 1) % 4] * float(f)
    ix = np.indices(i.shape)
    return Eachse[(i, *ix)] * (1 - f) + Eachse[((i + 1) % 4, *ix)] * f


def antrieb(u):
    """q = max(u - 5, 0)³ in m³/s³; fehlender Wind bleibt NaN."""
    return np.maximum(np.asarray(u, np.float32) - U_SCHWELLE, 0.0) ** 3


def antrieb_icon(u10, u_frei):
    """q am freien Grat aus dem Wettermodell. u10: Wind auf 10 m am Wetterpunkt; u_frei: Höhenwind auf Grathöhe,
    zwischen 850, 700 und 500 hPa interpoliert (variant_a/wind.py free_air)."""
    return antrieb(np.fmax(np.asarray(u10, float), HOEHENWIND * np.asarray(u_frei, float)))


def gewichte(e, n, z, st_e, st_n, st_z, frei=None, l_km=L_KM, h_m=H_M):
    """(Orte, Stationen) Gewicht der Nachbarn nach Abstand und Höhenunterschied; frei: nur diese Stationen."""
    e, n, z = (np.atleast_1d(np.asarray(v, float)) for v in (e, n, z))
    d = np.hypot(e[:, None] - np.asarray(st_e, float), n[:, None] - np.asarray(st_n, float)) / 1000.0
    w = np.exp(-d / l_km) * np.exp(-((z[:, None] - np.asarray(st_z, float)) / h_m) ** 2)
    return w if frei is None else w * np.asarray(frei, float)


def transport(q, w, st_E, st_z, z, E=E0):
    """(Orte, Zeit) q am Ort mit Exposition E. q: (Stationen, Zeit), NaN = keine Messung.

    Jede Station wird zuerst auf Exposition und Höhe des Orts umgerechnet, dann gemittelt.
    Voreinstellung E = E0: «Transport am freien Grat», der Wert, den die App je Wetterpunkt braucht."""
    z = np.atleast_1d(np.asarray(z, float))
    E = np.broadcast_to(np.asarray(E, float), z.shape)
    ok = np.isfinite(q)
    qq = np.where(ok, q, 0.0)
    f = np.exp(E[:, None] - np.asarray(st_E, float) + KZ * (z[:, None] - np.asarray(st_z, float)) / 1000.0)
    f = np.minimum(f, FAKTOR_MAX)
    nenner = w @ ok.astype(np.float64)
    return np.where(nenner > 1e-6, ((w * f) @ qq) / np.maximum(nenner, 1e-12), np.nan)


def am_ort(q_grat, E, dz=0.0):
    """Vom freien Grat (E0) auf einen Fleck mit Exposition E, dz Meter höher als der Bezug."""
    return q_grat * np.exp(np.asarray(E, float) - E0 + KZ * np.asarray(dz, float) / 1000.0)


def richtung(q, dw, w):
    """(Orte, Zeit) Richtung (Grad, woher) des verfrachtenden Winds und wie einheitlich er ist (0..1)."""
    ok = np.isfinite(q) & np.isfinite(dw)
    r = np.radians(np.where(ok, dw, 0.0))
    g = np.where(ok, np.where(ok, q, 0.0) + 1.0, 0.0)      # + 1: auch ohne Verfrachtung eine Richtung
    x, y, s = w @ (g * np.sin(r)), w @ (g * np.cos(r)), w @ g
    return np.degrees(np.arctan2(x, y)) % 360.0, np.hypot(x, y) / np.maximum(s, 1e-12)
