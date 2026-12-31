"""Strahlung, die am einzelnen Fleck wirklich ankommt (50-m-Raster oder Punkte).

Kette:  Sonne  ->  Horizont (Schatten der Berge)  ->  Himmelsanteil  ->  klarer Himmel  ->  Bewölkung
        ->  auf den Hang: direkt + diffus + vom Schnee gegenüber zurückgeworfen

Winkel in Grad, Azimut ab Nord im Uhrzeigersinn, Exposition = wohin der Hang schaut. Zeiten UTC.
Raster: Zeile 0 = Norden, quadratische Zellen.
"""
from __future__ import annotations

import math

import numpy as np

SOLARKONST = 1361.0
R_ERDE = 6371000.0
N_AZ = 32


# ── Sonne ────────────────────────────────────────────────────────────────────

def sonne(tag, stunde, lat, lon):
    """(Höhe, Azimut) der Sonne; tag = Tag im Jahr (1..366), stunde = UTC dezimal (NOAA, ohne Refraktion)."""
    g = 2 * np.pi / 365.0 * (np.asarray(tag, float) - 1 + (np.asarray(stunde, float) - 12) / 24)
    dekl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    zgl = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    sw = np.radians((np.asarray(stunde, float) * 60 + zgl + 4 * np.asarray(lon, float)) / 4 - 180)
    la = np.radians(np.asarray(lat, float))
    s = np.sin(la) * np.sin(dekl) + np.cos(la) * np.cos(dekl) * np.cos(sw)
    hoehe = np.degrees(np.arcsin(np.clip(s, -1, 1)))
    az = np.degrees(np.arctan2(np.sin(sw), np.cos(sw) * np.sin(la) - np.tan(dekl) * np.cos(la))) + 180
    return hoehe, az % 360


def exzentrizitaet(tag):
    return 1 + 0.03344 * np.cos(2 * np.pi * np.asarray(tag, float) / 365.25 - 0.048869)


# ── Gelände: Horizont und Himmelsanteil ──────────────────────────────────────

def abstaende(res=50.0, weit=25000.0):
    """Schrittweiten der Sichtlinie: fein in der Nähe (dort sitzt der Horizont meistens), gröber in der Ferne."""
    d, o = res, []
    while d <= weit:
        o.append(d)
        d += max(res, min(4 * res, 0.04 * d))
    return np.array(o)


def horizont(Z, res=50.0, n_az=N_AZ, weit=25000.0, rand=0, dtype=np.float32):
    """(n_az, ny, nx) Höhenwinkel des Horizonts in Grad (>= 0), Azimut k * 360 / n_az.

    rand: so viele Zellen Rand werden nur als Umgebung gelesen und im Ergebnis weggelassen."""
    Z = np.asarray(Z, np.float32)
    ny, nx = Z.shape
    r = int(rand)
    kern = Z[r:ny - r, r:nx - r] if r else Z
    out = np.zeros((n_az,) + kern.shape, dtype)
    D = abstaende(res, weit)
    for k in range(n_az):
        a = math.radians(k * 360.0 / n_az)
        best = np.zeros(kern.shape, np.float32)
        seen = set()
        for d in D:
            dr, dc = int(round(-d / res * math.cos(a))), int(round(d / res * math.sin(a)))
            if (dr, dc) in seen or (dr, dc) == (0, 0):
                continue
            seen.add((dr, dc))
            r0, r1 = max(0, r + dr), min(ny, ny - r + dr)
            c0, c1 = max(0, r + dc), min(nx, nx - r + dc)
            if r0 >= r1 or c0 >= c1:
                break
            dist = math.hypot(dr, dc) * res
            ziel = (slice(r0 - r - dr, r1 - r - dr), slice(c0 - r - dc, c1 - r - dc))
            t = (Z[r0:r1, c0:c1] - kern[ziel] - 0.87 * dist * dist / (2 * R_ERDE)) / dist
            np.fmax(best[ziel], t, out=best[ziel])
        out[k] = np.degrees(np.arctan(best))
    return out


def horizont_punkte(Z, e, n, x0, y1, z0=None, res=50.0, n_az=N_AZ, weit=25000.0):
    """(Punkte, n_az) Horizont in Grad für einzelne Orte (LV95), bilinear gelesen."""
    from scipy.ndimage import map_coordinates
    e, n = np.asarray(e, float), np.asarray(n, float)
    lies = lambda x, y: map_coordinates(Z, [((y1 - y) / res - 0.5).ravel(), ((x - x0) / res - 0.5).ravel()],
                                        order=1, mode="nearest").reshape(x.shape)
    z0 = lies(e, n) if z0 is None else np.asarray(z0, float)
    D = abstaende(res, weit)
    H = np.zeros((len(e), n_az), np.float32)
    for k in range(n_az):
        a = math.radians(k * 360.0 / n_az)
        zz = lies(e[:, None] + D * math.sin(a), n[:, None] + D * math.cos(a))
        t = (zz - z0[:, None] - 0.87 * D ** 2 / (2 * R_ERDE)) / D
        H[:, k] = np.degrees(np.arctan(np.maximum(np.nanmax(t, 1), 0)))
    return H


def hang(Z, res=50.0):
    """(Neigung, Exposition) in Grad aus dem Raster (Horn)."""
    P = np.pad(np.asarray(Z, np.float32), 1, mode="edge")
    a, b, c = P[:-2, :-2], P[:-2, 1:-1], P[:-2, 2:]
    d, f = P[1:-1, :-2], P[1:-1, 2:]
    g, h, i = P[2:, :-2], P[2:, 1:-1], P[2:, 2:]
    gx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8 * res)          # Anstieg nach Osten
    gy = ((a + 2 * b + c) - (g + 2 * h + i)) / (8 * res)          # Anstieg nach Norden
    return np.degrees(np.arctan(np.hypot(gx, gy))), (np.degrees(np.arctan2(-gx, -gy)) + 360) % 360


def himmelsanteil(H, neigung, expo):
    """Anteil des Himmels, den der Hang sieht (Dozier & Frew 1990), 0..1. H: (n_az, ...) oder (..., n_az) als (n_az, ...)."""
    n_az = H.shape[0]
    b, a = np.radians(np.asarray(neigung, float)), np.radians(np.asarray(expo, float))
    cb, sb = np.cos(b), np.sin(b)
    v = 0.0
    for k in range(n_az):
        phi = 2 * np.pi * k / n_az
        c = np.cos(phi - a)
        # Horizont des Hangs selbst: hinter dem Hang steht das eigene Gelände im Bild
        eig = np.arctan(np.maximum(-np.tan(b) * c, 0.0))
        h = np.maximum(np.radians(H[k].astype(float)), eig)
        z = np.pi / 2 - h
        v = v + cb * np.sin(z) ** 2 + sb * c * (z - np.sin(z) * np.cos(z))
    return np.clip(v / n_az, 0.0, 1.0)


def horizont_bei(H, az):
    """Horizont (n_az, ...) linear zwischen den Sektoren beim Azimut az (Zahl oder Feld)."""
    n_az = H.shape[0]
    f = (np.asarray(az, float) % 360) / (360.0 / n_az)
    k = np.floor(f).astype(int)
    t = f - k
    if np.ndim(az) == 0:
        return H[int(k) % n_az] * (1 - float(t)) + H[(int(k) + 1) % n_az] * float(t)
    i = np.indices(k.shape)
    return H[(k % n_az, *i)] * (1 - t) + H[((k + 1) % n_az, *i)] * t


# ── Atmosphäre ───────────────────────────────────────────────────────────────

def luftmasse(hoehe, z):
    """Relative Luftmasse (Kasten & Young), auf die Meereshöhe z (m) korrigiert."""
    h = np.maximum(np.asarray(hoehe, float), 0.0)
    m = 1.0 / (np.sin(np.radians(h)) + 0.50572 * (h + 6.07995) ** -1.6364)
    return m * np.exp(-np.asarray(z, float) / 8434.5)


# Linke-Trübung je Monat und Höhe, geeicht an 194 653 klaren Stunden von 135 SwissMetNet-Stationen
# (Winter 2020–2026). Mai bis Oktober nicht gemessen, aus April und November fortgeschrieben.
LINKE_Z = (450.0, 950.0, 1450.0, 2050.0, 3000.0)
LINKE = {1: (2.04, 1.70, 1.46, 1.32, 1.22), 2: (2.14, 1.81, 1.53, 1.32, 1.17), 3: (2.42, 2.18, 1.78, 1.54, 1.27),
         4: (2.59, 2.35, 1.95, 1.68, 1.36), 5: (2.75, 2.50, 2.10, 1.82, 1.50), 6: (2.90, 2.65, 2.25, 1.95, 1.60),
         7: (2.90, 2.65, 2.25, 1.95, 1.60), 8: (2.85, 2.60, 2.20, 1.95, 1.60), 9: (2.65, 2.40, 2.05, 1.85, 1.60),
         10: (2.45, 2.25, 1.95, 1.80, 1.60), 11: (2.27, 2.13, 1.91, 1.75, 1.59), 12: (2.07, 1.81, 1.59, 1.46, 1.37)}


def truebung(tag, z):
    """Linke-Trübung für Tag im Jahr und Höhe, linear zwischen Monatsmitten und Höhenstufen."""
    x = (np.asarray(tag, float) - 15.0) / 30.4375
    k = np.floor(x).astype(int)
    t = x - k
    T = np.array([LINKE[m] for m in range(1, 13)])
    z = np.asarray(z, float)
    if np.ndim(tag) == 0:
        return np.interp(z, LINKE_Z, T[k % 12] * (1 - t) + T[(k + 1) % 12] * t)
    zz = np.clip(z, LINKE_Z[0], LINKE_Z[-1])
    i = np.clip(np.searchsorted(LINKE_Z, zz, side="right") - 1, 0, len(LINKE_Z) - 2)
    lo = np.array(LINKE_Z)[i]
    u = (zz - lo) / (np.array(LINKE_Z)[i + 1] - lo)
    m = lambda a: T[a % 12, i] * (1 - u) + T[a % 12, i + 1] * u
    return m(k) * (1 - t) + m(k + 1) * t


def klares_diffuslicht(hoehe, z):
    """Diffus bei klarem Himmel, waagrecht (W/m²): geeicht an 104 220 klaren Stunden von 83 Stationen mit eigener
    Diffusmessung. Das ESRA-Modell gibt im Schneegebirge nur ein Drittel davon: es kennt das Licht nicht, das
    vom Schnee in den Himmel und zurück geworfen wird."""
    s = np.sin(np.radians(np.maximum(np.asarray(hoehe, float), 0.0)))
    return 129.0 * np.exp(-0.078 * np.asarray(z, float) / 1000.0) * s ** 0.636


def klarer_himmel(hoehe, z, tag, linke=None):
    """(DNI, DHI) bei klarem Himmel in W/m².

    Summe nach ESRA (Rigollier 2000) mit der geeichten Trübung, Aufteilung nach `klares_diffuslicht`.
    Mit eigener Linke-Trübung (linke) unverändert ESRA."""
    h = np.asarray(hoehe, float)
    if linke is None:
        dni, dhi = klarer_himmel(h, z, tag, truebung(tag, z))
        s = np.sin(np.radians(np.maximum(h, 0.0)))
        g = dni * s + dhi
        d = np.minimum(klares_diffuslicht(h, z), 0.95 * g)
        return np.where(s > 0, (g - d) / np.maximum(s, 1e-6), 0.0), d
    auf = h > 0
    m = luftmasse(h, z)
    dr = np.where(m <= 20, 1.0 / (6.6296 + 1.7513 * m - 0.1202 * m ** 2 + 0.0065 * m ** 3 - 0.00013 * m ** 4),
                  1.0 / (10.4 + 0.718 * m))
    I0 = SOLARKONST * exzentrizitaet(tag)
    dni = I0 * np.exp(-0.8662 * linke * m * dr)
    tl = linke * np.exp(-np.asarray(z, float) / 8434.5)           # Luftdruck: weniger Luft über einem
    trd = -0.015843 + 0.030543 * tl + 0.0003797 * tl ** 2
    s = np.sin(np.radians(np.maximum(h, 0)))
    a0 = 0.26463 - 0.061581 * tl + 0.0031408 * tl ** 2
    a0 = np.where(a0 * trd < 0.002, 0.002 / np.maximum(trd, 1e-6), a0)
    a1 = 2.0402 + 0.018945 * tl - 0.011161 * tl ** 2
    a2 = -1.3025 + 0.039231 * tl + 0.0085079 * tl ** 2
    dhi = I0 * trd * np.maximum(a0 + a1 * s + a2 * s ** 2, 0.0)
    return np.where(auf, dni, 0.0), np.where(auf, np.maximum(dhi, 0.0), 0.0)


def diffusanteil(kt, hoehe):
    """Diffuser Anteil an der Globalstrahlung aus dem Klarheitsindex kt (Erbs 1982)."""
    k = np.clip(np.asarray(kt, float), 0, 1)
    return np.where(k <= 0.22, 1 - 0.09 * k,
                    np.where(k <= 0.80, 0.9511 - 0.1604 * k + 4.388 * k ** 2 - 16.638 * k ** 3 + 12.336 * k ** 4, 0.165))


# ── Auf den Hang ─────────────────────────────────────────────────────────────

def einfall(hoehe, az, neigung, expo):
    """cos des Einfallswinkels, >= 0 (0 = Sonne hinter dem Hang)."""
    h, b = np.radians(hoehe), np.radians(neigung)
    c = np.sin(h) * np.cos(b) + np.cos(h) * np.sin(b) * np.cos(np.radians(np.asarray(az, float) - expo))
    return np.maximum(c, 0.0)


def auf_hang(dni, dhi, hoehe, az, neigung, expo, H=None, himmel=None, albedo=0.7, i0=None):
    """(direkt, diffus, reflektiert) in W/m² Hangfläche.

    dhi: diffus bei freiem Horizont, waagrecht. i0 (W/m², senkrecht ausserhalb der Atmosphäre) schaltet den
    sonnennahen Anteil des Diffuslichts ein (Hay & Davies): er folgt der Sonne und fällt im Bergschatten weg."""
    c = einfall(hoehe, az, neigung, expo)
    sicht = 1.0 if H is None else (np.asarray(hoehe, float) > horizont_bei(H, az)).astype(float)
    if himmel is None:
        himmel = (1 + np.cos(np.radians(neigung))) / 2
    s = np.maximum(np.sin(np.radians(np.asarray(hoehe, float))), 0.0)
    direkt = dni * c * sicht
    nah = np.clip(dni / i0, 0, 1) if i0 is not None else 0.0
    diffus = dhi * ((1 - nah) * himmel + nah * np.where(s > 0.03, c / np.maximum(s, 0.03), himmel) * sicht)
    zurueck = albedo * (dni * s + dhi) * (1 - himmel)
    return direkt, diffus, zurueck
