"""Kleine Oberflächen-Bilanz: wird der Schnee an diesem Hang nass, und liegt danach eine Kruste?

Kein Ersatz für SNOWPACK, sondern ein schneller Prüfstand: gleiche Rechnung mit verschiedener Sonne, an sehr
vielen Orten. Stundenschritt, Energie an einer Oberfläche von 0 Grad (W/m²):

  Q = (1 - Albedo) * Sonne auf den Hang + Langwelle vom Himmel und vom Gelände - 315.6 + 4.4 * Lufttemperatur + 5

Q > 0 schmilzt, Q < 0 friert (gebremst, weil die Oberfläche dabei auskühlt).

Geeicht an 150 SNOWPACK-Läufen der App (3 Wetterpunkte, 1800 und 2400 m, flach und 38 Grad N/O/S/W, Winter 2025/26
und Herbst 2026). An einem Wetterpunkt, der beim Eichen nicht dabei war: «oben feucht» Treffer 92 %, Fehlalarm 11 %;
Sonnenkruste Treffer 91 %, Fehlalarm 18 %.
"""
from __future__ import annotations

import numpy as np

import strahlung as R

SIGMA = 5.67e-8
NASS_MM = 0.06                                     # ab so viel Wasser oben gilt der Schnee als feucht
ALBEDO_ALT, ALBEDO_NEU, TAU_ALBEDO_D = 0.74, 0.82, 9.0
TURBULENT, ZUSCHLAG = 4.4, 5.0                     # W/m² je Grad, W/m²
FRIERT, KAELTE_MM, TIEFE_MM = 0.82, 1.24, 3.4      # Bremse beim Gefrieren; so viel Kälte und Wasser fasst die oberste Schicht
EPS_KLAR = 0.74
KRUSTE_CM, KRUSTE_H = 5.0, 168                     # wie die App: unter weniger als 5 cm Neuschnee, höchstens 7 Tage alt


def sonne_auf_hang(c, direkt, diffus, sinh, cos_hang, himmel, albedo=0.7):
    """Sonne auf einen Hang (W/m²) aus der Klarheit c. direkt, diffus: klarer Himmel waagrecht; sinh: Sonnenhöhe;
    cos_hang: cos des Einfallswinkels, 0 wenn Berg oder Hang im Weg; himmel: Himmelsanteil."""
    voll = direkt + diffus
    d = direkt * c * c                             # Wolken nehmen zuerst die direkte Sonne
    dif = np.maximum(c * voll - d, 0.0)
    return d / np.maximum(sinh, 0.05) * cos_hang + dif * himmel + albedo * c * voll * (1 - himmel)


def bilanz(sonne, ta, wolken, neu_cm, himmel=1.0):
    """Felder (Orte, Stunden) -> dict: wasser (mm oben im Schnee, negativ = Kälte), schmelze (mm seit der letzten
    Neuschneedecke), deck (cm Neuschnee seit dem letzten nassen Zustand), nass (bool)."""
    n, nt = ta.shape
    w, alter, deck, s = np.full(n, -1.0), np.full(n, 3.0), np.full(n, 30.0), np.zeros(n)
    out = {k: np.zeros((n, nt), np.float32) for k in ("wasser", "schmelze", "deck")}
    T = ta + 273.15
    eps = EPS_KLAR + (1 - EPS_KLAR) * 0.84 * np.clip(wolken, 0, 1)
    lang = himmel * eps * SIGMA * T ** 4 + (1 - himmel) * 0.98 * SIGMA * np.minimum(T, 273.15) ** 4 - 315.6
    for t in range(nt):
        p = np.nan_to_num(neu_cm[:, t])
        alter = alter * np.exp(-p / 3.0) + 1 / 24
        alb = ALBEDO_ALT + (ALBEDO_NEU - ALBEDO_ALT) * np.exp(-alter / TAU_ALBEDO_D) - 0.05 * (w > NASS_MM)
        q = (1 - alb) * sonne[:, t] + lang[:, t] + TURBULENT * ta[:, t] + ZUSCHLAG
        dw = q * 3600 / 334000.0
        w = np.clip(w - 0.03 * p, -KAELTE_MM, TIEFE_MM)      # Neuschnee ist trocken und kalt
        w = np.clip(w + np.where(dw > 0, dw, FRIERT * dw), -KAELTE_MM, TIEFE_MM)
        nass = w > NASS_MM
        s = s * np.exp(-p / 3.0) + np.where(nass, np.maximum(dw, 0), 0)
        deck = np.where(nass, 0.0, deck + p)
        out["wasser"][:, t], out["schmelze"][:, t], out["deck"][:, t] = w, s, deck
    out["nass"] = out["wasser"] > NASS_MM
    return out


def himmel_stuendlich(tag, stunde, lat, lon, z, H=None, seiten=((35.0, 0.0), (35.0, 180.0), (0.0, 0.0)), teile=2):
    """Klarer Himmel je Ort und Stunde: direkt, diffus (waagrecht), sinh und je Seite (Neigung, Exposition) der mittlere
    cos des Einfallswinkels, mit dem Horizont H (Orte, n_az), wenn gegeben."""
    form = (len(lat), len(stunde))
    o = {"direkt": np.zeros(form), "diffus": np.zeros(form), "sinh": np.zeros(form)}
    cs = [np.zeros(form) for _ in seiten]
    i = np.arange(form[0])[:, None]
    la, lo, zz = (np.asarray(v, float)[:, None] for v in (lat, lon, z))
    for m in range(teile):
        h, az = R.sonne(np.asarray(tag, float)[None], np.asarray(stunde, float)[None] + (m + 0.5) / teile, la, lo)
        dni, dhi = R.klarer_himmel(h, zz, np.broadcast_to(np.asarray(tag, float)[None], form))
        s = np.maximum(np.sin(np.radians(h)), 0.0)
        sicht = h > 0
        if H is not None:
            f = az / (360.0 / H.shape[1])
            k = np.floor(f).astype(int)
            sicht = h > H[i, k % H.shape[1]] * (1 - (f - k)) + H[i, (k + 1) % H.shape[1]] * (f - k)
        o["direkt"] += dni * s / teile
        o["diffus"] += dhi / teile
        o["sinh"] += s / teile
        for a, (b, e) in zip(cs, seiten):
            a += R.einfall(h, az, b, e) * sicht * (h > 0) / teile
    return o, cs
