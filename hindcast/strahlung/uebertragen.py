"""Gemessene Sonne von den Stationen an einen Ort bringen, ohne den Bergschatten der Station mitzunehmen.

Heute mittelt die App die gemessenen W/m² der nächsten Stationen. Steht eine Station im Dezember im Tal im
Bergschatten, gilt der ganze Umkreis als trüb, auch der Südhang auf 2400 m. Hier wird stattdessen die
«Klarheit» übertragen: gemessen geteilt durch das, was an dieser Station bei klarem Himmel mit ihrem eigenen
Horizont ankäme. Nur Stunden zählen, in denen die Station selbst Sonne haben kann.

  c_j = G_j / Gklar_j            Station j, Stunde für Stunde, 0 .. 1.15
  G(Ort) = Mittel(c_j) * Gklar(Ort, eigene Höhe, freier Horizont)

Der Schatten am Ort selbst kommt danach dazu (Karte, `schatten_am_fleck`), genau einmal.
"""
from __future__ import annotations

import math

import numpy as np

import strahlung as R

# Gewichte wie live (variant_a/obs.py)
D0_KM, DZ_M, DZ_MAX, R_KM, K_NAH = 3.0, 700.0, 1200.0, 40.0, 6
FREI_MIN, KLAR_MIN, C_MAX = 0.95, 40.0, 1.15
UNTERTEILT = 5                                     # Sonnenstände je Stunde


def himmel_stunde(tag, stunde, lat, lon, z, H=None):
    """Klarer Himmel als Stundenmittel an Orten (n,) für Stunden (t,): dict mit (n, t)
         direkt     waagrecht, freier Horizont
         direkt_h   dito, aber nur solange die Sonne über dem Horizont H (n, n_az) steht
         diffus     waagrecht, freier Horizont
         frei       Anteil der Stunde (Sonne über Null), in dem die Sonne nicht hinter dem Berg steht
    stunde: Beginn der Stunde in UTC."""
    lat, lon, z = (np.asarray(v, float)[:, None] for v in (lat, lon, z))
    tag, stunde = np.asarray(tag, float)[None], np.asarray(stunde, float)[None]
    form = np.broadcast_shapes(lat.shape, tag.shape)
    o = {k: np.zeros(form) for k in ("direkt", "direkt_h", "diffus", "frei")}
    auf = np.zeros(form)
    i = np.arange(form[0])[:, None]
    for m in range(UNTERTEILT):
        h, az = R.sonne(tag, stunde + (m + 0.5) / UNTERTEILT, lat, lon)
        dni, dhi = R.klarer_himmel(h, z, np.broadcast_to(tag, form))
        w = dni * np.maximum(np.sin(np.radians(h)), 0.0)
        if H is None:
            sicht = h > 0
        else:
            f = az / (360.0 / H.shape[1])
            k = np.floor(f).astype(int)
            hz = H[i, k % H.shape[1]] * (1 - (f - k)) + H[i, (k + 1) % H.shape[1]] * (f - k)
            sicht = h > hz
        o["direkt"] += w / UNTERTEILT
        o["direkt_h"] += w * sicht / UNTERTEILT
        o["diffus"] += dhi / UNTERTEILT
        o["frei"] += (sicht & (h > 0)) / UNTERTEILT
        auf += (h > 0) / UNTERTEILT
    o["frei"] = np.where(auf > 0, o["frei"] / np.maximum(auf, 1e-9), 0.0)
    return o


def klarheit(G, k, F0):
    """(n, t) Klarheit je Station; NaN, wo die Station keine Aussage machen kann (Bergschatten, Nacht, Lücke).

    k: himmel_stunde der Stationen mit ihrem Horizont; F0 (n,): Himmelsanteil der Station (waagrecht)."""
    F0 = np.asarray(F0, float)[:, None]
    klar = k["direkt_h"] + k["diffus"] * F0 + 0.5 * (1 - F0) * (k["direkt"] + k["diffus"])
    gut = np.isfinite(G) & (k["frei"] > FREI_MIN) & (klar > KLAR_MIN)
    return np.where(gut, np.clip(np.where(np.isfinite(G), G, 0) / np.maximum(klar, 1.0), 0, C_MAX), np.nan)


def mische(V, d_km, dz):
    """Mittel der Stationswerte V (Stationen, t) an einem Ort, wie live: höchstens K_NAH nächste, die gerade messen."""
    j = np.flatnonzero((d_km <= R_KM) & (np.abs(dz) <= DZ_MAX))
    if not len(j):
        return np.full(V.shape[1], np.nan)
    j = j[np.argsort(d_km[j])]
    ok = np.isfinite(V[j])
    ok &= np.cumsum(ok, 0) <= K_NAH
    w = (1.0 / (d_km[j] ** 2 + D0_KM ** 2) * np.exp(-(dz[j] / DZ_M) ** 2))[:, None] * ok
    s = w.sum(0)
    return np.where(s > 1e-12, (w * np.where(ok, V[j], 0.0)).sum(0) / np.maximum(s, 1e-12), np.nan)


def sonne_am_ort(G, c, k_ort, d_km, dz):
    """(t,) Globalstrahlung am Ort in W/m², freier Horizont. G, c: Stationen x Stunden; k_ort: himmel_stunde (1, t).

    Ohne brauchbare Klarheit in dieser Stunde (Morgen- und Abendrand) gilt die Klarheit der Nachbarstunden,
    höchstens 3 Stunden weit; sonst das Mittel der gemessenen W/m² wie bisher."""
    kc = mische(c, d_km, dz)
    voll = (k_ort["direkt"] + k_ort["diffus"])[0]
    gut = np.flatnonzero(np.isfinite(kc))
    if len(gut):
        t = np.arange(len(kc))
        links = gut[np.clip(np.searchsorted(gut, t, side="right") - 1, 0, len(gut) - 1)]
        rechts = gut[np.clip(np.searchsorted(gut, t), 0, len(gut) - 1)]
        nah = np.where(np.abs(t - links) <= np.abs(rechts - t), links, rechts)
        kc = np.where(np.isfinite(kc), kc, np.where(np.abs(nah - t) <= 3, kc[nah], np.nan))
    roh = mische(G, d_km, dz)
    return np.where(voll <= 0, 0.0, np.where(np.isfinite(kc), kc * voll, roh))


def hoehenfaktor(tag, stunde, lat, lon, z_ref, z):
    """(len(z), t) Sonne bei klarem Himmel auf Höhe z geteilt durch die auf z_ref: je Höhenband auf die Reihe
    des Wetterpunkts anwenden (die App nimmt heute für alle Bänder dieselbe)."""
    a = himmel_stunde(tag, stunde, [lat], [lon], [z_ref])
    b = himmel_stunde(tag, stunde, np.full(len(z), lat), np.full(len(z), lon), z)
    A = a["direkt"] + a["diffus"]
    return np.where(A > 5, (b["direkt"] + b["diffus"]) / np.maximum(A, 5), 1.0)


# ── Fleck: 50-m-Horizont, Himmelsanteil und Licht vom Gegenhang ─────────────

def tagesenergie(tag, lat, lon, z, neigung, expo, H=None, himmel=None, c=1.0, albedo=0.7, schritt=0.5, diffus_flach=False):
    """MJ/m² Hangfläche an einem Tag. H (n_az, ...): Horizont; himmel: Himmelsanteil des Hangs.

    c: Klarheit (1 = klar); der direkte Anteil nimmt mit c² ab, der Rest bleibt diffus.
    diffus_flach: Diffuslicht wie auf der Ebene (so rechnet die App heute)."""
    E = 0.0
    for t in np.arange(schritt / 2, 24, schritt):
        h, az = R.sonne(tag, t, lat, lon)
        if h <= 0:
            continue
        dni, dhi = R.klarer_himmel(float(h), z, tag)
        s = math.sin(math.radians(float(h)))
        voll = dni * s + dhi
        dir_ = dni * c * c
        dif = np.maximum(c * voll - dir_ * s, 0.0)
        F = 1.0 if diffus_flach else himmel
        a, b, r = R.auf_hang(dir_, dif, float(h), float(az), neigung, expo, H=H, himmel=F, albedo=0.0 if diffus_flach else albedo)
        E = E + (a + b + r) * schritt * 3600 / 1e6
    return E


def schatten_am_fleck(E_fleck, E_eigen, E_nord):
    """Mischanteil s für die Karte, heute (1 - s) * eigener Hang + s * Nordhang: so gewählt, dass der Fleck genau die
    Energie bekommt, die mit 50-m-Horizont, Himmelsanteil und Gegenhang ankommt («Strahlungs-Zwilling»)."""
    return np.clip((E_eigen - E_fleck) / np.maximum(E_eigen - E_nord, 1e-6), 0.0, 1.0)
