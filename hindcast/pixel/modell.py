"""Pixel-Modell: stündliche Felder (Strahlung, Luft, Wind) und Oberflächentemperatur je 25-m-Pixel.

Strahlung   direkt = DNI · cos(Einfallswinkel) · (Sonne über dem Pixel-Horizont); Streulicht · Himmelsanteil;
            reflektiert aus dem Gelände (1 − Himmelsanteil) · Albedo · Global. DNI und Streulicht: MeteoSwiss-
            Satellit OHNE Horizont (Schatten selbst auf 25 m).
Langwelle   Himmel: Satellit SDL · Himmelsanteil; Gelände: (1 − Himmelsanteil) · ε σ T_Luft⁴.
Luft        je Stunde T = a + b · z durch die IMIS-Stationen (Inversionen inklusive), Rest invers distanzgewichtet;
            Feuchte invers distanzgewichtet.
Wind        Stationswind (u, v) je Stunde, Höhen-gewichtet; Gelände nach MicroMet (Liston & Elder 2006):
            W · (1 + γs·Ωs + γc·Ωc), Ωs = Neigung in Windrichtung, Ωc = Krümmung (je ±0.5 normiert), γ = 0.5.
Oberfläche  Energiebilanz der Schneeoberfläche (Strahlung, Langwelle, fühlbare und latente Wärme, Wärme aus dem
            Schnee nach Force-Restore), höchstens 0 °C; Überschuss = Schmelzenergie.
Nachführung Abweichung Messung − Modell an jeder IMIS-Schneestation (Messwert unverändert, nur unter −1 °C,
            Station mit Schnee), als Korrekturfeld dazwischen (Distanz und Höhe gewichtet).
"""
from __future__ import annotations

import math

import numpy as np

SIGMA = 5.670374e-8
EPS = 0.98
ALB_SCHNEE = 0.80
CH = 0.0015
CP, RHO_A, LS = 1005.0, 1.0, 2.834e6
C_FR = 6.0              # W/(m² K): Wärme aus dem Schnee (Force-Restore gegen das 24-h-Mittel)
GAMMA_S = GAMMA_C = 0.5
LAPSE_MIN, LAPSE_MAX = -0.012, 0.012


def sonne(h, lat, lon):
    """cos(Zenit), Azimut (° von Nord) zur Stundenmitte (h = Stunden seit 2000, Stundenende); lat/lon Skalar."""
    d = (h - 0.5) / 24.0 - 0.5
    g = math.radians(357.529 + 0.98560028 * d)
    q = 280.459 + 0.98564736 * d
    lam = math.radians(q + 1.915 * math.sin(g) + 0.020 * math.sin(2 * g))
    eps = math.radians(23.439 - 0.00000036 * d)
    ra = math.atan2(math.cos(eps) * math.sin(lam), math.cos(lam))
    dec = math.asin(math.sin(eps) * math.sin(lam))
    gmst = (18.697374558 + 24.06570982441908 * d) % 24
    ha = math.radians(gmst * 15 + lon) - ra
    la = math.radians(lat)
    cz = math.sin(la) * math.sin(dec) + math.cos(la) * math.cos(dec) * math.cos(ha)
    az = (math.degrees(math.atan2(-math.sin(ha), math.tan(dec) * math.cos(la) - math.sin(la) * math.cos(ha))) + 360) % 360
    return cz, az


class Gelaende:
    def __init__(self, terr):
        self.t = terr
        self.z = terr.elev.astype(np.float32)
        self.slope = np.radians(terr.slope.astype(np.float32))
        self.aspect = np.radians(terr.aspect.astype(np.float32))
        self.svf = terr.svf.astype(np.float32)
        self.hor = terr.horizon.astype(np.float32)         # (n_az, ny, nx) Horizontwinkel, Grad
        self.n_az = self.hor.shape[0]
        self.lat, self.lon = terr.lat, terr.lon
        self.lat0, self.lon0 = float(np.mean(terr.lat)), float(np.mean(terr.lon))
        self.E = terr.region.bounds[0] + (np.arange(self.z.shape[1]) + 0.5) * terr.region.res
        self.N = terr.region.bounds[3] - (np.arange(self.z.shape[0]) + 0.5) * terr.region.res
        self.EE, self.NN = np.meshgrid(self.E, self.N)
        self.krumm = _kruemmung(self.z, terr.region.res, 300.0)

    def schatten(self, cz, az):
        """True, wo die Sonne über dem Pixel-Horizont steht."""
        if cz <= 0.01:
            return np.zeros(self.z.shape, bool)
        el = math.degrees(math.asin(min(1.0, cz)))
        k = int(round(az / (360.0 / self.n_az))) % self.n_az
        return el > self.hor[k]


def _kruemmung(z, res, L):
    """Krümmung nach MicroMet (Mittel der 4 Richtungs-Krümmungen über Distanz L), auf ±0.5 normiert."""
    n = max(1, int(round(L / res)))
    zp = np.pad(z, n, mode="edge")
    c = np.zeros_like(z, dtype=np.float32)
    ny, nx = z.shape
    for dy, dx, f in ((0, n, 1.0), (n, 0, 1.0), (n, n, 1 / math.sqrt(2)), (n, -n, 1 / math.sqrt(2))):
        a = zp[n + dy:n + dy + ny, n + dx:n + dx + nx]
        b = zp[n - dy:n - dy + ny, n - dx:n - dx + nx]
        c += ((z - (a + b) / 2) / (2 * L * (1 / f))).astype(np.float32)
    c /= 4
    m = np.nanmax(np.abs(c)) or 1.0
    return (0.5 * c / m).astype(np.float32)


# ------------------------------------------------------------------ Felder je Stunde
def strahlung(g: Gelaende, dni, dif, h):
    """Kurzwelle auf dem Pixel (W/m²) und Global horizontal. dni/dif: Felder (ohne Horizont)."""
    cz, az = sonne(h, g.lat0, g.lon0)
    if cz <= 0.01:
        z = np.zeros(g.z.shape, np.float32)
        return z, z, cz
    sz = math.sqrt(max(0.0, 1 - cz * cz))
    ci = cz * np.cos(g.slope) + sz * np.sin(g.slope) * np.cos(math.radians(az) - g.aspect)
    sonnig = g.schatten(cz, az)
    dni = np.nan_to_num(dni)
    dif = np.nan_to_num(dif)
    ghi = dni * cz + dif
    sw = dni * np.clip(ci, 0, None) * sonnig + dif * g.svf + (1 - g.svf) * 0.6 * ghi
    return sw.astype(np.float32), ghi.astype(np.float32), cz


def luft(g: Gelaende, st, i):
    """Temperatur und Feuchte je Pixel aus den Stationen zur Stunde i (Index im Stationsarray)."""
    pts = [(s["E"], s["N"], s["elev"], d["ta"][i], d["rh"][i]) for s, d in st if np.isfinite(d["ta"][i])]
    if len(pts) < 3:
        return None, None, None
    P = np.array(pts, float)
    A = np.c_[np.ones(len(P)), P[:, 2]]
    a, b = np.linalg.lstsq(A, P[:, 3], rcond=None)[0]
    b = float(np.clip(b, LAPSE_MIN, LAPSE_MAX))
    a = float(np.mean(P[:, 3] - b * P[:, 2]))
    res = P[:, 3] - (a + b * P[:, 2])
    w = _idw(g, P[:, 0], P[:, 1])
    T = a + b * g.z + (w @ res).reshape(g.z.shape)
    rh = P[:, 4]
    ok = np.isfinite(rh)
    RH = (w[:, ok] @ rh[ok] / np.maximum(w[:, ok].sum(1), 1e-9)).reshape(g.z.shape) if ok.any() else np.full(g.z.shape, 80.0)
    return T.astype(np.float32), RH.astype(np.float32), b


_IDW_CACHE = {}


def _idw(g, E, N, p=2.0):
    key = (g.EE.shape, tuple(np.round(E)), tuple(np.round(N)))
    if key not in _IDW_CACHE:
        d = (np.hypot(g.EE.ravel()[:, None] - E[None], g.NN.ravel()[:, None] - N[None]) + 500.0).astype(np.float32)
        w = d ** -p
        _IDW_CACHE.clear()
        _IDW_CACHE[key] = (w / w.sum(1, keepdims=True)).astype(np.float32)
    return _IDW_CACHE[key]


def wind(g: Gelaende, st, i):
    """Wind (m/s) und Richtung (°) je Pixel: Stationen (u, v), Grat-Stationen für hohe Pixel, dann MicroMet."""
    pts = [(s["E"], s["N"], s["elev"], d["vw"][i], d["dw"][i]) for s, d in st
           if np.isfinite(d["vw"][i]) and np.isfinite(d["dw"][i])]
    if not pts:
        return None, None
    P = np.array(pts, float)
    u = -P[:, 3] * np.sin(np.radians(P[:, 4]))
    v = -P[:, 3] * np.cos(np.radians(P[:, 4]))
    d = (np.hypot(g.EE.ravel()[:, None] - P[None, :, 0], g.NN.ravel()[:, None] - P[None, :, 1]) + 500.0).astype(np.float32)
    dz = np.abs(g.z.ravel()[:, None] - P[None, :, 2]).astype(np.float32)
    w = (d ** -2) * np.exp(-dz / 400.0)
    w /= w.sum(1, keepdims=True)
    U, V = (w @ u).reshape(g.z.shape), (w @ v).reshape(g.z.shape)
    W = np.hypot(U, V)
    th = (np.degrees(np.arctan2(-U, -V)) + 360) % 360
    om_s = np.sin(g.slope) * np.cos(np.radians(th) - g.aspect)                     # Hang gegen den Wind
    om_s = 0.5 * om_s / (np.nanmax(np.abs(om_s)) or 1.0)
    W = W * (1 + GAMMA_S * om_s + GAMMA_C * g.krumm)
    return np.clip(W, 0.3, None).astype(np.float32), th.astype(np.float32)


def _qsat(T_c):
    es = 611.2 * np.exp(22.46 * T_c / (272.62 + T_c))      # über Eis
    return 0.622 * es / 101325.0 * (1.0 / 0.8)             # grob auf Höhe (p ~ 80 kPa)


def oberflaeche(sw, lw_in, T, RH, W, Tmean, alb=ALB_SCHNEE):
    """Gleichgewichts-Oberflächentemperatur (°C, ≤ 0) und Schmelzenergie (W/m²)."""
    swa = (1 - alb) * sw
    qa = RH / 100.0 * _qsat(T)
    ch = RHO_A * CH * np.maximum(W, 0.5)
    Ts = np.minimum(T, 0.0).astype(np.float64)
    for _ in range(6):
        Tk = Ts + 273.15
        lw_out = EPS * SIGMA * Tk ** 4
        H = CP * ch * (T - Ts)
        qs = _qsat(Ts)
        LE = LS * ch * (qa - qs)
        G = C_FR * (Tmean - Ts)
        f = swa + EPS * lw_in - lw_out + H + LE + G
        dq = qs * 22.46 * 272.62 / (272.62 + Ts) ** 2
        df = -4 * EPS * SIGMA * Tk ** 3 - CP * ch - LS * ch * dq - C_FR
        Ts = Ts - f / df
        Ts = np.clip(Ts, -60, 0.0)
    Tk = Ts + 273.15
    f0 = swa + EPS * lw_in - EPS * SIGMA * Tk ** 4 + CP * ch * (T - Ts) + LS * ch * (qa - _qsat(Ts)) + C_FR * (Tmean - Ts)
    melt = np.where(Ts >= -0.01, np.clip(f0, 0, None), 0.0)
    return Ts.astype(np.float32), melt.astype(np.float32)


def langwelle(g: Gelaende, sdl, T):
    lw_sky = np.nan_to_num(sdl, nan=float(np.nanmean(sdl)) if np.isfinite(sdl).any() else 250.0)
    return g.svf * lw_sky + (1 - g.svf) * EPS * SIGMA * (T + 273.15) ** 4


def korrektur(g: Gelaende, mess, modell_an_station, weglassen=None):
    """Korrekturfeld aus (Messung − Modell) an den Stationen; weglassen = Station-Code für Leave-one-out."""
    pts = [(s["E"], s["N"], s["elev"], m - mo) for s, m, mo in zip(*mess, modell_an_station)
           if np.isfinite(m) and np.isfinite(mo) and m < -1.0 and s["code"] != weglassen]
    if not pts:
        return np.zeros(g.z.shape, np.float32)
    P = np.array(pts, float)
    d = np.hypot(g.EE.ravel()[:, None] - P[None, :, 0], g.NN.ravel()[:, None] - P[None, :, 1]) + 1000.0
    dz = np.abs(g.z.ravel()[:, None] - P[None, :, 2])
    w = (d ** -2) * np.exp(-dz / 400.0)
    wsum = w.sum(1)
    k = (w @ P[:, 3]) / np.maximum(wsum, 1e-12)
    # weit weg von jeder Station klingt die Korrektur ab
    nah = np.exp(-np.min(d, 1) / 25000.0)
    return (k * nah).reshape(g.z.shape).astype(np.float32)
