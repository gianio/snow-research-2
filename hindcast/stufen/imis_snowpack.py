"""Gemessene IMIS-Oberflächentemperatur als Randbedingung der virtuellen SNOWPACK-Hänge (Variante A).

Heute rechnet SNOWPACK in der App die Oberflächentemperatur selbst (MEAS_TSS = FALSE). Hier bekommt jeder
virtuelle Hang (Wetterpunkt, Höhenstufe, Exposition, Neigung) eine gemessene Oberflächentemperatur:

  1. Stationen: alle IMIS-Stationen mit TSS (Flachfeld und Hang). Höhe aus den Stationsdaten; Exposition und
     Neigung des Messorts: Flachfeld-Stationen 0°, Hang-Stationen aus dem Höhenmodell am Stationsort
     (swissALTIregio), mit dem Namen abgeglichen (z. B. «Lumpegna Süd/Nord»).
  2. Messwert unverändert übernehmen und nur die Geometrie umrechnen (Station -> Hang):
         TSS_Hang = TSS_Station + Γ·(z_Hang − z_Station) + Δ(Hang) − Δ(Station)
     Δ = Geometrie-Anteil, an den Hangstationen geeicht (tss_zyklen.eiche_k): nachts c für jeden geneigten Hang
     (weniger Himmel, keine Kaltluftmulde), tagsüber k · Unterschied der absorbierten Kurzwelle (Sonnenstand,
     Neigung, Exposition; Bewölkung aus der gemessenen reflektierten Kurzwelle der Station).
     Bis zu 3 Stationen (≤ 40 km, ≤ 800 m Höhenunterschied, Station mit ≥ 10 cm Schnee), Gewicht nach
     Distanz und Höhe. Höchstens 0 °C.
  3. SNOWPACK: Spalte TSS in der Wetterdatei jedes Hangs, MEAS_TSS = TRUE, CHANGE_BC = TRUE: unter
     THRESH_CHANGE_BC (−1.3 °C, wie im SLF-Betrieb) gilt die gemessene Temperatur als Randbedingung
     (Dirichlet), darüber rechnet SNOWPACK die Energiebilanz (Schmelzen). Ohne Messung: Energiebilanz wie heute.

aktivieren() patcht die App-Funktionen nur im laufenden Prozess (forcing.hourly_to_smet, snowpack_runner.write_ini);
das App-Repo selbst wird nicht geändert.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import tss_zyklen as Z

LAPSE = -0.0065
THRESH_CHANGE_BC = -1.3
R_KM, DZ_MAX, K_ST = 40.0, 800.0, 3
STAT = {"stunden": 0, "mit_tss": 0, "hänge": 0}


def geometrie(data, log=print):
    """Exposition / Neigung je Station: Flachfeld 0°, Hang aus swissALTIregio (± 2 Pixel) und dem Namen."""
    out = {}
    hang = [c for c, v in data.items() if v["s"]["typ"] == "SNOW_SLOPE"]
    dem = _dem_werte(data, hang, log) if hang else {}
    for c, v in data.items():
        if v["s"]["typ"] != "SNOW_SLOPE":
            out[c] = (0.0, 0.0)
            continue
        asp, sl = dem.get(c, Z.HANG.get(c, (0.0, 30.0)))
        name = v["s"]["name"].lower()
        if "süd" in name or "sud" in name:
            asp = 180.0
        elif "nord" in name:
            asp = 0.0
        out[c] = (float(asp), float(sl))
    log("  Stationsgeometrie: " + ", ".join(f"{data[c]['s']['name']} {a:.0f}°/{s:.0f}°" for c, (a, s) in out.items()
                                             if data[c]["s"]["typ"] == "SNOW_SLOPE"))
    return out


def _dem_werte(data, codes, log=print):
    try:
        import rasterio
        from pyproj import Transformer
        tr = Transformer.from_crs(4326, 2056, always_xy=True)
        url = "/vsicurl/https://data.geo.admin.ch/ch.swisstopo.swissaltiregio/swissaltiregio/swissaltiregio_2056_5728.tif"
        out = {}
        with rasterio.open(url) as ds:
            for c in codes:
                x, y = tr.transform(data[c]["s"]["lon"], data[c]["s"]["lat"])
                r, k = ds.index(x, y)
                w = ds.read(1, window=((r - 3, r + 4), (k - 3, k + 4))).astype(float)
                res = abs(ds.transform.a)
                dzdx = (w[3, 5] - w[3, 1]) / (4 * res)
                dzdy = (w[1, 3] - w[5, 3]) / (4 * res)
                out[c] = ((math.degrees(math.atan2(-dzdx, -dzdy)) + 360) % 360,
                          math.degrees(math.atan(math.hypot(dzdx, dzdy))))
        return out
    except Exception as e:                              # noqa: BLE001
        log(f"  Höhenmodell nicht lesbar ({type(e).__name__}); Geometrie aus Liste/Namen")
        return {}


def _delta(st, idx, th, aspect, slope, k, c):
    """Geometrie-Anteil Δ (°C) einer Exposition/Neigung gegenüber dem Flachfeld."""
    if slope <= 0:
        return np.zeros(len(idx))
    sf, sh = Z.sw_hang(st, idx, th, aspect, slope)
    return c + k * (sh - sf)


class Quelle:
    """Stationsdaten + Geometrie, liefert TSS-Reihen für beliebige Hänge."""

    def __init__(self, data, h0, k, c, geo):
        from pyproj import Transformer
        self.data, self.h0, self.k, self.c, self.geo = data, h0, k, c, geo
        tr = Transformer.from_crs(4326, 2056, always_xy=True)
        self.codes = list(data)
        self.xy = np.array([tr.transform(data[c_]["s"]["lon"], data[c_]["s"]["lat"]) for c_ in self.codes])
        self.z = np.array([data[c_]["s"]["elev"] for c_ in self.codes])
        self.tr = tr

    def reihe(self, lat, lon, elev, aspect, slope, hours_utc):
        """TSS (°C, NaN = keine Messung) für die Stunden `hours_utc` (Stunden seit 2000-01-01, Stundenende)."""
        x, y = self.tr.transform(lon, lat)
        d = np.hypot(self.xy[:, 0] - x, self.xy[:, 1] - y)
        dz = elev - self.z
        cand = [j for j in np.argsort(d) if d[j] <= R_KM * 1000 and abs(dz[j]) <= DZ_MAX][:6]
        idx = np.asarray(hours_utc, int) - self.h0
        acc = np.zeros(len(idx))
        ws = np.zeros(len(idx))
        used = 0
        for j in cand:
            if used >= K_ST:
                break
            st = self.data[self.codes[j]]
            ok = (idx >= 0) & (idx < len(st["tss"]))
            ii = np.clip(idx, 0, len(st["tss"]) - 1)
            t = st["tss"][ii].astype(float)
            hs = st["hs"][ii].astype(float)
            t[~ok | ~np.isfinite(t) | ~(np.nan_to_num(hs, nan=0.0) >= 10)] = np.nan
            if np.isfinite(t).sum() == 0:
                continue
            a_s, s_s = self.geo.get(self.codes[j], (0.0, 0.0))
            th = ii + self.h0
            v = t + LAPSE * dz[j] + _delta(st, ii, th, aspect, slope, self.k, self.c) \
                - _delta(st, ii, th, a_s, s_s, self.k, self.c)
            w = math.exp(-d[j] / 15000.0) * math.exp(-abs(dz[j]) / 400.0)
            m = np.isfinite(v)
            acc[m] += w * v[m]
            ws[m] += w
            used += 1
        out = np.where(ws > 0, acc / np.maximum(ws, 1e-12), np.nan)
        return np.minimum(out, 0.0)


def aktivieren(quelle: Quelle, runs, log=print):
    """App-Funktionen im Prozess erweitern: TSS-Spalte in jede Hang-Wetterdatei, SNOWPACK mit MEAS_TSS."""
    from variant_a import forcing, snowpack_runner
    by_id = {r["id"]: r for r in runs}
    orig_smet = forcing.hourly_to_smet
    orig_ini = snowpack_runner.write_ini

    def smet(pid, lat, lon, elev, hourly, dst, slope=0.0):
        p = orig_smet(pid, lat, lon, elev, hourly, dst, slope=slope)
        r = by_id.get(pid)
        if r is None:
            return p
        lines = Path(dst).read_text().splitlines()
        i0 = lines.index("[DATA]") + 1
        ts = [ln.split()[0] for ln in lines[i0:]]
        hrs = [int((datetime.strptime(t[:16], "%Y-%m-%dT%H:%M").replace(tzinfo=timezone.utc) - Z.EPOCH)
                   .total_seconds() // 3600) for t in ts]
        tss = quelle.reihe(r["lat"], r["lon"], r["elev"], r.get("aspect") or 0.0, r.get("slope") or 0.0, hrs)
        tss = _luecken(tss, 3)
        for k_, ln in enumerate(lines):
            if ln.startswith("fields"):
                lines[k_] = ln + " TSS"
        for k_, v in zip(range(i0, len(lines)), tss):
            lines[k_] = lines[k_] + (" -999" if not np.isfinite(v) else f" {v + 273.15:.2f}")
        Path(dst).write_text("\n".join(lines) + "\n")
        STAT["stunden"] += len(tss)
        STAT["mit_tss"] += int(np.isfinite(tss).sum())
        STAT["hänge"] += 1
        return p

    def ini(*a, **kw):
        res = orig_ini(*a, **kw)
        p = a[0]
        f = Path(a[1]) / f"{kw.get('name') or p['id']}.ini"
        if f.exists():
            t = f.read_text()
            t = t.replace("MEAS_TSS = FALSE", "MEAS_TSS = TRUE").replace("CHANGE_BC = FALSE",
                                                                         f"CHANGE_BC = TRUE\nTHRESH_CHANGE_BC = {THRESH_CHANGE_BC}")
            if "TSS::filter1" not in t:
                t = t.replace("[FILTERS]", "[FILTERS]\nTSS::filter1 = min_max\nTSS::arg1::min = 200\nTSS::arg1::max = 274")
            f.write_text(t)
        return res

    forcing.hourly_to_smet = smet
    snowpack_runner.write_ini = ini
    log(f"  IMIS-TSS aktiv für {len(by_id)} Hänge (MEAS_TSS, CHANGE_BC, Schwelle {THRESH_CHANGE_BC} °C)")


def _luecken(a, n):
    """Lücken bis n Stunden linear füllen, längere bleiben ohne Messung."""
    a = np.asarray(a, float).copy()
    m = np.isfinite(a)
    if m.sum() < 2:
        return a
    i = np.arange(len(a))
    fill = np.interp(i, i[m], a[m])
    last = np.where(m, i, -10 ** 9)
    np.maximum.accumulate(last, out=last)
    nxt = np.where(m, i, 10 ** 9)
    nxt = np.minimum.accumulate(nxt[::-1])[::-1]
    gap = (nxt - last - 1)
    ok = ~m & (gap <= n) & (last >= 0) & (nxt < 10 ** 9)
    a[ok] = fill[ok]
    return a


T0, T1 = datetime(2020, 8, 1, tzinfo=timezone.utc), datetime(2027, 7, 1, tzinfo=timezone.utc)   # fest: ein Cache für alle


def vorbereiten(cache: Path, log=print, kc=(0.03, 1.25)):
    """Stationen laden (ganzer Zeitraum, einmal im Cache), Geometrie, Hang-Parameter -> Quelle.
    kc: (k, c) aus der Eichung an den Hangstationen (stufen_tss_zyklen.md); None = neu eichen."""
    t0, t1 = T0, T1
    data, h0 = Z.lade(cache, t0, t1, log)
    if kc is None:
        k, _ = Z.eiche_k(data, h0, log)
        c = Z.C_HANG
    else:
        k, c = kc
    geo = geometrie(data, log)
    return Quelle(data, h0, k, c, geo)
