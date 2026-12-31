#!/usr/bin/env python3
"""Gemessenes Wetter für den Hindcast (Vorschläge 5, 6, 7, 9).

1. Vorbereitung (einmal pro Lauf, Ergebnis im Actions-Cache):
     python hindcast/obs_hist.py prep --start 2022-08-25 --end 2026-07-02 --out obs/obs_hist.npz
   SwissMetNet (MeteoSchweiz OGD, Stundenwerte, Stationen ab --min-elev): Temperatur, Feuchte,
   Wind, Richtung, Globalstrahlung, Schneehöhe. IMIS (SLF, measurement-data.slf.ch, 30 min):
   Temperatur, Feuchte, Wind, Richtung, Schneehöhe, Oberflächentemperatur (Infrarot, TSS).
   Zeitstempel wie live (variant_a/obs.py): SMN-Stundenwert am Ende seiner Stunde, IMIS der
   Halbstundenwert, der um HH:30 endet, als Stunde HH:00.

2. Als Baustein im Modell (hindcast/experiments/obs_forcing.py kopiert diese Datei nach
   variant_a/obs_hist.py): overlay() legt die Messung Stunde für Stunde über den ICON-Antrieb
   eines Wetterpunkts, mit derselben Interpolation wie live (obs.interp_hour: höchstens 6
   Stationen im Umkreis von 40 km, Gewicht nach Distanz und Höhenunterschied, Temperatur mit
   -6.5 K/km auf die Referenzhöhe). Niederschlag bleibt ICON: CombiPrecip hält das OGD nur 14 Tage.
"""
from __future__ import annotations

import io
import math
import os
import sys
from datetime import datetime, timedelta

import numpy as np

QS = ["ta", "rh", "vw", "dw", "sw", "hs", "tss", "ilwr", "ts25", "ts50", "ts100", "rswr"]
SMN_META = "https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn/ogd-smn_meta_stations.csv"
SMN_URL = "https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn/{a}/ogd-smn_{a}_h_{kind}.csv"
SMN_COLS = {"ta": "tre200h0", "rh": "ure200h0", "vw": "fkl010h0", "dw": "dkl010h0",
            "sw": "gre000h0", "hs": "htoauths", "ilwr": "oli000h0"}
IMIS_META = "https://measurement-data.slf.ch/imis/stations.csv"
IMIS_URL = "https://measurement-data.slf.ch/imis/data/by_station/{c}.csv"
IMIS_COLS = {"ta": "TA_30MIN_MEAN", "rh": "RH_30MIN_MEAN", "vw": "VW_30MIN_MEAN", "dw": "DW_30MIN_MEAN",
             "hs": "HS", "tss": "TSS_30MIN_MEAN", "ts25": "TS25_30MIN_MEAN", "ts50": "TS50_30MIN_MEAN",
             "ts100": "TS100_30MIN_MEAN", "rswr": "RSWR_30MIN_MEAN"}
IMIS_TAIL = 10_000_000          # Bytes vom Dateiende: ~5 Jahre Halbstundenwerte

# wie variant_a/obs.py (main)
LAPSE = -0.0065
R_KM = 40.0
D0_KM = 3.0
K_NEAR = 6
DZ_SCALE = {"ta": 400.0, "rh": 400.0, "vw": 300.0, "dw": 300.0, "sw": 700.0}
DZ_MAX = {"ta": 700.0, "rh": 700.0, "vw": 500.0, "dw": 500.0, "sw": 1200.0}
VARMAP = {"temperature_2m": "ta", "relative_humidity_2m": "rh",
          "wind_speed_10m": "vw", "wind_direction_10m": "dw", "shortwave_radiation": "sw"}
NETS = {"ta": ("SMN", "IMIS"), "rh": ("SMN", "IMIS"), "vw": ("SMN", "IMIS"), "dw": ("SMN", "IMIS"),
        "sw": ("SMN",)}


def _num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


# ── 1. Vorbereitung ──────────────────────────────────────────────────────

def _get(url, headers=None, tries=5, timeout=120):
    import time
    import requests
    for k in range(tries):
        try:
            r = requests.get(url, headers=headers or {}, timeout=timeout)
            if r.status_code in (200, 206):
                return r
            if r.status_code == 404:
                return None
        except Exception:
            pass
        time.sleep(3 * (k + 1))
    return None


def _smn_stations(min_elev):
    r = _get(SMN_META)
    lines = r.content.decode("latin-1").splitlines()
    h = lines[0].split(";")
    ix = {k: h.index(k) for k in ("station_abbr", "station_height_masl",
                                  "station_coordinates_wgs84_lat", "station_coordinates_wgs84_lon")}
    out = []
    for ln in lines[1:]:
        c = ln.split(";")
        if len(c) < len(h):
            continue
        z, la, lo = (_num(c[ix["station_height_masl"]]), _num(c[ix["station_coordinates_wgs84_lat"]]),
                     _num(c[ix["station_coordinates_wgs84_lon"]]))
        if None in (z, la, lo) or z < min_elev:
            continue
        out.append({"code": c[ix["station_abbr"]].strip(), "net": "SMN", "lat": la, "lon": lo, "elev": z,
                    "type": "SMN"})
    return out


def _imis_stations():
    import csv
    r = _get(IMIS_META)
    out = []
    for row in csv.DictReader(io.StringIO(r.content.decode("utf-8"))):
        la, lo, z = _num(row.get("lat")), _num(row.get("lon")), _num(row.get("elevation"))
        if None in (la, lo, z):
            continue
        out.append({"code": row["station_code"].strip(), "net": "IMIS", "lat": la, "lon": lo, "elev": z,
                    "type": (row.get("station_type") or "").strip()})
    return out


def _fill_smn(st, t0, n, arr):
    for kind in ("historical_2020-2029", "recent", "now"):
        r = _get(SMN_URL.format(a=st["code"].lower(), kind=kind))
        if r is None:
            continue
        lines = r.content.decode("latin-1").splitlines()
        if not lines:
            continue
        h = lines[0].split(";")
        if "reference_timestamp" not in h:
            continue
        it = h.index("reference_timestamp")
        cols = {QS.index(q): h.index(c) for q, c in SMN_COLS.items() if c in h}
        for ln in lines[1:]:
            c = ln.split(";")
            try:
                t = datetime.strptime(c[it].strip(), "%d.%m.%Y %H:%M")
            except (ValueError, IndexError):
                continue
            k = int((t - t0).total_seconds() // 3600)
            if not 0 <= k < n:
                continue
            for qi, ci in cols.items():
                v = _num(c[ci]) if ci < len(c) else None
                if v is not None:
                    arr[qi, k] = v


def _fill_imis(st, t0, n, arr):
    url = IMIS_URL.format(c=st["code"])
    r = _get(url, headers={"Range": f"bytes=-{IMIS_TAIL}"})
    if r is None:
        return
    txt = r.content.decode("utf-8", "replace")
    if r.status_code == 206:
        head = _get(url, headers={"Range": "bytes=0-2000"})
        header = head.content.decode("utf-8", "replace").splitlines()[0] if head is not None else ""
        lines = txt.splitlines()[1:]                      # erste Zeile ist angeschnitten
        first = next((ln for ln in lines if ln.count(",") > 3), "")
        try:
            t_first = datetime.fromisoformat(first.split(",")[1][:19])
        except (ValueError, IndexError):
            t_first = t0
        if t_first > t0:                                  # reicht nicht zurück: ganze Datei
            r = _get(url)
            if r is None:
                return
            lines = r.content.decode("utf-8", "replace").splitlines()
            header, lines = lines[0], lines[1:]
    else:
        lines = txt.splitlines()
        header, lines = lines[0], lines[1:]
    h = header.split(",")
    if "measure_date" not in h:
        return
    it = h.index("measure_date")
    cols = {QS.index(q): h.index(c) for q, c in IMIS_COLS.items() if c in h}
    for ln in lines:
        c = ln.split(",")
        if len(c) <= it:
            continue
        try:
            t = datetime.fromisoformat(c[it][:19])
        except ValueError:
            continue
        if t.minute < 30:                 # live: der Halbstundenwert, der um HH:30 endet, gilt als HH:00
            continue
        k = int((t.replace(minute=0) - t0).total_seconds() // 3600)
        if not 0 <= k < n:
            continue
        for qi, ci in cols.items():
            v = _num(c[ci]) if ci < len(c) else None
            if v is not None:
                arr[qi, k] = v


def prep(a):
    from concurrent.futures import ThreadPoolExecutor
    t0 = datetime.fromisoformat(a.start)
    n = int((datetime.fromisoformat(a.end) - t0).total_seconds() // 3600) + 1
    sts = _smn_stations(a.min_elev) + _imis_stations()
    print(f"{len(sts)} Stationen ({sum(s['net'] == 'SMN' for s in sts)} SMN ab {a.min_elev} m, "
          f"{sum(s['net'] == 'IMIS' for s in sts)} IMIS), {n} Stunden ab {t0:%Y-%m-%d}", flush=True)
    data = np.full((len(sts), len(QS), n), np.nan, np.float32)

    def one(i):
        s = sts[i]
        try:
            (_fill_smn if s["net"] == "SMN" else _fill_imis)(s, t0, n, data[i])
        except Exception as e:                            # eine Station fehlt, nicht alle
            print(f"  {s['net']} {s['code']}: {type(e).__name__}: {e}", flush=True)
        return i

    with ThreadPoolExecutor(max_workers=8) as ex:
        for k, _ in enumerate(ex.map(one, range(len(sts))), 1):
            if k % 50 == 0 or k == len(sts):
                print(f"  {k}/{len(sts)} Stationen", flush=True)
    cov = np.isfinite(data).mean(axis=2)
    for q in QS:
        qi = QS.index(q)
        for net in ("SMN", "IMIS"):
            ii = [i for i, s in enumerate(sts) if s["net"] == net]
            print(f"  {net} {q}: {sum(cov[i, qi] > 0.3 for i in ii)} Stationen mit > 30 % der Stunden")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, data=data.astype(np.float16), t0=np.array(t0.isoformat()),
                        code=np.array([s["code"] for s in sts]), net=np.array([s["net"] for s in sts]),
                        type=np.array([s["type"] for s in sts]), lat=np.array([s["lat"] for s in sts]),
                        lon=np.array([s["lon"] for s in sts]), elev=np.array([s["elev"] for s in sts]),
                        qs=np.array(QS))
    print(f"-> {a.out} ({os.path.getsize(a.out) / 1e6:.0f} MB)")


# ── 2. Im Modell: Messung über den Antrieb legen ───────────────────────────

_D = {}


def load(path=None):
    path = path or os.environ.get("OBS_HIST_FILE")
    if path not in _D:
        if not path or not os.path.exists(path):
            raise RuntimeError(f"OBS_HIST_FILE fehlt oder existiert nicht ({path!r}) -- Experiment ohne Messung wäre die Basis")
        z = np.load(path, allow_pickle=False)
        _D[path] = {"t0": datetime.fromisoformat(str(z["t0"])), "data": z["data"],
                    "code": [str(x) for x in z["code"]], "net": [str(x) for x in z["net"]],
                    "type": [str(x) for x in z["type"]], "lat": z["lat"].astype(float),
                    "lon": z["lon"].astype(float), "elev": z["elev"].astype(float),
                    "qs": [str(x) for x in z["qs"]]}
    return _D[path]


def _km(lat1, lon1, lat2, lon2):
    return np.hypot((lon2 - lon1) * 111.2 * np.cos(np.radians((lat1 + lat2) / 2)), (lat2 - lat1) * 111.2)


def block(lat, lon, z_ref, times, qs=("ta", "rh", "vw", "dw", "sw"), D=None, exclude=None):
    """{q: [Wert oder None je Stunde]} an einem Punkt, wie obs.interp_hour (live).
    `times`: 'YYYY-MM-DDTHH:MM'. `exclude`: Stationscode, der nicht zählt (Stationstest)."""
    D = D or load()
    t0 = D["t0"]
    n_h = D["data"].shape[2]
    ks = np.array([int((datetime.fromisoformat(t[:16]) - t0).total_seconds() // 3600) for t in times])
    ok_t = (ks >= 0) & (ks < n_h)
    kk = np.clip(ks, 0, n_h - 1)
    d = _km(lat, lon, D["lat"], D["lon"])
    dz = z_ref - D["elev"]
    order = np.argsort(d)
    out = {}
    for q in qs:
        qi = D["qs"].index(q)
        sel = [i for i in order if d[i] <= R_KM and abs(dz[i]) <= DZ_MAX[q] and D["net"][i] in NETS[q]
               and D["code"][i] != exclude]
        if not sel:
            out[q] = [None] * len(times)
            continue
        V = D["data"][sel][:, qi, :][:, kk].astype(float)              # (stationen, stunden)
        V[:, ~ok_t] = np.nan
        valid = np.isfinite(V)
        use = valid & (np.cumsum(valid, axis=0) <= K_NEAR)
        w = 1.0 / (d[sel] ** 2 + D0_KM ** 2) * np.exp(-(dz[sel] / DZ_SCALE[q]) ** 2)
        W = np.where(use, w[:, None], 0.0)
        den = W.sum(axis=0)
        if q == "ta":
            V = V + LAPSE * dz[sel][:, None]
        Vz = np.where(use, V, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            if q == "dw":
                sx = (W * np.sin(np.radians(Vz))).sum(axis=0)
                sy = (W * np.cos(np.radians(Vz))).sum(axis=0)
                v = (np.degrees(np.arctan2(sx, sy)) + 360.0) % 360.0
            else:
                v = (W * Vz).sum(axis=0) / den
        if q == "rh":
            v = np.clip(v, 1.0, 100.0)
        if q in ("vw", "sw"):
            v = np.maximum(v, 0.0)
        out[q] = [None if den[j] <= 0 else round(float(v[j]), 2) for j in range(len(times))]
    return out


_SEEN = {"n": 0}


def overlay(h, w, vars_csv="ta,rh,vw,dw,sw"):
    """Messung über den Stundenblock `h` eines Wetterpunkts (wie obs.overlay live)."""
    if not h or not h.get("time"):
        return h
    want = [q for q in vars_csv.split(",") if q]
    ob = block(w["lat"], w["lon"], w["ref_elev"], h["time"], want)
    out = {k: (list(v) if isinstance(v, list) else v) for k, v in h.items()}
    n = {}
    for var, q in VARMAP.items():
        if q not in want:
            continue
        col = out.setdefault(var, [None] * len(out["time"]))
        for i, v in enumerate(ob[q]):
            if v is not None:
                col[i] = v
                n[q] = n.get(q, 0) + 1
    _SEEN["n"] += 1
    if _SEEN["n"] <= 3 or _SEEN["n"] % 25 == 0:
        share = ", ".join(f"{q} {n.get(q, 0) / len(h['time']):.0%}" for q in want)
        print(f"  OBS_HIST {w['id']}: gemessene Stunden {share}", flush=True)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prep")
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--min-elev", type=float, default=500.0)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "prep":
        prep(a)
    else:
        sys.exit(2)
