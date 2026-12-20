"""Gemessene Oberflächentemperatur (IMIS, Infrarot TSS) als zusätzliche Merkmale – und der Test, ob sie hilft.

Daten: SLF IMIS (measurement-data.slf.ch, CC BY 4.0), alle Stationen mit Schneehöhe und TSS (Typ SNOW_FLAT),
Halbstundenwerte -> Stundenwerte. Die Stationen stehen flach; die Werte sagen also nicht, wie warm ein Hang
war, sondern wie die Nacht in der Gegend war (klar und kalt oder bedeckt) und ob die Oberfläche getaut hat.

Je Ziel: bis 3 Stationen im Umkreis von 40 km und höchstens 800 m Höhenunterschied, Gewicht nach Distanz und
Höhe; Temperaturen mit -6.5 K/km auf die Höhe des Ziels. Merkmale (Präfix im.):
    tss_jetzt, ta_jetzt, tss_ta_jetzt          zur Meldestunde
    tss_min_18h, tss_max_24h                   kälteste Stunde der letzten 18 h, wärmste der letzten 24 h
    h_tau_24h, h_seit_tau                      Stunden mit TSS > -0.5 °C (24 h), Stunden seit der letzten
    wieder_gefroren                            in 24 h getaut und jetzt unter -1 °C
    tss_ta_min_24h                             stärkste Abstrahlung (TSS - Luft) der letzten 24 h
    dist_km, dz_m                              zur nächsten Station

Test (stufen_tss.md): Stufenmodell ohne / mit diesen Merkmalen auf denselben Zielen, Zeit-Blöcke über Kreuz
und jeder ganze Winter; Bootstrap über Testtage; je Klasse.
"""
from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

META = "https://measurement-data.slf.ch/imis/stations.csv"
DATA = "https://measurement-data.slf.ch/imis/data/by_station/{c}.csv"
TAIL = 24_000_000                 # Bytes vom Dateiende (~7 Winter Halbstundenwerte)
EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)
LAPSE = -0.0065
R_KM, DZ_MAX, K = 40.0, 800.0, 3
NAMEN = ["tss_jetzt", "ta_jetzt", "tss_ta_jetzt", "tss_min_18h", "tss_max_24h", "h_tau_24h", "h_seit_tau",
         "wieder_gefroren", "tss_ta_min_24h"]


def _get(url, headers=None, tries=4, timeout=180):
    import requests
    for k in range(tries):
        try:
            r = requests.get(url, headers=headers or {}, timeout=timeout)
            if r.status_code in (200, 206):
                return r
            if r.status_code == 404:
                return None
        except Exception:                              # noqa: BLE001
            pass
        time.sleep(5 * (k + 1))
    return None


def stationen():
    r = _get(META)
    out = []
    import csv
    for p in list(csv.reader(r.content.decode("utf-8", "replace").splitlines()))[1:]:
        if len(p) >= 8 and p[7].strip() == "SNOW_FLAT":
            out.append({"code": p[1], "lon": float(p[4]), "lat": float(p[5]), "elev": float(p[6])})
    return out


def _parse(text, h0, n):
    """CSV -> Stundenarrays TSS, TA (NaN wo fehlend), Index = Stunden seit EPOCH - h0."""
    lines = text.splitlines()
    head = None
    tss = np.full(n, np.nan, np.float32)
    ta = np.full(n, np.nan, np.float32)
    for k, line in enumerate(lines):
        if line.startswith("station_code"):
            head = line.split(",")
            continue
        if head is None or k == 0:
            continue
        p = line.split(",")
        if len(p) != len(head):
            continue
        d = p[head.index("measure_date")]
        if len(d) < 16 or d[14:16] != "00":            # nur volle Stunden
            continue
        try:
            t = datetime.strptime(d[:16], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        i = int((t - EPOCH).total_seconds() // 3600) - h0
        if not 0 <= i < n:
            continue
        for arr, col in ((tss, "TSS_30MIN_MEAN"), (ta, "TA_30MIN_MEAN")):
            if col in head:
                v = p[head.index(col)]
                if v not in ("", "NaN", "nan"):
                    try:
                        arr[i] = float(v)
                    except ValueError:
                        pass
    return tss, ta


def lade(cache: Path, t0: datetime, t1: datetime, log=print):
    """{code: (meta, tss[h], ta[h])} für [t0, t1); lokal zwischengespeichert."""
    cache.mkdir(parents=True, exist_ok=True)
    h0 = int((t0 - EPOCH).total_seconds() // 3600)
    n = int((t1 - t0).total_seconds() // 3600)
    out = {}
    sts = stationen()
    for k, s in enumerate(sts):
        f = cache / f"{s['code']}_{h0}_{n}.npz"
        if f.exists():
            d = np.load(f)
            tss, ta = d["tss"], d["ta"]
        else:
            url = DATA.format(c=s["code"])
            r = _get(url, headers={"Range": f"bytes=-{TAIL}"})
            if r is None:
                continue
            text = r.content.decode("utf-8", "replace")
            if not text.startswith("station_code"):
                hd = _get(url, headers={"Range": "bytes=0-600"})
                if hd is None:
                    continue
                text = hd.content.decode("utf-8", "replace").splitlines()[0] + "\n" + text
            tss, ta = _parse(text, h0, n)
            np.savez_compressed(f, tss=tss, ta=ta)
        if np.isfinite(tss).sum() > 24 * 30:
            out[s["code"]] = (s, tss, ta)
        if k % 25 == 0:
            log(f"  IMIS {k + 1}/{len(sts)} Stationen, mit TSS: {len(out)}")
    return out, h0


def _rolling(x, w, fn):
    """fn über das Fenster [i-w+1, i] (NaN-tolerant), gleiche Länge wie x."""
    from numpy.lib.stride_tricks import sliding_window_view
    pad = np.concatenate([np.full(w - 1, np.nan, x.dtype), x])
    v = sliding_window_view(pad, w)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return fn(v, axis=1)


def stunden_merkmale(tss, ta):
    """Merkmale je Stunde einer Station (ohne Höhenkorrektur)."""
    tau = (tss > -0.5).astype(np.float32)
    tau[np.isnan(tss)] = np.nan
    h_tau = _rolling(tau, 24, np.nansum)
    idx = np.where(tau == 1, np.arange(len(tss)), -10 ** 9)
    last = np.maximum.accumulate(idx)
    h_seit = np.minimum(np.arange(len(tss)) - last, 240).astype(np.float32)
    mn18 = _rolling(tss, 18, np.nanmin)
    mx24 = _rolling(tss, 24, np.nanmax)
    d = tss - ta
    dmin = _rolling(d, 24, np.nanmin)
    wieder = ((h_tau > 0) & (tss < -1.0)).astype(np.float32)
    wieder[np.isnan(tss)] = np.nan
    return np.stack([tss, ta, d, mn18, mx24, h_tau, h_seit, wieder, dmin], 1)


T_SPALTEN = (0, 1, 3, 4)          # Temperaturen (auf die Höhe des Ziels umrechnen)


def zuordnen(rows, xy, data, h0, log=print):
    """Je Zeile {name: wert} der gewichteten Stationsmerkmale (oder None, wenn keine Station passt)."""
    from pyproj import Transformer
    from scipy.spatial import cKDTree
    from .auswertung import _hours
    tr = Transformer.from_crs(4326, 2056, always_xy=True)
    codes = sorted(data)
    S = np.array([tr.transform(data[c][0]["lon"], data[c][0]["lat"]) for c in codes])
    Z = np.array([data[c][0]["elev"] for c in codes])
    F = {c: stunden_merkmale(data[c][1], data[c][2]) for c in codes}
    tree = cKDTree(S)
    out = [None] * len(rows)
    n_ok = 0
    for i, r in enumerate(rows):
        if np.isnan(xy[i, 0]):
            continue
        h = int(_hours(r)) - h0                       # _hours: Stunden seit 2000-01-01 = EPOCH
        z = float(r["terrain"]["elev"])
        d, j = tree.query(xy[i], k=min(8, len(codes)), distance_upper_bound=R_KM * 1000)
        acc, ws, near = np.zeros(len(NAMEN)), np.zeros(len(NAMEN)), None
        used = 0
        for dd, jj in zip(np.atleast_1d(d), np.atleast_1d(j)):
            if not np.isfinite(dd) or used >= K:
                continue
            dz = z - Z[jj]
            if abs(dz) > DZ_MAX:
                continue
            f = F[codes[jj]]
            if not 0 <= h < len(f):
                continue
            v = f[h].astype(float).copy()
            if np.isnan(v[0]):
                continue
            v[list(T_SPALTEN)] += LAPSE * dz
            w = math.exp(-dd / 15000.0) * math.exp(-abs(dz) / 400.0)
            m = ~np.isnan(v)
            acc[m] += w * v[m]
            ws[m] += w
            used += 1
            if near is None:
                near = (dd / 1000.0, dz)
        if used:
            vals = np.where(ws > 0, acc / np.maximum(ws, 1e-12), np.nan)
            o = {k: float(x) for k, x in zip(NAMEN, vals)}
            o["dist_km"], o["dz_m"] = near
            out[i] = o
            n_ok += 1
    log(f"  IMIS-Merkmale: {n_ok} von {len(rows)} Zielen mit Station (<= {R_KM:.0f} km, <= {DZ_MAX:.0f} m)")
    return out


def test(rows, out: Path, cache: Path, log=print, budget_min=150.0):
    """Stufenmodell ohne / mit IMIS-TSS auf denselben Zielen -> stufen_tss.md."""
    from . import modell as MD
    from . import pruefung as P
    from . import schema as S
    from .auswertung import koordinaten
    t_start = time.time()
    rows = [r for r in rows if r.get("grob") in S.LERN]
    seasons = sorted({r["season"] for r in rows})
    t0 = datetime(seasons[0], 9, 1, tzinfo=timezone.utc)
    t1 = datetime(seasons[-1] + 1, 7, 1, tzinfo=timezone.utc)
    data, h0 = lade(cache, t0, t1, log)
    xy = koordinaten(rows, log)
    feats = zuordnen(rows, xy, data, h0, log)
    rows = [dict(r, imis=f) for r, f in zip(rows, feats) if f is not None]
    log(f"  Test auf {len(rows)} Zielen mit Station")
    A = P.aufteilungen(rows)
    plan = [("zeit", f, tr, te) for f, tr, te in A.get("zeit", [])] + \
           [("winter", f, tr, te) for f, tr, te in A.get("winter", [])]
    res, weg = {}, []
    for name, f, tr, te in plan:
        el = (time.time() - t_start) / 60
        if res and el + el / len(res) > budget_min:
            weg.append(f"{name} {f}")
            continue
        te = [r for r in te if r.get("grob") in S.LERN]
        y = [r["grob"] for r in te]
        m0 = MD.trainiere(tr, ohne=("im.",))
        m1 = MD.trainiere(tr)
        p0 = [x["grob"] for x in MD.vorhersage(m0, te, tor=False)]
        p1 = [x["grob"] for x in MD.vorhersage(m1, te, tor=False)]
        res[(name, f)] = {"ohne": P.scores(y, p0), "mit": P.scores(y, p1), "n": len(te),
                          "ci": P.bootstrap(te, p0, p1, n=300) if name == "zeit" else None}
        log(f"  TSS {name} {f}: ohne {res[(name, f)]['ohne']['_j']:+.3f}, mit {res[(name, f)]['mit']['_j']:+.3f}")
    L = ["# Gemessene Oberflächentemperatur (IMIS) im Stufenmodell", "",
         "Nur Kennzahlen. Gleiche Ziele (nur solche mit IMIS-Station ≤ 40 km und ≤ 800 m Höhenunterschied), "
         "gleiche Aufteilungen; einziger Unterschied: die IMIS-Merkmale (Präfix im.).", "",
         f"- Stationen mit TSS: {len(data)}; Ziele mit Station: {len(rows)}", "",
         "| Fold | Test | ohne IMIS | mit IMIS | Unterschied | 95 % |", "|---|---:|---:|---:|---:|---:|"]
    for (n, f), v in res.items():
        ci = f"[{P._s(v['ci'][0])}, {P._s(v['ci'][1])}]" if v["ci"] else "–"
        L.append(f"| {n} {f} | {v['n']} | {P._s(v['ohne']['_j'])} | {P._s(v['mit']['_j'])} | "
                 f"**{P._s(v['mit']['_j'] - v['ohne']['_j'])}** | {ci} |")
    L += ["", "## Je Klasse (Mittel aller Folds, Treffer − Fehlalarm)", "",
          "| | " + " | ".join(S.GROB_DE[c] for c in S.LERN) + " |", "|---|" + "---:|" * len(S.LERN)]
    for k, t in (("ohne", "ohne IMIS"), ("mit", "mit IMIS")):
        L.append(f"| {t} | " + " | ".join(P._s(float(np.nanmean([v[k][c]["j"] for v in res.values()])))
                                          for c in S.LERN) + " |")
    if weg:
        L += ["", "Ausgelassen (Zeitbudget): " + ", ".join(weg)]
    L += ["", f"Rechenzeit {(time.time() - t_start) / 60:.0f} min. Quelle: SLF IMIS, CC BY 4.0.", ""]
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "stufen_tss.md").write_text("\n".join(L) + "\n", encoding="utf-8")
