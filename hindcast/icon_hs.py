#!/usr/bin/env python3
"""ICON-Schneehöhe an den SLF-Profilen (Vorschlag 9): was ein Nachbau ohne SNOWPACK als Schneehöhe hätte.

Open-Meteo Historical Forecast, Variable snow_depth, Modelle icon_d2 und icon_seamless, an der
Profilkoordinate, zur vollen Stunde vor der Profilzeit. Je Tag ein Abruf mit allen Profilen
dieses Tages. Ergebnis: {profil_id: {"icon_d2": cm, "icon_seamless": cm}}.

  python hindcast/icon_hs.py --profiles "data/profiles_*.jsonl" --out data/icon_hs.json
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from collections import defaultdict

import requests

MODELS = ("icon_d2", "icon_seamless")
URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"


def main(a):
    by_day = defaultdict(list)
    for f in sorted({x for p in a.profiles for x in glob.glob(p)}):
        for line in open(f, encoding="utf-8"):
            p = json.loads(line)
            if p.get("t") and p.get("lat") is not None:
                by_day[p["t"][:10]].append(p)
    out, n_fail = {}, 0
    days = sorted(by_day)
    print(f"{sum(len(v) for v in by_day.values())} Profile an {len(days)} Tagen", flush=True)
    for k, d in enumerate(days, 1):
        ps = by_day[d]
        for j in range(0, len(ps), 50):
            part = ps[j:j + 50]
            q = {"latitude": ",".join(f"{p['lat']:.4f}" for p in part),
                 "longitude": ",".join(f"{p['lon']:.4f}" for p in part),
                 "hourly": "snow_depth", "models": ",".join(MODELS), "timezone": "UTC",
                 "start_date": d, "end_date": d}
            js = None
            for attempt in range(6):
                try:
                    r = requests.get(URL, params=q, timeout=120)
                    if r.status_code == 200:
                        js = r.json()
                        break
                    if attempt == 0:
                        print(f"  {d}: HTTP {r.status_code} {r.text[:120]}", flush=True)
                except Exception as e:
                    if attempt == 0:
                        print(f"  {d}: {type(e).__name__}", flush=True)
                time.sleep(15 * (attempt + 1))
            if js is None:
                n_fail += len(part)
                continue
            js = js if isinstance(js, list) else [js]
            for p, res in zip(part, js):
                h = res.get("hourly") or {}
                hr = int(p["t"][11:13]) if len(p["t"]) >= 13 else 12
                v = {}
                for m in MODELS:
                    arr = h.get(f"snow_depth_{m}") or []
                    x = arr[hr] if hr < len(arr) else None
                    v[m] = None if x is None else round(100.0 * x, 1)
                v["grid_elev"] = res.get("elevation")
                out[p["id"]] = v
        if k % 50 == 0 or k == len(days):
            print(f"  {k}/{len(days)} Tage, {len(out)} Profile", flush=True)
        time.sleep(a.pause)
    with open(a.out, "w") as f:
        json.dump(out, f)
    have = {m: sum(1 for v in out.values() if v.get(m) is not None) for m in MODELS}
    print(f"-> {a.out}: {len(out)} Profile, mit Wert {have}, fehlgeschlagen {n_fail}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pause", type=float, default=0.3)
    main(ap.parse_args())
