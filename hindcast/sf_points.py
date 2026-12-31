#!/usr/bin/env python3
"""Beobachtete Schneeoberflächen (Secrets SF1..) als Modell-Ziele an eine Profil-Datei anhängen.

Je Beobachtung und genannter Exposition ein Ziel: Nord = Hang 35° Nord, Süd = 35° Süd, flach = 0°;
Höhe aus dem Copernicus-Höhenmodell am Koordinatenpunkt; Zeit auf die volle Stunde. Die Ziele tragen
KEINE Beobachtung (die Kategorie bleibt im Secret und wird erst in der Auswertung wieder gelesen).
Ins Log nur Anzahlen.

  python hindcast/sf_points.py --start 2024-09-01 --end 2025-07-01 --out data/profiles_2024.jsonl
"""
import argparse, json, sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import surf_obs as SO  # noqa: E402


def main(a):
    obs = [r for r in SO.load() if a.start <= r["t"][:10] < a.end]
    pts = []
    for r in obs:
        for side in ("north", "south", "flat"):
            if r[side]:
                pts.append((r, side))
    if not pts:
        print("SF-Ziele: 0")
        return
    import terrain_points as TP
    lat0 = int(np.floor(min(r["lat"] for r, _ in pts))); lat1 = int(np.floor(max(r["lat"] for r, _ in pts))) + 1
    lon0 = int(np.floor(min(r["lon"] for r, _ in pts))); lon1 = int(np.floor(max(r["lon"] for r, _ in pts))) + 1
    M = TP.Mosaic(lat0, lat1, lon0, lon1)
    n = 0
    with open(a.out, "a", encoding="utf-8") as f:
        for r, side in pts:
            rr, cc = M.rc(r["lat"], r["lon"])
            z = float(M.at(np.array([rr]), np.array([cc]))[0])
            if not np.isfinite(z):
                continue
            t = datetime.fromisoformat(r["t"][:16])
            t = (t + timedelta(minutes=30)).replace(minute=0)
            asp, sl, _ = SO.ASP[side]
            f.write(json.dumps({"id": SO.point_id(r, side), "t": t.isoformat(), "lat": r["lat"], "lon": r["lon"],
                                "elev": round(z), "aspect": asp, "slope": sl, "hs": None, "kind": "sf",
                                "layers": []}) + "\n")
            n += 1
    print(f"SF-Ziele angehängt: {n} (aus {len(obs)} Beobachtungen)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
