#!/usr/bin/env python3
"""Fallbeispiele als Modell-Ziele: Höhen-Transekte an einem Ort (control.json "case_points").

Je Fall: Ort (lat, lon), Zeiten (UTC), Höhen (m) und Expositionen; je Kombination ein Ziel mit der
angegebenen Höhe (der Hindcast wählt den Hang im passenden Höhenband). Die Ziele tragen keine Beobachtung,
nur Ort, Zeit, Höhe, Exposition; ausgewertet wird in ski_engine.py (Zeilen je Ziel, keine Meldungen).

  python hindcast/case_points.py --control hindcast/control.json --start 2026-09-01 --end 2027-07-01 \
      --out data/profiles_2026.jsonl
"""
import argparse
import json

ASP = {"n": (0.0, 35.0), "e": (90.0, 35.0), "s": (180.0, 35.0), "w": (270.0, 35.0), "f": (None, 0.0)}


def targets(case):
    for t in case["times"]:
        for z in case["elevs"]:
            for a in case["aspects"]:
                asp, sl = ASP[a]
                yield {"id": f"case_{case['name']}_{t[5:10].replace('-', '')}{t[11:13]}_{z}_{a}", "t": t,
                       "lat": case["lat"], "lon": case["lon"], "elev": z, "aspect": asp, "slope": sl,
                       "hs": None, "kind": "case", "layers": []}


def main(a):
    c = json.load(open(a.control, encoding="utf-8"))
    n = 0
    with open(a.out, "a", encoding="utf-8") as f:
        for case in c.get("case_points") or []:
            for p in targets(case):
                if a.start <= p["t"][:10] < a.end:
                    f.write(json.dumps(p) + "\n")
                    n += 1
    print(f"Fall-Ziele angehängt: {n}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
