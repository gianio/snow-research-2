#!/usr/bin/env python3
"""Gipfelbuch-Datenpunkte aus dem Secret GIPFELBUCH_POINTS an eine Profil-Datei anhängen.

Das Secret enthält nur abgeleitete Punkte (Datum, Koordinate, Höhe, Exposition, Neigung, Schneeart), ohne
Autoren und ohne Text, als gzip + base64. Nichts davon liegt im (öffentlichen) Repo; ins Log kommt nur die Anzahl.

  python hindcast/gb_points.py --start 2024-09-01 --end 2025-07-01 --append data/profiles_2024.jsonl
"""
import argparse, base64, gzip, json, os

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="GB_POINTS")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--append", required=True)
    a = ap.parse_args()
    raw = os.environ.get(a.env, "").strip()
    if not raw:
        raise SystemExit("Secret GIPFELBUCH_POINTS fehlt")
    pts = [json.loads(l) for l in gzip.decompress(base64.b64decode(raw)).decode().splitlines() if l.strip()]
    pts = [p for p in pts if a.start <= p["t"][:10] < a.end]
    with open(a.append, "a", encoding="utf-8") as f:
        for p in pts:
            f.write(json.dumps({**p, "layers": [], "hs": None}, ensure_ascii=False) + "\n")
    print(f"Gipfelbuch-Punkte angehängt: {len(pts)}")
