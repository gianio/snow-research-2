#!/usr/bin/env python3
"""Externe Feld-Datenpunkte aus dem Secret FIELD_POINTS an eine Profil-Datei anhängen.

Das Secret enthält nur abgeleitete Punkte (Datum, Koordinate, Höhe, Exposition, Neigung, Schneeart), ohne
Personen und ohne Text, als gzip + base64. Nichts davon liegt im (öffentlichen) Repo; ins Log kommt nur die Anzahl.
Mit --replace ersetzt die Datei die Profile (nur Feldpunkte rechnen), sonst wird angehängt.

  python hindcast/field_points.py --start 2024-09-01 --end 2025-07-01 --out data/profiles_2024.jsonl [--replace]
"""
import argparse, base64, gzip, json, os

PREFIX = "fp_"


def load(env="FP_DATA"):
    raw = os.environ.get(env, "").strip()
    if not raw:
        raise SystemExit("Secret FIELD_POINTS fehlt")
    out = []
    for l in gzip.decompress(base64.b64decode(raw)).decode().splitlines():
        if not l.strip():
            continue
        p = json.loads(l)
        pid = str(p["id"])
        p["id"] = PREFIX + (pid.split("_", 1)[1] if "_" in pid else pid)
        p["kind"] = "field"
        out.append(p)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--replace", action="store_true")
    a = ap.parse_args()
    pts = [p for p in load() if a.start <= p["t"][:10] < a.end]
    with open(a.out, "w" if a.replace else "a", encoding="utf-8") as f:
        for p in pts:
            f.write(json.dumps({**p, "layers": [], "hs": None}, ensure_ascii=False) + "\n")
    print(f"Feldpunkte {'geschrieben' if a.replace else 'angehängt'}: {len(pts)}")
