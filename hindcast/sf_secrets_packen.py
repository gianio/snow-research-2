#!/usr/bin/env python3
"""SF-Oberflächenmeldungen (JSONL vom SLF) in Secret-Teile packen. Die Daten kommen NIE ins Repo.

Eingang: Dateien wie slf_snow_surface_condition_winter_2022-23_v2.jsonl
(Felder timestamp, lat, lon, snow_surface_north / _south / _flat).
Ausgang: Ordner mit <PRÄFIX>1.txt, <PRÄFIX>2.txt, ... (je < 48 KB, das Limit eines GitHub-Secrets),
im Format, das hindcast/surf_obs.py liest (Kopfzeile «#KAT|...», Zeilen «Zeit,lat,lon,N,S,flach», xz, base64).
Ausgabe auf dem Bildschirm: nur Anzahlen je Winter und eine Prüfsumme, keine Orte und Zeiten.

  python hindcast/sf_secrets_packen.py --out ~/sfx_secrets --prefix SFX daten/*.jsonl
  # dann je Teil:  gh secret set SFX1 -R gianio/snow-research-2 < ~/sfx_secrets/SFX1.txt   (usw.)
  # danach den Ordner löschen

Alle Winter eines Präfixes müssen in EINEM Lauf gepackt werden (ein Präfix = eine Datei). Ein neuer
Winter später: alle Dateien dieses Präfixes neu packen und alle Teile ersetzen, oder ein neues Präfix
(dann in surf_obs.PREFIXES und in den Workflows ergänzen).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import lzma
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import surf_obs as SO  # noqa: E402

CATS = list(SO.LEGENDE)              # Reihenfolge = Code
CHUNK = 45_000                        # Zeichen je Secret (Limit 48 KB)
SIDES = ("north", "south", "flat")


def season(t: str) -> str:
    y, m = int(t[:4]), int(t[5:7])
    s = y if m >= 9 else y - 1
    return f"{s}/{(s + 1) % 100:02d}"


def pack(files):
    rows, unknown = {}, Counter()
    for f in files:
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            codes = []
            for s in SIDES:
                v = r.get(f"snow_surface_{s}")
                if v is not None and v not in CATS:
                    unknown[v] += 1
                    v = None
                codes.append("" if v is None else str(CATS.index(v)))
            if not any(codes):
                continue
            k = SO.obs_key(r["timestamp"], r["lat"], r["lon"])
            key = (k[0], f"{k[1]:.5f}", f"{k[2]:.5f}")
            rows[key] = codes                       # gleiche Meldung zweimal -> einmal (wie surf_obs.load)
    lines = ["#" + "|".join(CATS)] + [",".join([*k, *v]) for k, v in sorted(rows.items())]
    blob = base64.b64encode(lzma.compress("\n".join(lines).encode(), preset=9 | lzma.PRESET_EXTREME)).decode()
    return blob, sorted(rows), unknown


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True, help="Ordner für die Teile (nicht im Repo!)")
    ap.add_argument("--prefix", default="SFX")
    a = ap.parse_args()
    out = Path(a.out).expanduser().resolve()
    repo = Path(__file__).resolve().parent.parent
    if repo in out.parents or out == repo:
        sys.exit("Ausgabe-Ordner liegt im Repo: bitte einen Ordner ausserhalb wählen")
    blob, keys, unknown = pack(a.files)
    parts = [blob[i:i + CHUNK] for i in range(0, len(blob), CHUNK)]
    if len(parts) > 20:
        sys.exit(f"{len(parts)} Teile: mehr als die 20, die surf_obs liest -> zweites Präfix verwenden")
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    for old in out.glob(f"{a.prefix}*.txt"):
        old.unlink()
    for i, p in enumerate(parts, 1):
        f = out / f"{a.prefix}{i}.txt"
        f.write_text(p)
        os.chmod(f, 0o600)
    # Rundreise: genau so lesen, wie es der Workflow tut
    env = {f"{a.prefix}{i}": p for i, p in enumerate(parts, 1)}
    old_env = dict(os.environ)
    os.environ.update(env)
    try:
        back = SO.load((a.prefix,))
    finally:
        os.environ.clear()
        os.environ.update(old_env)
    if len(back) != len(keys):
        sys.exit(f"Rundreise stimmt nicht: {len(keys)} gepackt, {len(back)} gelesen")
    cnt = Counter(season(k[0]) for k in keys)
    print("Dateien: " + ", ".join(Path(f).name for f in a.files))
    print(f"{len(keys)} Meldungen, {len(parts)} Teile ({a.prefix}1..{a.prefix}{len(parts)}), "
          f"{len(blob) / 1024:.0f} KB; Rundreise ok")
    print("je Winter: " + ", ".join(f"{k}: {v}" for k, v in sorted(cnt.items())))
    if unknown:
        print("unbekannte Kategorien (weggelassen): " + ", ".join(f"{k}: {v}" for k, v in unknown.items()))
    print(f"Prüfsumme: {hashlib.sha256(blob.encode()).hexdigest()[:16]}")
    print(f"Teile in: {out}")


if __name__ == "__main__":
    main()
