#!/usr/bin/env python3
"""Community-Meldungen als Lernziel (Vorschlag 4): die Saison-Historie der App
(community_hist.json im Zustand des Live-Laufs, variant_a/community.py) ins
Profilformat dieses Hindcasts bringen.

Jede Meldung mit Klasse (Pulver, kein Schnee, nass, Kruste, abgeblasen = hart)
wird ein "Profil" ohne Schichten: Ort, Höhe, Exposition, Neigung, Zeit und
die Klasse als `surface`. run_model.py ordnet sie wie SLF-Profile einem
virtuellen Hang zu und rechnet die Merkmale nach; der RF lernt dann auch aus
Meldungen. Gewicht (Bestätigungen, Vertrauen) und Holdout kommen mit, damit
das Training sie getrennt werten kann (z. B. nur Meldungen mit Gewicht >= 1).

  python hindcast/community_labels.py --hist state/community_hist.json \\
      --out data/profiles_community_2026.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import Counter


def convert(hist):
    out = []
    for rid, r in sorted(hist.get("rows", {}).items()):
        if not r.get("lab") or r.get("lat") is None or not r.get("t"):
            continue
        out.append({"id": f"c:{rid}", "t": r["t"] + (":00" if len(r["t"]) == 16 else ""),
                    "lat": r["lat"], "lon": r["lon"], "elev": r.get("elev"),
                    "aspect": r.get("aspect"), "slope": r.get("slope"), "hs": None,
                    "place": "", "kind": "community", "scaled": False,
                    "surface": r["lab"], "powder_cm": r.get("rep_cm") if r["lab"] == "powder" else None,
                    "layers": [], "source": "community", "report_kind": r.get("kind"),
                    "w": r.get("w"), "holdout": r.get("holdout"), "uid_h": r.get("uid_h"),
                    # was die App damals zeigte (zum Vergleich, nicht als Merkmal)
                    "app_mod": r.get("mod"), "app_rules": r.get("mod_rules"), "app_rf": r.get("mod_rf")})
    return out


def main(a):
    recs = []
    for f in a.hist:
        h = json.load(open(f, encoding="utf-8"))
        recs += convert(h)
        print(f"{f}: Saison {h.get('season')}, {len(h.get('rows', {}))} Meldungen")
    with open(a.out, "w", encoding="utf-8") as fo:
        for r in recs:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    c = Counter(r["surface"] for r in recs)
    print(f"-> {a.out}: {len(recs)} Meldungen mit Klasse {dict(c)}, "
          f"Autoren {len({r['uid_h'] for r in recs})}, Holdout {sum(bool(r['holdout']) for r in recs)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hist", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
