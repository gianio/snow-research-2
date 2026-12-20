#!/usr/bin/env python3
"""Wie viele SF-Oberflächenmeldungen liegen in einem Ausschnitt und Zeitfenster? Nur Anzahlen.

Die Meldungen kommen aus den Secrets SF1.. (surf_obs.py) und werden nicht ausgegeben: weder Orte noch
Zeiten einzelner Meldungen, nur Summen je Winter, je Monat und für das gewählte Fenster.

  python hindcast/sf_abdeckung.py --bounds 2757000,1191000,2781000,1215000 --start 2026-12-09 --end 2026-12-15
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import surf_obs as SO  # noqa: E402


def main(a):
    from pyproj import Transformer
    e0, n0, e1, n1 = (float(x) for x in a.bounds.split(","))
    tr = Transformer.from_crs(4326, 2056, always_xy=True)
    obs = SO.load()
    season = lambda t: int(t[:4]) if int(t[5:7]) >= 9 else int(t[:4]) - 1  # noqa: E731
    inbox = []
    for r in obs:
        E, N = tr.transform(r["lon"], r["lat"])
        if e0 <= E <= e1 and n0 <= N <= n1:
            inbox.append(r)
    win = [r for r in obs if a.start <= r["t"][:10] <= a.end]
    both = [r for r in inbox if a.start <= r["t"][:10] <= a.end]
    sides = lambda rs: {s: sum(1 for r in rs if r.get(s)) for s in ("north", "south", "flat")}  # noqa: E731
    print(f"SF-Meldungen gesamt: {len(obs)}")
    print("  je Winter: " + ", ".join(f"{s}/{(s + 1) % 100:02d}: {n}" for s, n in sorted(Counter(season(r['t']) for r in obs).items())))
    print(f"  letzte Meldung: Monat {max(r['t'][:7] for r in obs)}")
    print(f"im Ausschnitt (alle Zeiten): {len(inbox)}")
    print("  je Winter: " + ", ".join(f"{s}/{(s + 1) % 100:02d}: {n}" for s, n in sorted(Counter(season(r['t']) for r in inbox).items())))
    print("  je Monat: " + ", ".join(f"{m}: {n}" for m, n in sorted(Counter(r['t'][:7] for r in inbox).items())))
    print(f"im Zeitfenster {a.start}..{a.end} (ganze Schweiz): {len(win)}")
    print(f"im Ausschnitt UND im Zeitfenster: {len(both)}, Expositionen {sides(both)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bounds", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    main(ap.parse_args())
