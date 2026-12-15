#!/usr/bin/env python3
"""Schneeklassen-Engine (snow-mapper-v17/snowclass) gegen die beobachteten Schneeoberflächen (SF).

Die Oberflächenmeldungen (SLF Pro, «Schneeoberfläche – Beschaffenheit», je Meldung Nord / Süd /
flach) liegen nur in den Secrets SF1..SFn (surf_obs.py). Für jede Meldung und genannte Exposition
rechnet die Engine einen Hang in der Nähe der Koordinate: Nord = 35° Nord, Süd = 35° Süd,
flach = eben, in einem 1-km-Ausschnitt mit 50 m, vom 1. September bis zur Meldezeit, mit
gemessenem MeteoSwiss-Wetter. Verglichen wird die Klasse aus dem Regelwerk mit der Kategorie.

  setup   python hindcast/snowclass_check.py setup                  # nur Anzahlen je Winter (JSON)
  run     python hindcast/snowclass_check.py run --model-dir model --season 2025 --shard 0/3 \\
              --out out/rows_2025_0.jsonl
  report  python hindcast/snowclass_check.py report --model-dir model --rows "rows/*.jsonl" --out bericht.md

Datenschutz: Die Meldungen sind nicht öffentlich. Ins Log und in den Bericht kommen nur Anzahlen
und Anteile, nie Orte, Zeiten oder einzelne Meldungen. rows_*.jsonl (Ergebnis je Meldung) legt der
Workflow nur verschlüsselt ab.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

OBS = ["LOOSE_NEW_SNOW", "LOOSE_FACETS", "SURFACE_HOAR_SMALL", "SURFACE_HOAR_LARGE", "HARD", "BREAKABLE",
       "UNEVEN", "MOIST"]
OBS_DE = {"LOOSE_NEW_SNOW": "locker (Neuschnee)", "LOOSE_FACETS": "locker (kantig)",
          "SURFACE_HOAR_SMALL": "Oberflächenreif klein", "SURFACE_HOAR_LARGE": "Oberflächenreif gross",
          "HARD": "tragfähig", "BREAKABLE": "brüchig", "UNEVEN": "unregelmässig (Wind)", "MOIST": "feucht"}
# streng: was die Engine für diese Beobachtung sagen sollte
STRICT = {"LOOSE_NEW_SNOW": {"fresh_powder"},
          "LOOSE_FACETS": {"fresh_powder"},
          "SURFACE_HOAR_SMALL": {"fresh_powder", "compact"},
          "SURFACE_HOAR_LARGE": {"fresh_powder", "compact"},
          "HARD": {"compact", "hard_ice"},
          "BREAKABLE": {"breakable_crust"},
          "UNEVEN": {"wind_pressed", "hard_ice"},
          "MOIST": {"wet_snow", "firn"}}
# grosszügig: was ein Beobachter für dieselbe Oberfläche auch hätte wählen können
LENIENT = {"LOOSE_NEW_SNOW": {"fresh_powder"},
           "LOOSE_FACETS": {"fresh_powder", "compact"},
           "SURFACE_HOAR_SMALL": {"fresh_powder", "compact"},
           "SURFACE_HOAR_LARGE": {"fresh_powder", "compact"},
           "HARD": {"compact", "hard_ice", "wind_pressed", "firn"},
           "BREAKABLE": {"breakable_crust", "wind_pressed"},
           "UNEVEN": {"wind_pressed", "hard_ice", "compact"},
           "MOIST": {"wet_snow", "firn"}}
# grob: drei Gruppen, wie man am Hang zuerst unterscheidet
COARSE_OBS = {"LOOSE_NEW_SNOW": "locker", "LOOSE_FACETS": "locker", "SURFACE_HOAR_SMALL": "locker",
              "SURFACE_HOAR_LARGE": "locker", "HARD": "fest", "BREAKABLE": "fest", "UNEVEN": "fest",
              "MOIST": "nass"}
COARSE_MOD = {"fresh_powder": "locker", "compact": "fest", "firn": "nass", "breakable_crust": "fest",
              "wind_pressed": "fest", "wet_snow": "nass", "hard_ice": "fest", "snow_free": "aper"}
MODEL = ["fresh_powder", "compact", "firn", "breakable_crust", "wind_pressed", "wet_snow", "hard_ice", "snow_free"]
LABEL = {"fresh_powder": "Powder", "compact": "Kompakt", "firn": "Firn", "breakable_crust": "Bruchharsch",
         "wind_pressed": "Windgepr.", "wet_snow": "Nass", "hard_ice": "Hart/Eis", "snow_free": "Schneefrei"}
SIDES = {"north": (0.0, 35.0), "south": (180.0, 35.0), "flat": (None, 0.0)}


def season_of(t: str) -> int:
    return int(t[:4]) if int(t[5:7]) >= 9 else int(t[:4]) - 1


def load_obs():
    import surf_obs as SO
    return SO.load()


# ------------------------------------------------------------------ setup


def cmd_setup(a):
    obs = load_obs()
    by = Counter(season_of(r["t"]) for r in obs)
    seasons = sorted(s for s, n in by.items() if n >= a.min_obs)
    print(json.dumps({"seasons": seasons, "counts": {str(k): v for k, v in sorted(by.items())}}))


# ------------------------------------------------------------------ run


def cmd_run(a):
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from pyproj import Transformer
    import surf_obs as SO
    from snowclass_ext import sites as S

    obs = [r for r in load_obs() if season_of(r["t"]) == a.season]
    tr = Transformer.from_crs(4326, 2056, always_xy=True)
    sites, truth = [], {}
    for r in obs:
        t = datetime.fromisoformat(r["t"][:16]).replace(tzinfo=timezone.utc)
        E, N = tr.transform(r["lon"], r["lat"])
        if not (2480000 < E < 2840000 and 1070000 < N < 1300000):
            continue
        for side, (asp, sl) in SIDES.items():
            cat = r.get(side)
            if not cat or cat not in OBS:
                continue
            pid = SO.point_id(r, side)
            s = S.Site(id=pid, lat=r["lat"], lon=r["lon"], t=t, elev=None, aspect=asp, slope=sl)
            s.E, s.N = E, N
            sites.append(s)
            truth[pid] = (side, cat)
    if a.max:
        sites = sites[:a.max]
    groups = S._groups(sites)
    k, n = (int(x) for x in a.shard.split("/"))
    mine = groups[k::n]
    print(f"Winter {a.season}: {len(sites)} Ziele, {len(groups)} Gruppen, Teil {k}/{n}: "
          f"{sum(len(g) for g in mine)} Ziele in {len(mine)} Gruppen", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    start = datetime(a.season, 9, 1, tzinfo=timezone.utc)
    with open(a.out, "w", encoding="utf-8") as fo:
        for i, g in enumerate(mine, 1):
            try:
                res = S.run_group(g, start, Path(a.cache), log=lambda *x: None, patch=a.patch)
            except Exception as e:                       # eine Gruppe stoppt nicht alles
                print(f"  Gruppe {i}: {type(e).__name__}", flush=True)
                res = [{"id": s.id, "error": type(e).__name__} for s in g]
            for r in res:
                side, cat = truth[r["id"]]
                r.update({"side": side, "obs": cat, "season": a.season})
                fo.write(json.dumps(r) + "\n")
            print(f"  Gruppe {i}/{len(mine)}: {len(g)} Ziele, {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------ report


def _pct(x, n):
    return f"{100 * x / n:.0f} %" if n else "–"


def _band(z):
    return "?" if z is None else "<1500" if z < 1500 else "1500-2000" if z < 2000 else "2000-2500" if z < 2500 else ">2500"


def evaluate(rows, cell="best"):
    out = []
    for r in rows:
        m = r.get(cell) or {}
        if "error" in r or r.get("obs") not in OBS or not m.get("class"):
            continue
        o, mc = r["obs"], m["class"]
        out.append({"season": r["season"], "side": r["side"], "obs": o, "model": mc, "rule": m.get("rule"),
                    "strict": mc in STRICT[o], "lenient": mc in LENIENT[o],
                    "coarse": COARSE_MOD[mc] == COARSE_OBS[o], "conf": m.get("conf", 0.0),
                    "month": int(r["t"][5:7]), "band": _band(m.get("elev"))})
    return out


def _rate_table(ev, key, title, order=None):
    by = defaultdict(list)
    for e in ev:
        by[e[key]].append(e)
    keys = order or sorted(by, key=str)
    L = [f"\n### {title}\n", "| | n | streng | grosszügig | grob |", "|---|---:|---:|---:|---:|"]
    for k in keys:
        v = by.get(k)
        if v:
            L.append(f"| {k} | {len(v)} | {_pct(sum(e['strict'] for e in v), len(v))} | "
                     f"{_pct(sum(e['lenient'] for e in v), len(v))} | {_pct(sum(e['coarse'] for e in v), len(v))} |")
    return L


def cmd_report(a):
    rows = [json.loads(x) for f in sorted(glob.glob(a.rows)) for x in open(f, encoding="utf-8")]
    rule_names = {}
    if a.model_dir:
        sys.path.insert(0, str(Path(a.model_dir).resolve()))
        from snowclass.rulebook import RULES
        rule_names = {r.id: f"{r.group}{r.id} {r.name}" for r in RULES}
    errs = Counter(r["error"] for r in rows if "error" in r)
    ev, ev_near = evaluate(rows, "best"), evaluate(rows, "near")
    n = len(ev)
    L = ["# Schneeklassen-Engine gegen die beobachteten Schneeoberflächen (SF)", "",
         "Nur zusammengefasste Zahlen. Die Meldungen und die Ergebnisse je Meldung sind nicht öffentlich.", "",
         f"- Ziele (Meldung × Exposition) im Lauf: **{len(rows)}**, ohne Ergebnis: {sum(errs.values())}"
         + (f" ({', '.join(f'{k}: {v}' for k, v in errs.most_common(4))})" if errs else ""),
         f"- verglichen: **{n}** (Winter: {', '.join(f'{s}/{(s + 1) % 100:02d}: {c}' for s, c in sorted(Counter(e['season'] for e in ev).items()))})",
         "",
         "**Streng**: Die Engine nennt genau, was zur Beobachtung passt (locker → Powder, tragfähig → "
         "Kompakt/Hart, brüchig → Bruchharsch, Wind → Windgepresst/Hart, feucht → Nass/Firn, Reif → "
         "Powder/Kompakt). **Grosszügig**: Nachbarklassen, die ein Beobachter für dieselbe Oberfläche auch "
         "nennen könnte. **Grob**: nur locker / fest / nass.", ""]
    if not n:
        Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
        print("nichts verglichen")
        return
    oc = Counter(e["obs"] for e in ev)
    maj_o, maj_n = oc.most_common(1)[0]
    rec = {o: sum(e["strict"] for e in ev if e["obs"] == o) / c for o, c in oc.items() if c >= 20}
    bal = sum(rec.values()) / len(rec) if rec else 0.0
    coarse_maj = Counter(COARSE_OBS[e["obs"]] for e in ev).most_common(1)[0]
    L += ["## Gesamt", "", "| Mass | Wert |", "|---|---:|",
          f"| Treffer streng | **{_pct(sum(e['strict'] for e in ev), n)}** |",
          f"| Treffer grosszügig | {_pct(sum(e['lenient'] for e in ev), n)} |",
          f"| Treffer grob (locker / fest / nass) | {_pct(sum(e['coarse'] for e in ev), n)} |",
          f"| ausgewogen streng (Mittel der Kategorien mit n ≥ 20) | {100 * bal:.0f} % |",
          f"| Vergleich streng: immer die häufigste Beobachtung ({OBS_DE[maj_o]}) | {_pct(maj_n, n)} |",
          f"| Vergleich grob: immer «{coarse_maj[0]}» | {_pct(coarse_maj[1], n)} |",
          f"| nur die nächste Zelle statt des passenden Hangs (streng) | "
          f"{_pct(sum(e['strict'] for e in ev_near), len(ev_near))} |", ""]
    L += ["## Verwechslungstabelle (Zeilen: beobachtet, Spalten: Engine)", "",
          "| beobachtet | n | " + " | ".join(LABEL[m] for m in MODEL) + " | streng |",
          "|---|---:|" + "---:|" * len(MODEL) + "---:|"]
    for o in OBS:
        v = [e for e in ev if e["obs"] == o]
        if v:
            c = Counter(e["model"] for e in v)
            L.append(f"| {OBS_DE[o]} | {len(v)} | " + " | ".join(str(c.get(m, 0)) for m in MODEL)
                     + f" | {_pct(sum(e['strict'] for e in v), len(v))} |")
    by_rule = defaultdict(list)
    for e in ev:
        by_rule[e["rule"]].append(e)
    L += ["", "## Pro Regel (entscheidende Regel, wie oft passt sie zur Beobachtung)", "",
          "| Regel | n | streng | grosszügig | häufigste Beobachtungen |", "|---|---:|---:|---:|---|"]
    for rid, v in sorted(by_rule.items(), key=lambda kv: -len(kv[1])):
        top = Counter(e["obs"] for e in v).most_common(3)
        L.append(f"| {rule_names.get(rid, rid)} | {len(v)} | {_pct(sum(e['strict'] for e in v), len(v))} | "
                 f"{_pct(sum(e['lenient'] for e in v), len(v))} | "
                 + ", ".join(f"{OBS_DE[k]} {_pct(c, len(v))}" for k, c in top) + " |")
    L += ["", "### Nach Konfidenz der Engine", "", "| Konfidenz | n | streng | grosszügig |", "|---|---:|---:|---:|"]
    for lo, hi in [(0, .1), (.1, .3), (.3, .6), (.6, 1.01)]:
        v = [e for e in ev if lo <= e["conf"] < hi]
        L.append(f"| {lo:.1f}–{min(hi, 1):.1f} | {len(v)} | {_pct(sum(e['strict'] for e in v), len(v))} | "
                 f"{_pct(sum(e['lenient'] for e in v), len(v))} |")
    L += _rate_table(ev, "side", "Nach Exposition der Meldung", ["north", "south", "flat"])
    L += _rate_table(ev, "season", "Nach Winter (Startjahr)")
    L += _rate_table(ev, "month", "Nach Monat")
    L += _rate_table(ev, "band", "Nach Höhe des gerechneten Hangs")
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    Path(a.out).with_suffix(".json").write_text(json.dumps({
        "n": n, "strict": sum(e["strict"] for e in ev) / n, "lenient": sum(e["lenient"] for e in ev) / n,
        "coarse": sum(e["coarse"] for e in ev) / n, "balanced_strict": bal, "majority": maj_n / n,
        "recall_strict": rec, "errors": dict(errs)}, indent=1), encoding="utf-8")
    print(f"{n} verglichen: streng {100 * sum(e['strict'] for e in ev) / n:.0f} %, "
          f"grosszügig {100 * sum(e['lenient'] for e in ev) / n:.0f} %, grob {100 * sum(e['coarse'] for e in ev) / n:.0f} %")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup")
    s.add_argument("--min-obs", type=int, default=10)
    r = sub.add_parser("run")
    r.add_argument("--model-dir", required=True)
    r.add_argument("--season", type=int, required=True)
    r.add_argument("--shard", default="0/1")
    r.add_argument("--max", type=int)
    r.add_argument("--patch", type=int, default=21, help="Zellen je Seite des Ausschnitts (21 x 50 m)")
    r.add_argument("--cache", default="data/snowclass_cache")
    r.add_argument("--out", required=True)
    p = sub.add_parser("report")
    p.add_argument("--rows", required=True)
    p.add_argument("--model-dir")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"setup": cmd_setup, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
