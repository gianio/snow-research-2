#!/usr/bin/env python3
"""Schneeklassen-Engine (snow-mapper-v17/snowclass) gegen die SLF-Beobachterprofile.

Die Engine rechnet an jedem Profilort (50-m-Ausschnitt, eigene MeteoSwiss-Stationen)
vom 1. September bis zur Beobachtungszeit und gibt die Klasse aus dem Regelwerk;
verglichen wird mit der Oberflächenklasse, die sds_profiles.py aus dem Profil liest
(slf_profiles.observed: powder / crust / hard / wet / faceted / thin / none).

  run     python hindcast/snowclass_check.py run --model-dir model --season 2025 \\
              --profiles data/profiles_2025.jsonl --shard 0/4 --out out/rows_2025_0.jsonl
  report  python hindcast/snowclass_check.py report --rows "out/rows_*.jsonl" --out report.md

Datenschutz: Die Profildaten sind nicht öffentlich. rows_*.jsonl enthält Profil-IDs und
Zeiten und wird im Workflow nur verschlüsselt abgelegt; report.md und summary.json
enthalten ausschliesslich zusammengefasste Zahlen (keine IDs, Orte, Zeitpunkte).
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

# Modellklasse -> beobachtete Oberflächenklasse (streng: genau eine)
MAIN = {"fresh_powder": "powder", "compact": "hard", "firn": "wet", "breakable_crust": "crust",
        "wind_pressed": "hard", "wet_snow": "wet", "hard_ice": "crust", "snow_free": "none"}
# grosszügig: was ein Beobachter für diese Oberfläche auch sagen könnte
ACCEPT = {"powder": {"fresh_powder"}, "faceted": {"fresh_powder", "compact"},
          "crust": {"breakable_crust", "hard_ice"}, "wet": {"wet_snow", "firn"},
          "hard": {"compact", "wind_pressed", "hard_ice"}, "none": {"snow_free"},
          "thin": {"snow_free"}}
OBS = ["powder", "faceted", "hard", "crust", "wet", "thin", "none"]
MODEL = ["fresh_powder", "compact", "firn", "breakable_crust", "wind_pressed", "wet_snow", "hard_ice",
         "snow_free"]
LABEL = {"fresh_powder": "Powder", "compact": "Kompakt", "firn": "Firn", "breakable_crust": "Bruchharsch",
         "wind_pressed": "Windgepr.", "wet_snow": "Nass", "hard_ice": "Hart/Eis", "snow_free": "Schneefrei"}


def season_start(season: int) -> datetime:
    return datetime(season, 9, 1, tzinfo=timezone.utc)


# ------------------------------------------------------------------ run


def cmd_run(a):
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from pyproj import Transformer
    from snowclass import sites as S

    profs = [json.loads(x) for x in open(a.profiles, encoding="utf-8")]
    profs = [p for p in profs if p.get("t") and p.get("lat") is not None and p.get("lon") is not None]
    if a.max:
        profs = profs[:a.max]
    tr = Transformer.from_crs(4326, 2056, always_xy=True)
    sites = []
    for p in profs:
        t = datetime.fromisoformat(p["t"])
        t = t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)
        s = S.Site(id=p["id"], lat=p["lat"], lon=p["lon"], t=t, elev=p.get("elev"),
                   aspect=p.get("aspect"), slope=p.get("slope"))
        s.E, s.N = tr.transform(s.lon, s.lat)
        if 2480000 < s.E < 2840000 and 1070000 < s.N < 1300000:
            sites.append(s)
    groups = S._groups(sites)
    k, n = (int(x) for x in a.shard.split("/"))
    mine = groups[k::n]
    print(f"Winter {a.season}: {len(sites)} Profile, {len(groups)} Gruppen, Teil {k}/{n}: "
          f"{sum(len(g) for g in mine)} Profile in {len(mine)} Gruppen", flush=True)
    obs = {p["id"]: p for p in profs}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(a.out, "w", encoding="utf-8") as fo:
        for i, g in enumerate(mine, 1):
            try:
                res = S.run_group(g, season_start(a.season), Path(a.cache), log=lambda *x: None)
            except Exception as e:                       # eine Gruppe stoppt nicht alles
                print(f"  Gruppe {i}: {type(e).__name__}", flush=True)
                res = [{"id": s.id, "error": type(e).__name__} for s in g]
            for r in res:
                p = obs[r["id"]]
                r["obs"] = {"surface": p.get("surface"), "hs": p.get("hs"), "elev": p.get("elev"),
                            "aspect": p.get("aspect"), "slope": p.get("slope"), "kind": p.get("kind"),
                            "powder_cm": p.get("powder_cm")}
                r["season"] = a.season
                fo.write(json.dumps(r) + "\n")
            print(f"  Gruppe {i}/{len(mine)}: {len(g)} Profile, {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------ report


def _band(z):
    if z is None:
        return "?"
    return "<1500" if z < 1500 else "1500-2000" if z < 2000 else "2000-2500" if z < 2500 else ">2500"


def _sector(asp, slope):
    if slope is not None and slope < 10:
        return "flach"
    if asp is None:
        return "?"
    return ["N", "O", "S", "W"][int(((asp + 45) % 360) // 90)]


def _pct(x, n):
    return f"{100 * x / n:.0f} %" if n else "–"


def evaluate(rows, cell="best"):
    """Zählt pro Profil: Klasse, Treffer streng/grosszügig, Gruppen."""
    out = []
    for r in rows:
        o = (r.get("obs") or {}).get("surface")
        m = r.get(cell) or {}
        if o not in OBS or not m.get("class"):
            continue
        mc = m["class"]
        strict = MAIN.get(mc) == o or (o == "thin" and (mc == "snow_free" or (m.get("hs") or 99) < 20))
        lenient = mc in ACCEPT.get(o, set()) or strict
        ob = r["obs"]
        month = int(r["t"][5:7])
        out.append({"season": r["season"], "obs": o, "model": mc, "rule": m.get("rule"), "strict": strict,
                    "lenient": lenient, "band": _band(ob.get("elev") or m.get("elev")),
                    "sector": _sector(ob.get("aspect"), ob.get("slope")), "month": month,
                    "hs_obs": ob.get("hs"), "hs_mod": m.get("hs"), "conf": m.get("conf", 0.0),
                    "kind": ob.get("kind")})
    return out


def table_rate(ev, key, title):
    by = defaultdict(list)
    for e in ev:
        by[e[key]].append(e)
    lines = [f"\n### {title}\n", "| | n | streng | grosszügig |", "|---|---:|---:|---:|"]
    for k in sorted(by, key=str):
        v = by[k]
        lines.append(f"| {k} | {len(v)} | {_pct(sum(e['strict'] for e in v), len(v))} | "
                     f"{_pct(sum(e['lenient'] for e in v), len(v))} |")
    return lines


def cmd_report(a):
    rows = [json.loads(x) for f in sorted(glob.glob(a.rows)) for x in open(f, encoding="utf-8")]
    sys.path.insert(0, str(Path(a.model_dir).resolve())) if a.model_dir else None
    rule_names = {}
    if a.model_dir:
        from snowclass.rulebook import RULES
        rule_names = {r.id: f"{r.group}{r.id} {r.name}" for r in RULES}
    n_all = len(rows)
    n_err = sum(1 for r in rows if "error" in r)
    errs = Counter(r["error"] for r in rows if "error" in r)
    ev = evaluate(rows, "best")
    ev_near = evaluate(rows, "near")
    n = len(ev)
    L = ["# Schneeklassen-Engine gegen SLF-Beobachterprofile", "",
         "Nur zusammengefasste Zahlen. Profildaten und Einzelergebnisse liegen ausschliesslich "
         "verschlüsselt vor.", "",
         f"- Profile im Lauf: **{n_all}**, ohne Ergebnis: {n_err} "
         f"({', '.join(f'{k}: {v}' for k, v in errs.most_common(4)) or '–'})",
         f"- mit beobachteter Oberflächenklasse und Modellklasse: **{n}**", ""]
    if not n:
        Path(a.out).write_text("\n".join(L), encoding="utf-8")
        return
    strict = sum(e["strict"] for e in ev)
    lenient = sum(e["lenient"] for e in ev)
    obs_count = Counter(e["obs"] for e in ev)
    majority = obs_count.most_common(1)[0]
    recalls = {o: sum(e["strict"] for e in ev if e["obs"] == o) / c for o, c in obs_count.items() if c >= 10}
    balanced = sum(recalls.values()) / len(recalls) if recalls else 0
    sn = sum(e["strict"] for e in ev_near)
    L += ["## Gesamt", "",
          "| Mass | Wert |", "|---|---:|",
          f"| Treffer streng (Klasse ↔ Beobachtung 1:1) | **{_pct(strict, n)}** |",
          f"| Treffer grosszügig (was ein Beobachter auch sagen könnte) | {_pct(lenient, n)} |",
          f"| Ausgewogene Trefferquote (Mittel der Kategorien, n ≥ 10) | {100 * balanced:.0f} % |",
          f"| Vergleich: immer «{majority[0]}» raten | {_pct(majority[1], n)} |",
          f"| Vergleich: immer zufällig nach Häufigkeit | "
          f"{100 * sum((c / n) ** 2 for c in obs_count.values()):.0f} % |",
          f"| nur die nächste Zelle statt der bestpassenden | {_pct(sn, len(ev_near))} |", ""]
    # Verwechslung
    L += ["## Verwechslungstabelle (Zeilen: beobachtet, Spalten: Modell)", "",
          "| beobachtet | n | " + " | ".join(LABEL[m] for m in MODEL) + " | Treffer |",
          "|---|---:|" + "---:|" * len(MODEL) + "---:|"]
    for o in OBS:
        v = [e for e in ev if e["obs"] == o]
        if not v:
            continue
        c = Counter(e["model"] for e in v)
        L.append(f"| {o} | {len(v)} | " + " | ".join(str(c.get(m, 0)) for m in MODEL) +
                 f" | {_pct(sum(e['strict'] for e in v), len(v))} |")
    # pro Regel
    by_rule = defaultdict(list)
    for e in ev:
        by_rule[e["rule"]].append(e)
    L += ["", "## Pro Regel (welche Regel entschied, und wie oft lag sie richtig)", "",
          "| Regel | n | streng | grosszügig | häufigste Beobachtung |", "|---|---:|---:|---:|---|"]
    for rid, v in sorted(by_rule.items(), key=lambda kv: -len(kv[1])):
        top = Counter(e["obs"] for e in v).most_common(2)
        L.append(f"| {rule_names.get(rid, rid)} | {len(v)} | {_pct(sum(e['strict'] for e in v), len(v))} | "
                 f"{_pct(sum(e['lenient'] for e in v), len(v))} | "
                 + ", ".join(f"{k} {_pct(c, len(v))}" for k, c in top) + " |")
    # Konfidenz
    L += ["", "### Nach Konfidenz der Engine", "", "| Konfidenz | n | streng |", "|---|---:|---:|"]
    for lo, hi in [(0, .1), (.1, .3), (.3, .6), (.6, 1.01)]:
        v = [e for e in ev if lo <= e["conf"] < hi]
        L.append(f"| {lo:.1f}–{min(hi, 1):.1f} | {len(v)} | {_pct(sum(e['strict'] for e in v), len(v))} |")
    L += table_rate(ev, "season", "Nach Winter (Startjahr)")
    L += table_rate(ev, "band", "Nach Höhe")
    L += table_rate(ev, "sector", "Nach Exposition")
    L += table_rate(ev, "month", "Nach Monat")
    L += table_rate(ev, "kind", "Nach Profilart")
    # Schneehöhe
    hs = [(e["hs_obs"], e["hs_mod"]) for e in ev if e["hs_obs"] is not None and e["hs_mod"] is not None]
    if hs:
        import numpy as np
        o_, m_ = np.array(hs, float).T
        d = m_ - o_
        L += ["", "## Schneehöhe (Modell − Profil)", "",
              f"n = {len(hs)}, Mittel {d.mean():+.0f} cm, mittlerer Betrag {np.abs(d).mean():.0f} cm, "
              f"Median {np.median(d):+.0f} cm, Korrelation {np.corrcoef(o_, m_)[0, 1]:.2f}", "",
              "| Höhe | n | Mittel | mittl. Betrag |", "|---|---:|---:|---:|"]
        for b in ["<1500", "1500-2000", "2000-2500", ">2500"]:
            v = [(e["hs_obs"], e["hs_mod"]) for e in ev if e["band"] == b and e["hs_obs"] is not None
                 and e["hs_mod"] is not None]
            if v:
                oo, mm = np.array(v, float).T
                L.append(f"| {b} | {len(v)} | {(mm - oo).mean():+.0f} cm | {np.abs(mm - oo).mean():.0f} cm |")
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    summary = {"n": n, "strict": strict / n, "lenient": lenient / n, "balanced": balanced,
               "majority": majority[1] / n, "recall": recalls, "n_runs": n_all, "n_error": n_err}
    Path(a.out).with_suffix(".json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"{n} Profile verglichen: streng {100 * strict / n:.0f} %, grosszügig {100 * lenient / n:.0f} %")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model-dir", required=True)
    r.add_argument("--season", type=int, required=True)
    r.add_argument("--profiles", required=True)
    r.add_argument("--shard", default="0/1")
    r.add_argument("--max", type=int)
    r.add_argument("--cache", default="data/snowclass_cache")
    r.add_argument("--out", required=True)
    p = sub.add_parser("report")
    p.add_argument("--rows", required=True)
    p.add_argument("--model-dir")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
