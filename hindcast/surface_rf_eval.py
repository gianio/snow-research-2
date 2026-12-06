#!/usr/bin/env python3
"""Eingefrorenes Oberflächen-Modell auf neuen Profilen prüfen (z. B. Winter 2026/27, nie gesehen).

Rechnet genau wie die App: assess_ski_quality -> surface_rf_app.predict mit der eingefrorenen
Modelldatei (hindcast/frozen/). Vergleich: App-Label heute vs. App + Random Forest, je Monat
und gesamt, dazu die Zuverlässigkeit der angezeigten Wahrscheinlichkeit.

  python hindcast/surface_rf_eval.py --model-dir model --profiles "data/profiles_2026.jsonl" \
      --model-out "dl/out/model_*.jsonl" --frozen hindcast/frozen/surface_rf_raw.json.gz --out report
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import surface_rf_app as APP  # noqa: E402
from surface_rf_train import make_ts, season_of  # noqa: E402


def acc_bal(y, p):
    if not y:
        return None, None
    acc = sum(a == b for a, b in zip(y, p)) / len(y)
    rec = []
    for c in set(y):
        idx = [k for k, t in enumerate(y) if t == c]
        rec.append(sum(p[k] == c for k in idx) / len(idx))
    return acc, sum(rec) / len(rec)


def main(a):
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from variant_a import classify as cl
    model = APP.load(a.frozen)
    trained = set(model["meta"].get("trained_on", []))
    profiles = {}
    for f in sorted({x for pat in a.profiles for x in glob.glob(pat)}):
        for line in open(f, encoding="utf-8"):
            p = json.loads(line)
            profiles[p["id"]] = p
    rows, seen = [], set()
    for f in sorted({x for pat in a.model_out for x in glob.glob(pat)}):
        for line in open(f, encoding="utf-8"):
            m = json.loads(line)
            if m["profile_id"] not in seen:
                seen.add(m["profile_id"])
                rows.append(m)
    recs = []
    for m in rows:
        p = profiles.get(m["profile_id"])
        if not p or p.get("surface") not in APP.CLASSES:
            continue
        ts = make_ts(m["model"], False)
        q = cl.assess_ski_quality(ts) if ts["n"] else {"label": "no_snow", "total_hs_cm": 0.0}
        cls, proba = APP.predict(model, ts, q, m.get("run_elev"), m.get("run_slope"), m.get("run_aspect"),
                                 int(p["t"][5:7]))
        recs.append({"season": season_of(p["t"]), "month": p["t"][:7], "obs": p["surface"],
                     "app": APP.APP_TO_CLASS.get(q.get("label"), "?"), "rf": cls, "p": proba[cls]})
    seen_w = sorted({r["season"] for r in recs} & trained)
    L = [f"# Eingefrorenes Oberflächen-Modell auf neuen Profilen", "",
         f"Modell trainiert auf {', '.join(sorted(trained))}; hier {len(recs)} Profile mit Oberflächenklasse."]
    if seen_w:
        L += [f"**Achtung:** {', '.join(seen_w)} war im Training -- dort sind die Zahlen geschönt."]
    L += ["", "| Monat | n | App heute: Treffer / balanc. | App + Random Forest: Treffer / balanc. |", "|---|---|---|---|"]
    by = defaultdict(list)
    for r in recs:
        by[r["month"]].append(r)
    for mo in sorted(by):
        rs = by[mo]
        y = [r["obs"] for r in rs]
        a0, b0 = acc_bal(y, [r["app"] for r in rs])
        a1, b1 = acc_bal(y, [r["rf"] for r in rs])
        L.append(f"| {mo} | {len(rs)} | {a0:.2f} / {b0:.2f} | {a1:.2f} / {b1:.2f} |")
    y = [r["obs"] for r in recs]
    if recs:
        a0, b0 = acc_bal(y, [r["app"] for r in recs])
        a1, b1 = acc_bal(y, [r["rf"] for r in recs])
        L.append(f"| **gesamt** | {len(recs)} | {a0:.2f} / {b0:.2f} | {a1:.2f} / {b1:.2f} |")
        L += ["", "_Zum Vergleich in den Trainingswintern (jeder Winter einmal Test): App 0.45 / 0.29, "
              "App + Random Forest 0.49 / 0.36._", ""]
        for nm, key in (("App heute", "app"), ("App + Random Forest", "rf")):
            cm = Counter((r["obs"], r[key]) for r in recs)
            L += [f"**{nm}** (Zeilen beobachtet, % je Zeile)", "",
                  "| beob. \\\\ vorhergesagt | " + " | ".join(APP.CLASSES) + " | n |", "|---" * (len(APP.CLASSES) + 2) + "|"]
            for o in APP.CLASSES:
                n = sum(cm[(o, q)] for q in APP.CLASSES + ["?"])
                if n:
                    L.append(f"| {o} | " + " | ".join(str(round(100 * cm[(o, q)] / n)) for q in APP.CLASSES) + f" | {n} |")
            L.append("")
        L += ["**Zuverlässigkeit** (angezeigte Wahrscheinlichkeit der gewählten Klasse)", "",
              "| angezeigt | n | richtig |", "|---|---|---|"]
        for lo, hi in ((0, .4), (.4, .5), (.5, .6), (.6, .7), (.7, 1.01)):
            rs = [r for r in recs if lo <= r["p"] < hi]
            if rs:
                L.append(f"| {lo:.1f}–{min(hi, 1):.1f} | {len(rs)} | {sum(r['obs'] == r['rf'] for r in rs) / len(rs):.2f} |")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "surface_rf_eval.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    json.dump(recs, open(out / "surface_rf_eval.json", "w"))
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--profiles", nargs="+", required=True)
    ap.add_argument("--model-out", nargs="+", required=True)
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--out", default="report")
    main(ap.parse_args())
