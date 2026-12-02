#!/usr/bin/env python3
"""Regel statt ML: Oberflächenklasse des Modells nachjustieren und gegen SLF-Profile prüfen.

Befund aus dem ML-Pilot: SNOWPACK allein nennt beobachteten Pulver zu ~50 % "kantig, locker"
und harte Oberflächen zu ~64 % ebenfalls "kantig". Ursache: SNOWPACK lässt nahe der Oberfläche
schnell aufbauende Umwandlung (FC) entstehen; Beobachter sprechen bei jungem, lockerem Schnee
noch von Pulver (DF), bei altem, gesetztem eher von hart.

Zwei Stellschrauben, angewendet auf die Modellschichten, bevor dieselbe Regel
(slf_profiles.observed) wie für die Beobachtung die Klasse bestimmt:
  A  junge Facetten: weiche (Härte <= 2), nicht verkrustete FC/FCxr/DH/SH-Schicht mit Alter < A Tagen
     (optional Dichte < D) zählt als DF (zerfallender Neuschnee)
  B  alte Facetten: solche Schicht mit Alter >= B Tagen zählt als RG mit Härte 3 (fühlt sich hart an)

Auswahl der Parameter nur auf den Trainingswintern (balancierte Treffer), Bericht auf dem Testwinter.

  python hindcast/surface_rule.py --model-dir model --profiles "data/profiles_*.jsonl" \
      --model-out "dl/out/model_ilwr_damped_*.jsonl" --train 2022/23,2023/24,2024/25 --test 2025/26 --out ml
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare as C  # noqa: E402

FACETS = {"FC", "FCxr", "DH", "SH"}


def season_of(t):
    y, m = int(t[:4]), int(t[5:7])
    s = y if m >= 9 else y - 1
    return f"{s}/{(s + 1) % 100:02d}"


def load(profiles, model_out):
    profs = {}
    for f in sorted({x for pat in profiles for x in glob.glob(pat)}):
        for line in open(f, encoding="utf-8"):
            p = json.loads(line)
            profs[p["id"]] = p
    cases, seen = [], set()
    for f in sorted(glob.glob(model_out)):
        for line in open(f, encoding="utf-8"):
            m = json.loads(line)
            p = profs.get(m["profile_id"])
            if not p or not p.get("surface") or m["profile_id"] in seen or m["model"].get("hs") is None:
                continue
            seen.add(m["profile_id"])
            ml = C.model_layers(m["model"])
            ages = [L.get("age_d") for L in m["model"]["layers"]]
            cases.append({"season": season_of(p["t"]), "obs": p["surface"], "hs": m["model"]["hs"],
                          "layers": ml, "ages": ages})
    return cases


def classify(sp, case, A, D, B):
    lay = []
    for L, age in zip(case["layers"], case["ages"]):
        form, hard = L["form"], L["hardness"]
        loose_fac = form in FACETS and not L["crust"] and (hard is None or hard <= 2.0)
        if loose_fac and age is not None:
            if A and age < A and (D is None or (L["rho"] or 0) < D):
                form = "DF"
            elif B and age >= B:
                form, hard = "RG", 3.0
        lay.append(sp.Layer(L["bottom"], L["top"], form, L["form2"], L["crust"], hard, L["wet"]))
    mp = sp.Profile(pid="m", t=None, lat=0, lon=0, hs=case["hs"])
    mp.layers = lay
    return sp.observed(mp)[0] or "none"


def score(y, p):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score
    return accuracy_score(y, p), balanced_accuracy_score(y, p)


def main(a):
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from variant_a import slf_profiles as sp
    cases = load(a.profiles, a.model_out)
    train = set(a.train.split(","))
    tr = [c for c in cases if c["season"] in train]
    te = [c for c in cases if c["season"] == a.test]
    grid = list(itertools.product([0, 2, 3, 5, 7, 10, 14], [None, 150, 200], [0, 10, 14, 21, 30]))
    grid = [g for g in grid if not (g[0] == 0 and g[1] is not None)]
    res = []
    for A, D, B in grid:
        ptr = [classify(sp, c, A, D, B) for c in tr]
        acc, bal = score([c["obs"] for c in tr], ptr)
        res.append((bal, acc, A, D, B))
    res.sort(key=lambda r: (r[0], r[1]), reverse=True)
    base = next(r for r in res if r[2] == 0 and r[4] == 0)
    best = res[0]
    best_a = max((r for r in res if r[4] == 0), key=lambda r: r[0])     # nur A (junge Facetten)

    def test_of(A, D, B):
        p = [classify(sp, c, A, D, B) for c in te]
        return p, score([c["obs"] for c in te], p)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    L = [f"# Oberflächenregel statt ML (Training {', '.join(sorted(train))}, Test {a.test})", "",
         f"{len(tr)} Trainings-, {len(te)} Testprofile mit beobachteter Oberflächenklasse.", "",
         "Parameter nur auf den Trainingswintern gewählt (balancierte Treffer). "
         "A = junge weiche Facetten unter A Tagen zählen als DF; D = nur unter dieser Dichte (kg/m3); "
         "B = weiche Facetten ab B Tagen zählen als hart.", "",
         "| Regel | A | D | B | Training Treffer / balanc. | Test Treffer / balanc. |", "|---|---|---|---|---|---|"]
    rows = [("SNOWPACK allein", base), ("nur junge Facetten (A, D)", best_a), ("beste Regel (A, D, B)", best)]
    preds = {}
    for name, r in rows:
        p, (ta, tb) = test_of(r[2], r[3], r[4])
        preds[name] = p
        L.append(f"| {name} | {r[2] or '–'} | {r[3] or '–'} | {r[4] or '–'} | {r[1]:.3f} / {r[0]:.3f} | {ta:.3f} / {tb:.3f} |")
    L += ["", "_Zum Vergleich ML-Pilot (gleicher Test): Random Forest 0.551 / 0.452, Klimatologie 0.363 / 0.231._", ""]
    # Stabilität: beste Regel je Winter
    L += ["Beste Regel je Winter (Treffer / balanc.; SNOWPACK allein in Klammern):", "",
          "| Winter | n | beste Regel | SNOWPACK allein |", "|---|---|---|---|"]
    for s in sorted({c["season"] for c in cases}):
        cs = [c for c in cases if c["season"] == s]
        y = [c["obs"] for c in cs]
        r1 = score(y, [classify(sp, c, best[2], best[3], best[4]) for c in cs])
        r0 = score(y, [classify(sp, c, 0, None, 0) for c in cs])
        L.append(f"| {s} | {len(cs)} | {r1[0]:.3f} / {r1[1]:.3f} | ({r0[0]:.3f} / {r0[1]:.3f}) |")
    cats = ["powder", "crust", "wet", "hard", "faceted", "thin", "none"]
    for name in ("SNOWPACK allein", "beste Regel (A, D, B)"):
        cm = Counter((c["obs"], q) for c, q in zip(te, preds[name]))
        L += ["", f"**{name}**, Test {a.test} (Zeilen beobachtet, % je Zeile)", "",
              "| beob. \\\\ Modell | " + " | ".join(cats) + " | n |", "|---" * (len(cats) + 2) + "|"]
        for o in cats:
            n = sum(cm[(o, q)] for q in cats)
            if n:
                L.append(f"| {o} | " + " | ".join(str(round(100 * cm[(o, q)] / n)) for q in cats) + f" | {n} |")
    L += ["", "Die 10 besten Kombinationen auf dem Training:", "", "| A | D | B | Training Treffer / balanc. |", "|---|---|---|---|"]
    for r in res[:10]:
        L.append(f"| {r[2] or '–'} | {r[3] or '–'} | {r[4] or '–'} | {r[1]:.3f} / {r[0]:.3f} |")
    (out / "surface_rule.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--profiles", nargs="+", required=True)
    ap.add_argument("--model-out", required=True)
    ap.add_argument("--train", required=True, help="Winter, kommagetrennt")
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
