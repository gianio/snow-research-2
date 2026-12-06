#!/usr/bin/env python3
"""Braucht das Modell mehr Daten? -- Lernkurve und Obergrenze, gegen die SLF-Beobachter.

1. Lernkurve: jeder Winter einmal Test; trainiert auf 25 / 50 / 75 / 100 % der Profile der übrigen
   Winter (zufällige Auswahl, 3 Wiederholungen) und auf 1, 2 oder 3 ganzen Wintern. Steigt die Kurve
   am rechten Ende noch, helfen mehr Profile; ist sie flach, liegt die Grenze woanders (Eingänge,
   Beobachterrauschen). Random Forest wie ausgeliefert (200 Bäume, Blatt >= 10, balancierte Gewichte),
   ohne Kalibrierung -- es geht um die Steigung, nicht um den absoluten Wert.
   Zwei Eingänge: nur SNOWPACK (ausgeliefert) und nur Wetter (Nachbau).
2. Obergrenze: wie oft melden zwei Beobachter am selben Tag in der Nähe dieselbe Oberfläche
   (ml_v3.part_f) -- besser als die Beobachter unter sich kann kein Modell werden.

  python hindcast/lernkurve.py --model-dir model --profiles "data/profiles_*.jsonl" \
      --model-out "dl/out/model_c_kt_p120_*.jsonl" --out ml
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mehrwert as MW  # noqa: E402
import ml_v3  # noqa: E402
import surface_rf_train as T  # noqa: E402

FRACS = (0.25, 0.5, 0.75, 1.0)
REPS = 3


def fit_pred(X, y, tr, te):
    rf = T.rf_fit(X[tr], [y[i] for i in tr])
    return list(rf.predict(X[te]))


def curve(X, y, seas):
    ws = sorted(set(seas))
    rng = np.random.default_rng(0)
    res = {}
    for fr in FRACS:
        accs, bals, ns = [], [], []
        for _ in range(REPS if fr < 1.0 else 1):
            yt_all, yp_all = [], []
            for w in ws:
                tr = [i for i in range(len(y)) if seas[i] != w]
                te = [i for i in range(len(y)) if seas[i] == w]
                if fr < 1.0:
                    tr = list(rng.choice(tr, int(round(fr * len(tr))), replace=False))
                ns.append(len(tr))
                yp_all += fit_pred(X, y, tr, te)
                yt_all += [y[i] for i in te]
            a, b = MW.acc_bal(yt_all, yp_all)
            accs.append(a)
            bals.append(b)
        res[fr] = (np.mean(ns), np.mean(accs), np.mean(bals))
    by_k = {}
    for k in (1, 2, 3):
        accs, bals, ns = [], [], []
        for w in ws:
            others = [v for v in ws if v != w]
            te = [i for i in range(len(y)) if seas[i] == w]
            for combo in itertools.combinations(others, k):
                tr = [i for i in range(len(y)) if seas[i] in combo]
                yp = fit_pred(X, y, tr, te)
                a, b = MW.acc_bal([y[i] for i in te], yp)
                accs.append(a)
                bals.append(b)
                ns.append(len(tr))
        by_k[k] = (np.mean(ns), np.mean(accs), np.mean(bals))
    return res, by_k


def main(a):
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from variant_a import classify as cl
    D, _ = MW.load(a, cl)
    y, seas = D["y"], D["seas"]
    L = ["# Braucht das Modell mehr Daten?", "",
         f"{len(y)} SLF-Profile, 4 Winter, jeder einmal Test. Random Forest ohne Kalibrierung (es geht um die Steigung).", "",
         "## 1. Lernkurve: Anteil der Trainingsprofile", "",
         "| Anteil | Profile im Training | nur SNOWPACK: Treffer / balanc. | nur Wetter: Treffer / balanc. |", "|---|---|---|---|"]
    cs, ks = curve(D["S"], y, seas)
    cw, kw = curve(D["W"], y, seas)
    for fr in FRACS:
        L.append(f"| {fr:.0%} | {cs[fr][0]:.0f} | {cs[fr][1]:.3f} / {cs[fr][2]:.3f} | {cw[fr][1]:.3f} / {cw[fr][2]:.3f} |")
    L += ["", "## Ganze Winter im Training", "",
          "| Winter im Training | Profile | nur SNOWPACK: Treffer / balanc. | nur Wetter: Treffer / balanc. |", "|---|---|---|---|"]
    for k in (1, 2, 3):
        L.append(f"| {k} | {ks[k][0]:.0f} | {ks[k][1]:.3f} / {ks[k][2]:.3f} | {kw[k][1]:.3f} / {kw[k][2]:.3f} |")
    # Steigung am Ende: Gewinn je Verdopplung (50 % -> 100 %)
    for nm, c in (("nur SNOWPACK", cs), ("nur Wetter", cw)):
        L.append("")
        L.append(f"_{nm}: von 50 % auf 100 % der Profile (eine Verdopplung) {100 * (c[1.0][1] - c[0.5][1]):+.1f} Punkte Treffer, "
                 f"{100 * (c[1.0][2] - c[0.5][2]):+.1f} balanciert._")
    L.append("")
    profiles = {}
    for f in sorted({x for pat in a.profiles for x in glob.glob(pat)}):
        for line in open(f, encoding="utf-8"):
            p = json.loads(line)
            profiles[p["id"]] = p
    try:
        ml_v3.part_f(profiles, L)
    except Exception as e:
        L += [f"Obergrenze nicht berechnet: {type(e).__name__}: {e}", ""]
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "lernkurve.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--profiles", nargs="+", required=True)
    ap.add_argument("--model-out", required=True)
    ap.add_argument("--out", default="ml")
    main(ap.parse_args())
