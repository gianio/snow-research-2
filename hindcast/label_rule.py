#!/usr/bin/env python3
"""Vorschlag 1 + 4: neue Label-Regel für die SLF-Profile und Entscheidungsgewichte dazu, voll durchgerechnet.

Für jede Regel-Variante: Profile neu beschriftet, RF je Testwinter neu trainiert (kalibriert wie die App),
Entscheidungsgewichte nested (nur aus den Trainingswintern) mit drei Grenzen für den erlaubten Trefferverlust
(0, 1, 3 Punkte; 3 = heute). Kennzahlen mit 95 %-Intervall (Bootstrap über Tage):
Treffer, balanciert ohne none, Ski-richtig, Übereinstimmung zweier Beobachter, Zufall, «über Zufall»
((x - Zufall) / (1 - Zufall)), Erkennung je Klasse. Am Ende: Gewichte für die App (auf allen 4 Wintern
abgestimmt) und eine Empfehlung nach fester Regel.

  python hindcast/label_rule.py --model-dir model --profiles "data/profiles_*.jsonl" \
      --exp "dl/out/model_c_kt_p120_*.jsonl" --out ml
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kartenklasse as K  # noqa: E402
import kritik_eval as KE  # noqa: E402
import mehrwert as MW  # noqa: E402

CL = K.CL
VARIANTS = [("heute", {}),
            ("hart ab 1F", {"hard_min": 3.0}),
            ("weichere Schwellen", {"powder_min": 3.0, "crust_top": 2.0}),
            ("hart ab 1F + weichere Schwellen", {"hard_min": 3.0, "powder_min": 3.0, "crust_top": 2.0}),
            ("hart ab 1F + weichere Schwellen + Pulver/kantig zusammen",
             {"hard_min": 3.0, "powder_min": 3.0, "crust_top": 2.0, "merge_fac": True})]
LOSSES = (0.0, 0.01, 0.03)


def pct(x):
    return "–" if x is None or x != x else f"{100 * x:.1f}"


def ci_mean(days, vals):
    lo, hi = MW.boot(days, lambda jj: float(np.mean([vals[j] for j in jj])), n=400)
    return f"{100 * np.mean(vals):.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def bal(y, p, idx=None):
    idx = range(len(y)) if idx is None else idx
    r = [np.mean([p[i] == c for i in idx if y[i] == c]) for c in CL if c != "none" and any(y[i] == c for i in idx)]
    return float(np.mean(r)) if r else float("nan")


def loo_nested(Xa, y, seas):
    """P je Testwinter + je Testwinter die inneren Vorhersagen (für nested Gewichte)."""
    n = len(y)
    P = np.zeros((n, len(CL)))
    inner = {}
    for w in sorted(set(seas)):
        tr = [i for i in range(n) if seas[i] != w]
        te = [i for i in range(n) if seas[i] == w]
        P[te] = K.rf_calibrated(Xa, y, seas, tr, te)
        Pin, yin = [], []
        for v in sorted(set(seas[i] for i in tr)):
            tr2 = [i for i in tr if seas[i] != v]
            te2 = [i for i in tr if seas[i] == v]
            Pin.append(K.rf_calibrated(Xa, y, seas, tr2, te2))
            yin += [y[i] for i in te2]
        inner[w] = (np.vstack(Pin), yin, te)
    return P, inner


def main(a):
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from variant_a import classify as cl
    from variant_a import slf_profiles as sp
    prof = K.load_profiles(a.profiles)
    B, _ = K.load_exp(a.exp, prof, cl)
    ids = sorted(i for i in B if B[i]["ski6"])
    seas_all = {i: B[i]["seas"] for i in ids}
    S_all = K.X(B, ids, "S")
    pos = {i: k for k, i in enumerate(ids)}
    allp = [i for i in prof if prof[i].get("t") and prof[i].get("lat") is not None and prof[i].get("lon") is not None]
    pp = KE.pairs(allp, prof)
    rng = np.random.default_rng(0)
    byday = defaultdict(list)
    for i in allp:
        byday[prof[i]["t"][:10]].append(i)
    rnd = []
    for d, A in byday.items():
        if len(A) >= 2:
            for _ in range(min(20, len(A))):
                i, j = rng.choice(len(A), 2, replace=False)
                rnd.append((A[i], A[j]))
    L = ["# Vorschlag 1 + 4: Label-Regel und Entscheidungsgewichte, voll durchgerechnet", "",
         f"{len(ids)} SLF-Profile, 4 Winter, jeder einmal Test. RF kalibriert wie die App; Gewichte nested "
         f"(nur Trainingswinter). Beobachter-Paare: {len(pp)} (gleicher Tag, <= 5 km, <= 200 m, gleiche Expositionsgruppe). "
         "Intervalle: 95 %, Bootstrap über Tage. «über Zufall» = (x − Zufall) / (1 − Zufall).", ""]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for name, kw in VARIANTS:
        print(f"Variante {name} ...", flush=True)
        lab = {}
        for i in allp:
            lay = KE.to_layers(sp, prof[i].get("layers"))
            try:
                lab[i] = KE.observed_v(sp, lay, prof[i].get("hs"), **kw)[0] if (lay or prof[i].get("hs") is not None) else None
            except Exception:
                lab[i] = None
        ok = [k for k, i in enumerate(ids) if lab.get(i) in CL]
        sub = [ids[k] for k in ok]
        y = [lab[i] for i in sub]
        seas = [seas_all[i] for i in sub]
        days = [B[i]["day"] for i in sub]
        S = S_all[ok]
        P, inner = loo_nested(S, y, seas)
        pred0 = [CL[int(P[k].argmax())] for k in range(len(y))]
        preds = {}
        Wt = {}
        for loss in LOSSES:
            pw = [None] * len(y)
            for w, (Pin, yin, te) in inner.items():
                W = K.tune_weights(Pin, yin, max_acc_loss=loss) if loss > 0 else np.ones(len(CL))
                Wt[(loss, w)] = W
                for k in te:
                    pw[k] = CL[int((P[k] * W).argmax())]
            preds[loss] = pw
        ag = [(prof[i]["t"][:10], float(lab[i] == lab[j])) for i, j in pp if lab.get(i) and lab.get(j)]
        ch = float(np.mean([lab[i] == lab[j] for i, j in rnd if lab.get(i) and lab.get(j)]))
        obs = float(np.mean([v for _, v in ag]))
        lo, hi = MW.boot([d for d, _ in ag], lambda jj: float(np.mean([ag[j][1] for j in jj])), n=400)
        # Gewichte für die App: auf allen 4 Wintern (LOO-Wahrscheinlichkeiten) abgestimmt
        app_w = {loss: K.tune_weights(P, y, max_acc_loss=loss).round(2).tolist() if loss > 0 else [1.0] * len(CL)
                 for loss in LOSSES}
        res[name] = dict(y=y, days=days, preds=preds, pred0=pred0, obs=obs, obs_ci=(lo, hi), chance=ch, n_pairs=len(ag),
                         app_w=app_w, sub=sub, dist=Counter(y))
        (out / "label_rule.json").write_text(json.dumps({k: {"obs": v["obs"], "chance": v["chance"], "app_w": v["app_w"]}
                                                         for k, v in res.items()}, indent=1))
    # ── Tabellen ──
    L += ["## 1. Beobachter und Zufall je Regel", "",
          "| Regel | Klassen-Anteile % | 2 Beobachter | Zufall | Beobachter über Zufall |", "|---|---|---|---|---|"]
    for name, r in res.items():
        n = len(r["y"])
        ds = ", ".join(f"{c} {100 * r['dist'][c] / n:.0f}" for c in CL if r["dist"][c])
        L.append(f"| {name} | {ds} | {100 * r['obs']:.1f} [{100 * r['obs_ci'][0]:.1f}, {100 * r['obs_ci'][1]:.1f}] (n {r['n_pairs']}) | "
                 f"{100 * r['chance']:.1f} | {(r['obs'] - r['chance']) / (1 - r['chance']):.3f} |")
    L += ["", "## 2. Modell je Regel und Gewichts-Grenze", "",
          "Gewichte: «ohne» = keine; «≤1 P.» / «≤3 P.» = Gewichte, die balanciert maximieren und höchstens 1 bzw. 3 "
          "Punkte Treffer kosten (3 = heute in der App).", "",
          "| Regel | Gewichte | Treffer | balanc. ohne none | Ski-richtig | Treffer über Zufall | Anteil an Beobachtern |",
          "|---|---|---|---|---|---|---|"]
    best = []
    for name, r in res.items():
        y, days = r["y"], r["days"]
        for loss in LOSSES:
            p = r["preds"][loss]
            hit = [float(p[k] == y[k]) for k in range(len(y))]
            ski = [float(KE.cost(y[k], p[k]) <= 0.25) for k in range(len(y))]
            acc = float(np.mean(hit))
            b = bal(y, p)
            oc = (acc - r["chance"]) / (1 - r["chance"])
            lab_w = {0.0: "ohne", 0.01: "≤1 P.", 0.03: "≤3 P."}[loss]
            L.append(f"| {name} | {lab_w} | {ci_mean(days, hit)} | {pct(b)} | {ci_mean(days, ski)} | {oc:.3f} | {acc / r['obs']:.2f} |")
            best.append((name, loss, acc, b, oc, float(np.mean(ski))))
    L += ["", "## 3. Erkennung je Klasse (Gewichte ≤1 P.)", "",
          "| Regel | " + " | ".join(CL[:-1]) + " |", "|---|" + "---|" * (len(CL) - 1)]
    for name, r in res.items():
        y, p = r["y"], r["preds"][0.01]
        cells = []
        for c in CL[:-1]:
            s = [p[k] == c for k in range(len(y)) if y[k] == c]
            cells.append(f"{100 * np.mean(s):.0f} % (n {len(s)})" if s else "–")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L += ["", "## 4. Gewichte für die App (auf allen 4 Wintern abgestimmt)", "",
          "| Regel | Grenze | " + " | ".join(CL) + " |", "|---|---|" + "---|" * len(CL)]
    for name, r in res.items():
        for loss in LOSSES[1:]:
            L.append(f"| {name} | ≤{int(100 * loss)} P. | " + " | ".join(f"{x:.2f}" for x in r["app_w"][loss]) + " |")
    # ── Empfehlung nach fester Regel ──
    base = res["heute"]
    b_oc = (base["obs"] - base["chance"]) / (1 - base["chance"])
    cand = [(nm, (r["obs"] - r["chance"]) / (1 - r["chance"])) for nm, r in res.items() if nm != "heute"]
    good = [nm for nm, oc in cand if oc > b_oc + 0.02 and res[nm]["obs_ci"][0] > base["obs"] - 0.01]
    L += ["", "## 5. Empfehlung (feste Regel)", "",
          "Regel übernehmen, wenn zwei Beobachter damit klar besser übereinstimmen (über Zufall mindestens +0.02 "
          "gegenüber heute, Intervall nicht unter heute) -- dann ist sie weniger Rauschen, nicht nur weniger Klassen. "
          "Unter diesen die mit dem höchsten Modell-Wert «über Zufall». Gewichte: die Grenze mit dem besten balancierten "
          "Wert, deren Treffer höchstens 1 Punkt unter «ohne» liegt.", ""]
    if not good:
        L.append("**Keine Variante erfüllt die Bedingung -- heutige Regel behalten.**")
    else:
        rows = [b for b in best if b[0] in good]
        top = max({b[0] for b in rows}, key=lambda nm: max(b[4] for b in rows if b[0] == nm))
        tr = {b[1]: b for b in best if b[0] == top}
        ok = [l for l in LOSSES if tr[l][2] >= tr[0.0][2] - 0.01]
        wl = max(ok, key=lambda l: tr[l][3])
        L.append(f"**Regel: {top}.** Beobachter über Zufall {(res[top]['obs'] - res[top]['chance']) / (1 - res[top]['chance']):.3f} "
                 f"statt {b_oc:.3f}. Gewichte: {'keine' if wl == 0 else f'≤{int(100 * wl)} P.'} "
                 f"(Treffer {pct(tr[wl][2])} %, balanciert {pct(tr[wl][3])} %, Ski-richtig {pct(tr[wl][5])} %).")
        L.append("")
        L.append("Gewichte für die App (Reihenfolge " + ", ".join(CL) + "): "
                 + ", ".join(f"{x:.2f}" for x in res[top]["app_w"][wl]))
    L.append("")
    (out / "label_rule.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--profiles", nargs="+", required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--out", default="ml")
    main(ap.parse_args())
