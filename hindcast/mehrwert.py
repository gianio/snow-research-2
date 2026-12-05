#!/usr/bin/env python3
"""Was bringt die SNOWPACK-Kette gegenüber einem Nachbau ohne sie? -- gegen die SLF-Beobachter.

Gleiche Profile (jedes SLF-Profil mit Oberflächenklasse, 4 Winter), gleiche Prüfung (jeder Winter einmal
Test, trainiert auf den übrigen), gleiches Verfahren (Random Forest wie ausgeliefert, isotonisch kalibriert,
Kalibrierung nur aus den Trainingswintern). Verglichen werden nur die EINGÄNGE:

  Lage + Monat         Höhe, Neigung, Exposition, Monat, Uhrzeit -- Klimatologie, ohne Wetter
  nur Wetter           + Wetter der letzten Tage am Hang (ICON-Antrieb: Neuschnee 24/72/168 h, Regen,
                       Stunden seit Schneefall / Tauwetter, Temperatur, Wind, Lee, Strahlung, Bewölkung)
                       -- was jeder mit öffentlichen Wetterdaten und denselben SLF-Profilen bauen kann
  nur SNOWPACK         die 45 Merkmale des ausgelieferten Modells (App-Kennzahlen, Schichten oben, Lage)
  SNOWPACK + Wetter    beides

Dazu die regelbasierten Labels ohne Lernen: Mehrheitsklasse (immer Pulver), App-Label
(classify.assess_ski_quality) und ein Baum mit 6 Ebenen nur auf Wetter (eine "gelernte Wetter-Regel").
Unterschiede gepaart, 95 %-Intervall per Bootstrap über Beobachtungstage.

  python hindcast/mehrwert.py --model-dir model --profiles "data/profiles_*.jsonl" \
      --model-out "dl/out/model_c_kt_p120_*.jsonl" --out ml
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import surface_rf_app as APP  # noqa: E402
import surface_rf_train as T  # noqa: E402

CL = APP.CLASSES


def aspect_deg(a):
    if a is None:
        return None
    if isinstance(a, (int, float)):
        return float(a)
    d = {"N": 0, "NE": 45, "E": 90, "SE": 135, "S": 180, "SW": 225, "W": 270, "NW": 315}
    return d.get(str(a).upper())


def load(a, cl):
    profiles = {}
    for f in sorted({x for pat in a.profiles for x in glob.glob(pat)}):
        for line in open(f, encoding="utf-8"):
            p = json.loads(line)
            profiles[p["id"]] = p
    rows, seen = [], set()
    for f in sorted(glob.glob(a.model_out)):
        for line in open(f, encoding="utf-8"):
            m = json.loads(line)
            if m["profile_id"] not in seen:
                seen.add(m["profile_id"])
                rows.append(m)
    wx_keys = sorted({k for m in rows for k, v in (m.get("wx") or {}).items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
    D = {"S": [], "W": [], "L": [], "y": [], "app": [], "seas": [], "day": []}
    for m in rows:
        p = profiles.get(m["profile_id"])
        if not p or p.get("surface") not in CL or not m.get("wx"):
            continue
        ts = T.make_ts(m["model"], False)
        q = cl.assess_ski_quality(ts) if ts["n"] else {"label": "no_snow", "total_hs_cm": 0.0}
        month = int(p["t"][5:7])
        D["S"].append(APP.features(ts, q, m.get("run_elev"), m.get("run_slope"), m.get("run_aspect"), month))
        elev = m.get("run_elev") if m.get("run_elev") is not None else p.get("elev")
        sl = m.get("run_slope") if m.get("run_slope") is not None else p.get("slope")
        asp = aspect_deg(m.get("run_aspect") if m.get("run_aspect") is not None else p.get("aspect"))
        sl = float(sl or 0.0)
        hour = int(p["t"][11:13]) + int(p["t"][14:16]) / 60 if len(p["t"]) >= 16 else 12.0
        lage = [float(elev or np.nan), sl,
                math.sin(math.radians(asp)) * sl / 45 if asp is not None else 0.0,
                math.cos(math.radians(asp)) * sl / 45 if asp is not None else 0.0, month, hour]
        D["L"].append(lage)
        wx = m["wx"]
        D["W"].append(lage + [float(wx[k]) if isinstance(wx.get(k), (int, float)) else np.nan for k in wx_keys])
        D["y"].append(p["surface"])
        D["app"].append(APP.APP_TO_CLASS.get(q.get("label"), "?"))
        D["seas"].append(T.season_of(p["t"]))
        D["day"].append(p["t"][:10])
    for k in ("S", "W", "L"):
        D[k] = np.nan_to_num(np.array(D[k], dtype=float), nan=-999.0)
    D["SW"] = np.hstack([D["S"], D["W"]])
    return D, wx_keys


def loo_rf(X, y, seas):
    """Kalibrierte RF-Vorhersage je Testwinter, wie surface_rf_train (Kalibrierung nur aus Trainingswintern)."""
    pred = [None] * len(y)
    P_all = np.zeros((len(y), len(CL)))
    for w in sorted(set(seas)):
        tr = [i for i in range(len(y)) if seas[i] != w]
        te = [i for i in range(len(y)) if seas[i] == w]
        cal = T.fit_iso(T.oof(X, y, seas, tr), [y[i] for i in tr])
        rf = T.rf_fit(X[tr], [y[i] for i in tr])
        P = T.apply_iso(T.proba7(rf, X[te]), cal)
        P_all[te] = P
        for k, i in enumerate(te):
            pred[i] = CL[int(P[k].argmax())]
    return pred, P_all


def loo_tree(X, y, seas, depth=6):
    from sklearn.tree import DecisionTreeClassifier
    pred = [None] * len(y)
    for w in sorted(set(seas)):
        tr = [i for i in range(len(y)) if seas[i] != w]
        te = [i for i in range(len(y)) if seas[i] == w]
        t = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=20, class_weight="balanced", random_state=0)
        t.fit(X[tr], [y[i] for i in tr])
        for i, v in zip(te, t.predict(X[te])):
            pred[i] = v
    return pred


def acc_bal(y, p, idx=None):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score
    if idx is not None:
        y = [y[i] for i in idx]
        p = [p[i] for i in idx]
    return accuracy_score(y, p), balanced_accuracy_score(y, p)


def boot(days, f, n=600, seed=0):
    rng = np.random.default_rng(seed)
    ud = sorted(set(days))
    by = {d: [] for d in ud}
    for i, d in enumerate(days):
        by[d].append(i)
    vals = []
    for _ in range(n):
        pick = rng.choice(len(ud), len(ud))
        idx = [i for j in pick for i in by[ud[j]]]
        vals.append(f(idx))
    return np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def main(a):
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from variant_a import classify as cl
    D, wx_keys = load(a, cl)
    y, seas, days = D["y"], D["seas"], D["day"]
    n = len(y)
    maj = Counter(y).most_common(1)[0][0]
    R = {}
    R["Mehrheitsklasse (immer Pulver)"] = [maj] * n
    R["Lage + Monat (RF)"], _ = loo_rf(D["L"], y, seas)
    R["nur Wetter: Baum 6 Ebenen"] = loo_tree(D["W"], y, seas)
    R["nur Wetter (RF)"], PW = loo_rf(D["W"], y, seas)
    R["App-Label (SNOWPACK + Regeln)"] = D["app"]
    R["nur SNOWPACK (RF, ausgeliefert)"], PS = loo_rf(D["S"], y, seas)
    R["SNOWPACK + Wetter (RF)"], PSW = loo_rf(D["SW"], y, seas)
    L = ["# Mehrwert der SNOWPACK-Kette gegenüber einem Nachbau ohne sie", "",
         f"{n} SLF-Profile mit Oberflächenklasse, Winter " + ", ".join(f"{w}: {c}" for w, c in sorted(Counter(seas).items()))
         + ". Jeder Winter einmal Test; gleiche Profile, gleiches Verfahren, nur die Eingänge unterscheiden sich.", "",
         f"Wetter-Merkmale ({len(wx_keys)}): " + ", ".join(wx_keys), "",
         "| Eingänge / Verfahren | Treffer | balanc. | " + " | ".join(f"{c} erkannt" for c in CL[:6]) + " |",
         "|---|---|---|" + "---|" * 6]
    for nm, p in R.items():
        ac, ba = acc_bal(y, p)
        rec = []
        for c in CL[:6]:
            ii = [i for i in range(n) if y[i] == c]
            rec.append(f"{np.mean([p[i] == c for i in ii]):.0%}" if ii else "–")
        L.append(f"| {nm} | {ac:.3f} | {ba:.3f} | " + " | ".join(rec) + " |")
    L += ["", "_Treffer bevorzugt die häufige Klasse Pulver; balanciert gewichtet alle Klassen gleich (Zufall = 0.143)._", ""]
    # Brier
    Y = np.array([[1.0 if c == t else 0.0 for c in CL] for t in y])
    L += ["**Wahrscheinlichkeiten** (Brier, kleiner ist besser): " + ", ".join(
        f"{nm} {((P - Y) ** 2).sum(axis=1).mean():.3f}" for nm, P in (("nur Wetter", PW), ("nur SNOWPACK", PS), ("SNOWPACK + Wetter", PSW))), ""]
    pairs = [("nur SNOWPACK (RF, ausgeliefert)", "nur Wetter (RF)"),
             ("SNOWPACK + Wetter (RF)", "nur SNOWPACK (RF, ausgeliefert)"),
             ("SNOWPACK + Wetter (RF)", "nur Wetter (RF)"),
             ("nur Wetter (RF)", "Lage + Monat (RF)"),
             ("App-Label (SNOWPACK + Regeln)", "nur Wetter (RF)")]
    L += ["## Gepaarte Unterschiede (Prozentpunkte, 95 %-Intervall über Beobachtungstage)", "",
          "| Vergleich | Δ Treffer | Δ balanc. |", "|---|---|---|"]
    for a_, b_ in pairs:
        cells = []
        for j in (0, 1):
            f = lambda idx, a_=a_, b_=b_, j=j: acc_bal(y, R[a_], idx)[j] - acc_bal(y, R[b_], idx)[j]
            d0 = f(list(range(n)))
            lo, hi = boot(days, f)
            cells.append(f"{100 * d0:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
        L.append(f"| {a_} − {b_} | " + " | ".join(cells) + " |")
    L += ["", "_Enthält das Intervall 0, ist der Unterschied nicht gesichert._", ""]
    # je Testwinter
    L += ["## Je Testwinter (Treffer / balanc.)", "", "| Verfahren | " + " | ".join(sorted(set(seas))) + " |",
          "|---|" + "---|" * len(set(seas))]
    for nm, p in R.items():
        cells = []
        for w in sorted(set(seas)):
            ii = [i for i in range(n) if seas[i] == w]
            ac, ba = acc_bal(y, p, ii)
            cells.append(f"{ac:.3f} / {ba:.3f}")
        L.append(f"| {nm} | " + " | ".join(cells) + " |")
    L.append("")
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "mehrwert.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--profiles", nargs="+", required=True)
    ap.add_argument("--model-out", required=True)
    ap.add_argument("--out", default="ml")
    main(ap.parse_args())
