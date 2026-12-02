#!/usr/bin/env python3
"""Random-Forest-Korrektur der Oberflächenklasse für die App: prüfen, kalibrieren, exportieren.

Aufbau wie in der App: classify.parse_pro-Zeitschritt -> classify.assess_ski_quality (App-Label)
-> surface_rf_app.features -> Random Forest -> isotonisch kalibrierte Wahrscheinlichkeiten.
Lage (Höhe, Neigung, Exposition) vom virtuellen Hang, wie die App sie kennt.

Prüfung: jeder Winter einmal Test. Die Kalibrierung für den Testwinter wird nur aus den übrigen
Wintern gelernt (innere Kreuzvalidierung) -- die Zahlen gelten also für genau das, was ausgeliefert wird.

Zwei Varianten der Härte (Code 0534 ist in der .pro negativ; die App prüft hard > 0, ihr
Härte-Kriterium greift darum nie):
  raw   -- wie die App heute rechnet
  fixed -- mit |Härte| (falls die App das korrigiert; dann dieses Modell verwenden)

Export: <out>/surface_rf_raw.json.gz und surface_rf_fixed.json.gz (reines JSON, für surface_rf_app.py).

  python hindcast/surface_rf_train.py --model-dir model --profiles "data/profiles_*.jsonl" \
      --model-out "dl/out/model_ilwr_damped_*.jsonl" --out ml
"""
from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import surface_rf_app as APP  # noqa: E402

N_TREES, MIN_LEAF = 200, 10


def season_of(t):
    y, m = int(t[:4]), int(t[5:7])
    s = y if m >= 9 else y - 1
    return f"{s}/{(s + 1) % 100:02d}"


def make_ts(model, absolute):
    """Modellprofil (run_model.py) -> Zeitschritt wie classify.parse_pro ihn liefert."""
    import numpy as np
    Ls = model["layers"]
    f32 = lambda k: np.array([np.nan if L.get(k) is None else L[k] for L in Ls], dtype=np.float32)
    hard = f32("hardness")
    if absolute:
        hard = np.abs(hard)
    return {"n": len(Ls), "heights": np.array([L["top"] for L in Ls], dtype=np.float32),
            "density": f32("density"), "lw": f32("lw"), "dd": f32("dd"), "sp": f32("sp"), "rg": f32("rg_mm"),
            "grain": np.array([int(L.get("grain") or 0) for L in Ls], dtype=np.int32), "hardness": hard,
            "age": f32("age_d"), "temp": f32("temp")}


def build(cl, profiles, rows, absolute):
    X, y, app, seas = [], [], [], []
    for m in rows:
        p = profiles.get(m["profile_id"])
        if not p or not p.get("surface") or p["surface"] not in APP.CLASSES:
            continue
        ts = make_ts(m["model"], absolute)
        q = cl.assess_ski_quality(ts) if ts["n"] else {"label": "no_snow", "total_hs_cm": 0.0}
        X.append(APP.features(ts, q, m.get("run_elev"), m.get("run_slope"), m.get("run_aspect"), int(p["t"][5:7])))
        y.append(p["surface"])
        app.append(APP.APP_TO_CLASS.get(q.get("label"), "?"))
        seas.append(season_of(p["t"]))
    return X, y, app, seas


def rf_fit(X, y):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=N_TREES, min_samples_leaf=MIN_LEAF, class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=0).fit(X, y)


def proba7(rf, X):
    import numpy as np
    p = rf.predict_proba(X)
    out = np.zeros((len(X), len(APP.CLASSES)))
    for j, c in enumerate(rf.classes_):
        out[:, APP.CLASSES.index(c)] = p[:, j]
    return out


def fit_iso(P, y):
    from sklearn.isotonic import IsotonicRegression
    cal = {}
    for j, c in enumerate(APP.CLASSES):
        t = [1.0 if v == c else 0.0 for v in y]
        if sum(t) < 5:
            continue
        ir = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(P[:, j], t)
        cal[c] = {"x": [float(v) for v in ir.X_thresholds_], "y": [float(v) for v in ir.y_thresholds_]}
    return cal


def apply_iso(P, cal):
    import numpy as np
    Q = np.zeros_like(P)
    for j, c in enumerate(APP.CLASSES):
        if c in cal:
            Q[:, j] = np.interp(P[:, j], cal[c]["x"], cal[c]["y"])
    s = Q.sum(axis=1, keepdims=True)
    return np.where(s > 0, Q / np.where(s > 0, s, 1), P)


def oof(X, y, seas, idx):
    """Wahrscheinlichkeiten je Winter aus einem Modell, das diesen Winter nicht gesehen hat."""
    import numpy as np
    P = np.zeros((len(idx), len(APP.CLASSES)))
    ws = sorted({seas[i] for i in idx})
    for w in ws:
        tr = [i for i in idx if seas[i] != w]
        te = [k for k, i in enumerate(idx) if seas[i] == w]
        rf = rf_fit(X[tr], [y[i] for i in tr])
        P[te] = proba7(rf, X[[idx[k] for k in te]])
    return P


def scores(yt, yp, P=None):
    import numpy as np
    from sklearn.metrics import accuracy_score, balanced_accuracy_score
    r = {"acc": accuracy_score(yt, yp), "bal": balanced_accuracy_score(yt, yp)}
    if P is not None:
        Y = np.array([[1.0 if c == t else 0.0 for c in APP.CLASSES] for t in yt])
        r["brier"] = float(((P - Y) ** 2).sum(axis=1).mean())
    return r


def export(rf, cal, path, meta):
    trees = []
    for est in rf.estimators_:
        t = est.tree_
        leaves = {}
        for i in range(t.node_count):
            if t.children_left[i] == -1:
                v = t.value[i, 0, :]
                v = v / v.sum() if v.sum() > 0 else v
                full = [0.0] * len(APP.CLASSES)
                for j, c in enumerate(rf.classes_):
                    full[APP.CLASSES.index(c)] = round(float(v[j]), 5)
                leaves[str(i)] = full
        trees.append({"l": t.children_left.tolist(), "r": t.children_right.tolist(), "f": t.feature.tolist(),
                      "t": [float(x) for x in t.threshold], "v": leaves})
    model = {"version": 1, "features": APP.FEATURES, "classes": APP.CLASSES, "trees": trees,
             "calibration": cal, "meta": meta}
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(model, fh, separators=(",", ":"))
    return model


DD_GRID = [0.01, 0.1, 0.2, 0.3, 0.5, 0.7]
DENS_GRID = [150.0, 175.0, 200.0]


def app_labels(cl, profiles, rows, dd_min, dens_max):
    """App-Label mit anderen Pulver-Schwellen (classify.POWDER_DD_MIN / POWDER_DENSITY_MAX)."""
    old = cl.POWDER_DD_MIN, cl.POWDER_DENSITY_MAX
    cl.POWDER_DD_MIN, cl.POWDER_DENSITY_MAX = dd_min, dens_max
    try:
        out = []
        for m in rows:
            p = profiles.get(m["profile_id"])
            if not p or not p.get("surface") or p["surface"] not in APP.CLASSES:
                continue
            ts = make_ts(m["model"], False)
            q = cl.assess_ski_quality(ts) if ts["n"] else {"label": "no_snow"}
            out.append(APP.APP_TO_CLASS.get(q.get("label"), "?"))
        return out
    finally:
        cl.POWDER_DD_MIN, cl.POWDER_DENSITY_MAX = old


def rule_tuning(cl, profiles, rows, y, seas, L):
    """Strengere Pulver-Schwellen in der App: jeder Winter Test, Schwellen nur auf den übrigen gewählt."""
    preds = {(d, r): app_labels(cl, profiles, rows, d, r) for d in DD_GRID for r in DENS_GRID}
    cur = (cl.POWDER_DD_MIN, cl.POWDER_DENSITY_MAX)
    if cur not in preds:
        preds[cur] = app_labels(cl, profiles, rows, *cur)
    ws = sorted(set(seas))
    L += ["## Pulver-Schwellen der App nachjustieren (ohne ML)", "",
          f"Heute: POWDER_DD_MIN = {cur[0]}, POWDER_DENSITY_MAX = {cur[1]:.0f}. Gitter: dd {DD_GRID}, Dichte {DENS_GRID}. "
          "Je Testwinter die Schwellen mit der besten balanc. Trefferquote auf den übrigen Wintern.", "",
          "| Testwinter | gewählt (dd, Dichte) | heute: Treffer / balanc. | gewählt: Treffer / balanc. |", "|---|---|---|---|"]
    ay, a0, a1 = [], [], []
    for w in ws:
        tr = [i for i in range(len(y)) if seas[i] != w]
        te = [i for i in range(len(y)) if seas[i] == w]
        best = max(preds, key=lambda k: scores([y[i] for i in tr], [preds[k][i] for i in tr])["bal"])
        yt = [y[i] for i in te]
        s0 = scores(yt, [preds[cur][i] for i in te])
        s1 = scores(yt, [preds[best][i] for i in te])
        L.append(f"| {w} | {best[0]}, {best[1]:.0f} | {s0['acc']:.3f} / {s0['bal']:.3f} | {s1['acc']:.3f} / {s1['bal']:.3f} |")
        ay += yt
        a0 += [preds[cur][i] for i in te]
        a1 += [preds[best][i] for i in te]
    s0, s1 = scores(ay, a0), scores(ay, a1)
    L += [f"| **alle** | | {s0['acc']:.3f} / {s0['bal']:.3f} | {s1['acc']:.3f} / {s1['bal']:.3f} |", ""]
    allbest = max(preds, key=lambda k: scores(y, preds[k])["bal"])
    L += [f"Auf allen vier Wintern beste Schwellen: dd {allbest[0]}, Dichte {allbest[1]:.0f}", ""]
    cm = Counter(zip(y, preds[allbest]))
    L += ["**App-Label mit diesen Schwellen** (Zeilen beobachtet, % je Zeile; Schwellen auf denselben Daten gewählt, leicht optimistisch)", "",
          "| beob. \\\\ vorhergesagt | " + " | ".join(APP.CLASSES) + " | n |", "|---" * (len(APP.CLASSES) + 2) + "|"]
    for o in APP.CLASSES:
        n = sum(cm[(o, q)] for q in APP.CLASSES + ["?"])
        if n:
            L.append(f"| {o} | " + " | ".join(str(round(100 * cm[(o, q)] / n)) for q in APP.CLASSES) + f" | {n} |")
    L.append("")


def main(a):
    import numpy as np
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from variant_a import classify as cl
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
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    L = ["# Oberflächen-Korrektur für die App (Random Forest, kalibriert)", ""]
    for variant, absolute in (("raw", False), ("fixed", True)):
        X, y, app, seas = build(cl, profiles, rows, absolute)
        X = np.array(X, dtype=float)
        ws = sorted(set(seas))
        L += [f"## Härte {variant} ({'wie die App heute' if variant == 'raw' else 'mit |Härte| (App korrigiert)'})", "",
              f"{len(y)} Profile; Winter: " + ", ".join(f"{w} {c}" for w, c in sorted(Counter(seas).items())), ""]
        # Prüfung: jeder Winter einmal Test; Kalibrierung nur aus den übrigen Wintern
        rows_t, all_y, all_app, all_rf, all_P, all_raw = [], [], [], [], [], []
        for w in ws:
            tr = [i for i in range(len(y)) if seas[i] != w]
            te = [i for i in range(len(y)) if seas[i] == w]
            cal = fit_iso(oof(X, y, seas, tr), [y[i] for i in tr])
            rf = rf_fit(X[tr], [y[i] for i in tr])
            Praw = proba7(rf, X[te])
            P = apply_iso(Praw, cal)
            pred = [APP.CLASSES[k] for k in P.argmax(axis=1)]
            yt = [y[i] for i in te]
            s_app = scores(yt, [app[i] for i in te])
            s_rf = scores(yt, pred, P)
            rows_t.append((w, len(te), s_app, s_rf))
            all_y += yt
            all_app += [app[i] for i in te]
            all_rf += pred
            all_P.append(P)
            all_raw.append(Praw)
        all_P, all_raw = np.vstack(all_P), np.vstack(all_raw)
        L += ["| Testwinter | n | App-Label: Treffer / balanc. | Random Forest kalibriert: Treffer / balanc. | Brier |",
              "|---|---|---|---|---|"]
        for w, n, s0, s1 in rows_t:
            L.append(f"| {w} | {n} | {s0['acc']:.3f} / {s0['bal']:.3f} | {s1['acc']:.3f} / {s1['bal']:.3f} | {s1['brier']:.3f} |")
        s0, s1 = scores(all_y, all_app), scores(all_y, all_rf, all_P)
        L += [f"| **alle** | {len(all_y)} | {s0['acc']:.3f} / {s0['bal']:.3f} | {s1['acc']:.3f} / {s1['bal']:.3f} | {s1['brier']:.3f} |", ""]
        for nm, pred in (("App-Label heute", all_app), ("Random Forest kalibriert", all_rf)):
            cm = Counter(zip(all_y, pred))
            L += [f"**{nm}** (Zeilen beobachtet, % je Zeile, alle Testwinter)", "",
                  "| beob. \\\\ vorhergesagt | " + " | ".join(APP.CLASSES) + " | n |", "|---" * (len(APP.CLASSES) + 2) + "|"]
            for o in APP.CLASSES:
                n = sum(cm[(o, q)] for q in APP.CLASSES + ["?"])
                if n:
                    L.append(f"| {o} | " + " | ".join(str(round(100 * cm[(o, q)] / n)) for q in APP.CLASSES) + f" | {n} |")
            L.append("")
        # Zuverlässigkeit der angezeigten Wahrscheinlichkeit (höchste Klasse)
        Y = np.array([APP.CLASSES.index(t) for t in all_y])
        L += ["**Zuverlässigkeit** der angezeigten Wahrscheinlichkeit der wahrscheinlichsten Klasse", "",
              "| angezeigt | n roh | roh: richtig | n kalibriert | kalibriert: richtig |", "|---|---|---|---|---|"]
        for lo, hi in ((0, .3), (.3, .4), (.4, .5), (.5, .6), (.6, .7), (.7, .8), (.8, 1.01)):
            cells = []
            for PP in (all_raw, all_P):
                top, hit = PP.max(axis=1), (PP.argmax(axis=1) == Y)
                k = (top >= lo) & (top < hi)
                cells += [str(int(k.sum())), f"{hit[k].mean():.2f}" if k.sum() else "–"]
            L.append(f"| {lo:.1f}–{min(hi, 1):.1f} | " + " | ".join(cells) + " |")
        L.append("")
        # Endmodell: alle Winter; Kalibrierung aus den Wahrscheinlichkeiten je Winter (Modell ohne diesen Winter)
        idx = list(range(len(y)))
        cal = fit_iso(oof(X, y, seas, idx), y)
        rf = rf_fit(X, y)
        meta = {"trained_on": ws, "n": len(y), "n_trees": N_TREES, "min_samples_leaf": MIN_LEAF, "hardness": variant,
                "test_all_winters": {"app": s0, "rf_calibrated": s1}}
        path = out / f"surface_rf_{variant}.json.gz"
        model = export(rf, cal, path, meta)
        # Prüfung: reines Python (surface_rf_app) rechnet wie scikit-learn
        sk = proba7(rf, X)
        py = np.array([APP.proba_raw(model, list(x)) for x in X])
        diff = float(np.abs(sk - py).max())
        agree = float((sk.argmax(axis=1) == py.argmax(axis=1)).mean())
        sha = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        L += [f"**Export** `{path.name}`: {path.stat().st_size / 1e6:.1f} MB, sha256 {sha}…; "
              f"reines Python vs. scikit-learn: grösste Abweichung {diff:.2e}, gleiche Klasse {100 * agree:.2f} %", ""]
        if diff > 1e-3 or agree < 0.999:
            L += ["**WARNUNG: reines Python weicht ab -- Modell nicht verwenden.**", ""]
    _, y, _, seas = build(cl, profiles, rows, False)
    rule_tuning(cl, profiles, rows, y, seas, L)
    (out / "surface_rf_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--profiles", nargs="+", required=True)
    ap.add_argument("--model-out", nargs="+", required=True)
    ap.add_argument("--out", default="ml")
    main(ap.parse_args())
