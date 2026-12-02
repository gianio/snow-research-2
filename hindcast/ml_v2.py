#!/usr/bin/env python3
"""ML v2: Wetter-Merkmale, jeder Winter einmal als Test, Feinschliff, kleines neuronales Netz.

Gegenüber ml_pilot.py:
  1. Wetter der letzten Tage als Merkmale (wx_*, aus run_model.weather_features): Neuschnee, Regen,
     Wind (auch auf den Hang bezogen: Lee/Luv, und auf 700 hPa), Temperatur, Strahlung, Bewölkung
     nachts, Reif-Wetter, Stunden seit Schneefall/Tauwetter. Vergleich mit und ohne.
  2. Jeder Winter einmal Test, Training auf den anderen (leave-one-winter-out) -> Mittel und Streuung
     statt einer einzelnen Zahl.
  3. Feinschliff: Gradient-Boosting-Einstellungen per innerer Kreuzvalidierung (nur Trainingswinter),
     Wahrscheinlichkeiten kalibriert (Oberfläche), kleines neuronales Netz (MLP) als Kontrolle.

  python hindcast/ml_v2.py --model-dir model --profiles "data/profiles_*.jsonl" \
      --model-out "dl/out/model_ilwr_damped_*.jsonl" --out ml
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ml_pilot as MP  # noqa: E402

GB_CONFIGS = {
    "standard": dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=30),
    "vorsichtig": dict(n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=60, reg_lambda=1.0),
    "fein": dict(n_estimators=800, learning_rate=0.03, num_leaves=63, min_child_samples=20, reg_lambda=1.0),
}
SURF = ["powder", "crust", "wet", "hard", "faceted", "thin", "none"]


def gb_model(cfg):
    import lightgbm as lgb
    return lgb.LGBMClassifier(**GB_CONFIGS[cfg], subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              class_weight="balanced", random_state=0, verbose=-1, n_jobs=-1)


def rf_model():
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=400, min_samples_leaf=5, class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=0)


def mlp_model():
    from sklearn.impute import SimpleImputer
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3, early_stopping=True,
                                       max_iter=300, random_state=0))


def bal(y, p):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score
    return accuracy_score(y, p), balanced_accuracy_score(y, p)


def tune_gb(df, y, seasons_tr, idx_tr, meta):
    """Einstellung mit der besten mittleren balanc. Trefferquote über innere Winter-Folds."""
    scores = {}
    for cfg in GB_CONFIGS:
        s = []
        for w in seasons_tr:
            itr = [i for i in idx_tr if meta[i]["season"] != w]
            iva = [i for i in idx_tr if meta[i]["season"] == w]
            if len(itr) < 50 or len(iva) < 50:
                continue
            m = gb_model(cfg).fit(df.iloc[itr], [y[i] for i in itr])
            s.append(bal([y[i] for i in iva], m.predict(df.iloc[iva]))[1])
        scores[cfg] = sum(s) / len(s) if s else 0.0
    return max(scores, key=scores.get), scores


def calibration(y, proba, classes):
    """Brier, Log-Loss und Zuverlässigkeit der höchsten Wahrscheinlichkeit."""
    import numpy as np
    from sklearn.metrics import log_loss
    keep = [k for k, t in enumerate(y) if t in classes]     # Klasse fehlte im Training: nicht bewertbar
    y = [y[k] for k in keep]
    proba = [proba[k] for k in keep]
    Y = np.array([[1.0 if c == t else 0.0 for c in classes] for t in y])
    P = np.clip(np.asarray(proba), 1e-6, 1)
    P = P / P.sum(axis=1, keepdims=True)
    brier = float(((P - Y) ** 2).sum(axis=1).mean())
    ll = float(log_loss(y, P, labels=classes))
    top = P.max(axis=1)
    hit = (P.argmax(axis=1) == Y.argmax(axis=1)).astype(float)
    rows = []
    for lo, hi in ((0, .4), (.4, .5), (.5, .6), (.6, .7), (.7, .8), (.8, .9), (.9, 1.01)):
        k = (top >= lo) & (top < hi)
        if k.sum():
            rows.append((f"{lo:.1f}–{min(hi, 1):.1f}", int(k.sum()), float(top[k].mean()), float(hit[k].mean())))
    return brier, ll, rows


def run_task(tag, title, X, y, meta, labels, keyf, L, out, tune=True, max_train=None, calib=False, mlp=True):
    import numpy as np
    import pandas as pd
    from sklearn.calibration import CalibratedClassifierCV
    t0 = time.time()
    df = pd.DataFrame(X).apply(pd.to_numeric, errors="coerce").astype(float)
    df = df.drop(columns=[c for c in df.columns if df[c].isna().all()])
    wx_cols = [c for c in df.columns if c.startswith("wx_")]
    base_cols = [c for c in df.columns if not c.startswith("wx_")]
    seasons = sorted({mt["season"] for mt in meta})
    L += [f"## {title}", "", f"{len(y)} Beispiele, {len(wx_cols)} Wetter-Merkmale. "
          "Jeder Winter einmal Test, Training auf den übrigen.", ""]
    if not wx_cols:
        L += ["**Keine Wetter-Merkmale in den Modellprofilen** (älterer Lauf?) – Vergleich mit/ohne entfällt.", ""]
    names = ["SNOWPACK allein", "Klimatologie", "Random Forest ohne Wetter", "Random Forest mit Wetter",
             "Gradient Boosting mit Wetter"] + (["Neuronales Netz (MLP) mit Wetter"] if mlp else [])
    per = {n: [] for n in names}
    chosen, oof_y, oof_raw, oof_cal = [], [], [], []
    rng = np.random.default_rng(0)
    gb_last, te_last = None, None
    for w in seasons:
        tr = [i for i, mt in enumerate(meta) if mt["season"] != w]
        te = [i for i, mt in enumerate(meta) if mt["season"] == w]
        if len(tr) < 50 or len(te) < 50:
            continue
        if max_train and len(tr) > max_train:
            tr = sorted(rng.choice(tr, size=max_train, replace=False).tolist())
        ytr, yte = [y[i] for i in tr], [y[i] for i in te]
        per["SNOWPACK allein"].append((w, len(te)) + bal(yte, [meta[i]["snowpack"] or "?" for i in te]))
        per["Klimatologie"].append((w, len(te)) + bal(yte, MP.climatology([meta[i] for i in tr], ytr,
                                                                          [meta[i] for i in te], keyf)))
        rf0 = rf_model().fit(df.iloc[tr][base_cols].fillna(-999), ytr)
        per["Random Forest ohne Wetter"].append((w, len(te)) + bal(yte, rf0.predict(df.iloc[te][base_cols].fillna(-999))))
        rf1 = rf_model().fit(df.iloc[tr].fillna(-999), ytr)
        per["Random Forest mit Wetter"].append((w, len(te)) + bal(yte, rf1.predict(df.iloc[te].fillna(-999))))
        cfg = "standard"
        if tune:
            cfg, _ = tune_gb(df, y, [s for s in seasons if s != w], tr, meta)
        chosen.append((w, cfg))
        gb = gb_model(cfg).fit(df.iloc[tr], ytr)
        per["Gradient Boosting mit Wetter"].append((w, len(te)) + bal(yte, gb.predict(df.iloc[te])))
        gb_last, te_last = gb, te
        if mlp:
            nn = mlp_model().fit(df.iloc[tr], ytr)
            per["Neuronales Netz (MLP) mit Wetter"].append((w, len(te)) + bal(yte, nn.predict(df.iloc[te])))
        if calib:
            classes = list(gb.classes_)
            raw = gb.predict_proba(df.iloc[te])
            # Kalibrierung braucht je Klasse ein paar Beispiele in jedem der 3 Teile: seltene Klassen weglassen
            cnt = Counter(ytr)
            trc = [i for i in tr if cnt[y[i]] >= 30]
            cal = CalibratedClassifierCV(gb_model(cfg), method="isotonic", cv=3).fit(df.iloc[trc], [y[i] for i in trc])
            pc = cal.predict_proba(df.iloc[te])
            cc = list(cal.classes_)
            pc_full = np.zeros((len(te), len(classes)))
            for k, c in enumerate(classes):
                if c in cc:
                    pc_full[:, k] = pc[:, cc.index(c)]
            oof_y += yte
            oof_raw += raw.tolist()
            oof_cal += pc_full.tolist()
    # Tabelle: je Verfahren Mittel und Spannweite über die Testwinter
    L += ["| Verfahren | Treffer (Mittel) | balanc. (Mittel) | balanc. min–max | " +
          " | ".join(f"Test {w}" for w, _ in chosen) + " |", "|---|---|---|---|" + "---|" * len(chosen)]
    summary = {}
    for n in names:
        rs = per[n]
        if not rs:
            continue
        ma = sum(r[2] for r in rs) / len(rs)
        mb = sum(r[3] for r in rs) / len(rs)
        summary[n] = (ma, mb)
        L.append(f"| {n} | {ma:.3f} | {mb:.3f} | {min(r[3] for r in rs):.3f}–{max(r[3] for r in rs):.3f} | " +
                 " | ".join(f"{r[2]:.3f} / {r[3]:.3f}" for r in rs) + " |")
    L += ["", "_Spalten je Testwinter: Treffer / balancierte Treffer._", ""]
    if tune:
        L += ["Gewählte Gradient-Boosting-Einstellung je Testwinter (nur auf den Trainingswintern bestimmt): " +
              ", ".join(f"{w}: {c}" for w, c in chosen), ""]
    if gb_last is not None and wx_cols:
        from sklearn.inspection import permutation_importance
        sub = rng.choice(len(te_last), size=min(3000, len(te_last)), replace=False)
        idx = [te_last[k] for k in sub]
        pi = permutation_importance(gb_last, df.iloc[idx], [y[i] for i in idx], n_repeats=3, random_state=0,
                                    scoring="balanced_accuracy")
        order = np.argsort(-pi.importances_mean)[:15]
        L += [f"**Wichtigste Merkmale** (Gradient Boosting, Test {chosen[-1][0]}; Wetter-Merkmale beginnen mit wx_)", "",
              "| Merkmal | Wichtigkeit |", "|---|---|"]
        L += [f"| {df.columns[k]} | {pi.importances_mean[k]:.3f} |" for k in order]
        L.append("")
    if calib and oof_y:
        classes = list(gb_last.classes_)
        L += ["**Wahrscheinlichkeiten** (Gradient Boosting, alle Testwinter zusammen): roh vs. kalibriert (isotonisch)", ""]
        for nm, pr in (("roh", oof_raw), ("kalibriert", oof_cal)):
            b, ll, rows = calibration(oof_y, pr, classes)
            L += [f"*{nm}*: Brier {b:.3f}, Log-Loss {ll:.3f}", "",
                  "| angezeigte Wahrscheinlichkeit | n | im Mittel angezeigt | tatsächlich richtig |", "|---|---|---|---|"]
            L += [f"| {r[0]} | {r[1]} | {r[2]:.2f} | {r[3]:.2f} |" for r in rows]
            L.append("")
    L += [f"_Rechenzeit {time.time() - t0:.0f} s_", ""]
    json.dump({"task": tag, "summary": summary, "per_winter": per, "gb_config": chosen},
              open(out / f"v2_{tag}.json", "w"), indent=1, default=str)
    return summary


def main(a):
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from variant_a import slf_profiles as SP  # noqa
    MP.SP = SP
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
    n_wx = sum(1 for m in rows if m.get("wx"))
    X, y, meta, S, sy, smeta, T, ty, tmeta = MP.build(profiles, rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    L = ["# ML v2: Wetter-Merkmale, jeder Winter als Test, Feinschliff, neuronales Netz", "",
         f"{len(rows)} Modellprofile ({n_wx} mit Wetter-Merkmalen), {len(S)} Oberflächen-, {len(T)} 50-cm-, "
         f"{len(X)} Schicht-Beispiele.",
         "Winter: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(m['season'] for m in smeta).items())) +
         " (Oberflächen-Beispiele)", ""]
    res = {}
    res["surface"] = run_task("surface", "Oberflächenklasse pro Profil", S, sy, smeta, SURF,
                              lambda mt: (mt["month"], mt["band"]), L, out, tune=True, calib=True)
    res["top50"] = run_task("top50", "Kornform oberste 50 cm, feste Tiefe", T, ty, tmeta, MP.CLASSES,
                            lambda mt: (mt["month"], mt["band"], mt["dbin"]), L, out, tune=True, max_train=60000)
    res["layer"] = run_task("layer", "Kornform pro Schicht (Schicht-Ausrichtung)", X, y, meta, MP.CLASSES,
                            lambda mt: (mt["month"], mt["band"], mt["dbin"]), L, out, tune=False,
                            max_train=50000, mlp=False)
    L += ["## Zusammenfassung (Mittel über die Testwinter, Treffer / balanc.)", "",
          "| Aufgabe | " + " | ".join(res["surface"]) + " |", "|---|" + "---|" * len(res["surface"])]
    for tag, sm in res.items():
        L.append(f"| {tag} | " + " | ".join(f"{sm[n][0]:.3f} / {sm[n][1]:.3f}" if n in sm else "–"
                                           for n in res["surface"]) + " |")
    (out / "ml_v2_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--profiles", nargs="+", required=True)
    ap.add_argument("--model-out", nargs="+", required=True)
    ap.add_argument("--out", default="ml")
    main(ap.parse_args())
