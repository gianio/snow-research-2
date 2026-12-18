"""Modellvergleich für Stufe 2: Gradient Boosting gegen neuronales Netz und andere Lerner, fair geprüft.

Gleiche Merkmale, gleiche Aufteilungen (Zeit-Blöcke über Kreuz, jeder ganze Winter als Test), gleiches Mass
(Treffer − Fehlalarm, Mittel über die Klassen). Einstellungen jedes Lerners werden NUR auf dem Training
des jeweiligen Folds gewählt (innere Aufteilung: abwechselnde 2-Wochen-Blöcke des Trainings).

    gbm        Gradient Boosting (das Stufenmodell, Einstellungen fest)
    logreg     multinomiale logistische Regression (linear, Basis)
    rf         Random Forest
    mlp        neuronales Netz (Mehrschicht-Perzeptron), Mittel aus 3 Startwerten
    gbm+mlp    Mittel der Wahrscheinlichkeiten von gbm und mlp

Vorverarbeitung für logreg / mlp: fehlende Werte -> Median + Anzeiger, Quantil-Transformation auf
Normalverteilung, Klassen der alten Modelle als One-Hot. Seltene Klassen: gbm / logreg / rf mit
Klassengewichten; das Netz (kein Gewicht in dieser scikit-learn-Version) mit Prior-Korrektur
(Wahrscheinlichkeit / Häufigkeit im Training), was im Mittel dasselbe bewirkt.

Ein Zeitbudget sorgt dafür, dass der Lauf nie die Job-Grenze reisst: was nicht mehr passt, wird ausgelassen
und im Bericht genannt.
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np

from . import merkmale as M
from . import modell as MD
from . import pruefung as P
from . import schema as S

K = len(S.LERN)
MLP_GRID = [((128, 64), 1e-4), ((256, 128), 1e-3), ((256, 128, 64), 1e-3)]
LR_GRID = [0.1, 1.0]
SEEDS = (0, 1, 2)


def _pre(names):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, QuantileTransformer
    cat = [i for i, n in enumerate(names) if n in MD.KATEGORISCH]
    num = [i for i in range(len(names)) if i not in cat]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                          ("q", QuantileTransformer(n_quantiles=200, output_distribution="normal",
                                                    subsample=100_000, random_state=0))]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=-1)),
                          ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False))]), cat),
    ])


def _y(rows):
    return np.array([r["grob"] for r in rows], dtype=object)


def _proba(model, X, classes):
    """Wahrscheinlichkeiten in der Reihenfolge schema.LERN."""
    p = model.predict_proba(X)
    out = np.zeros((len(X), K))
    for j, c in enumerate(classes):
        out[:, S.LERN.index(c)] = p[:, j]
    return out


def _balanced(p, prior):
    q = p / np.maximum(prior, 1e-9)
    return q / q.sum(1, keepdims=True)


def _prior(y):
    c = Counter(y)
    return np.array([c.get(k, 0) / len(y) for k in S.LERN])


def _j(y, p):
    return P.scores(list(y), list(np.array(S.LERN, dtype=object)[p.argmax(1)]))["_j"]


def _inner(train):
    """Innere Aufteilung des Trainings: abwechselnde 2-Wochen-Blöcke (nach Rang)."""
    blocks = sorted({(r["season"], P._block(r)[0]) for r in train})
    rank = {b: i for i, b in enumerate(blocks)}
    a = [r for r in train if rank[(r["season"], P._block(r)[0])] % 2 == 0]
    b = [r for r in train if rank[(r["season"], P._block(r)[0])] % 2 == 1]
    return a, b


def _fit_logreg(Xtr, ytr, names, C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    m = Pipeline([("pre", _pre(names)), ("lr", LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))])
    m.fit(Xtr, ytr)
    return m


def _fit_rf(Xtr, ytr, seed=0):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    m = Pipeline([("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
                  ("rf", RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features="sqrt",
                                                class_weight="balanced_subsample", n_jobs=-1, random_state=seed))])
    m.fit(Xtr, ytr)
    return m


def _fit_mlp(Xtr, ytr, names, hidden, alpha, seed):
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    m = Pipeline([("pre", _pre(names)),
                  ("mlp", MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha, batch_size=256, learning_rate_init=1e-3,
                                        max_iter=200, early_stopping=True, validation_fraction=0.1,
                                        n_iter_no_change=10, random_state=seed))])
    m.fit(Xtr, ytr)
    return m


def _mlp_proba(Xtr, ytr, Xte, names, hidden, alpha, seeds):
    prior = _prior(ytr)
    ps = []
    for s in seeds:
        m = _fit_mlp(Xtr, ytr, names, hidden, alpha, s)
        ps.append(_balanced(_proba(m, Xte, m.classes_), prior))
    return np.mean(ps, axis=0)


def fold(train, test, log=print):
    """Alle Lerner auf einem Fold; Einstellungen nur aus dem Training. -> ({name: proba}, {name: info})"""
    train = [r for r in train if MD.trainierbar(r)]
    test = [r for r in test if r.get("grob") in S.LERN]
    names = M.namen(train)
    Xtr, Xte, ytr = M.matrix(train, names), M.matrix(test, names), _y(train)
    out, info = {}, {}
    t0 = time.time()
    g = MD.trainiere(train)
    out["gbm"] = MD.wahrscheinlichkeiten(g, test)
    # innere Wahl der Einstellungen
    ia, ib = _inner(train)
    Xa, Xb, ya, yb = M.matrix(ia, names), M.matrix(ib, names), _y(ia), _y(ib)
    lr_scores = {}
    for C in LR_GRID:
        m = _fit_logreg(Xa, ya, names, C)
        lr_scores[C] = _j(yb, _proba(m, Xb, m.classes_))
    best = max(lr_scores, key=lr_scores.get)
    m = _fit_logreg(Xtr, ytr, names, best)
    out["logreg"], info["logreg"] = _proba(m, Xte, m.classes_), f"C={best}"
    m = _fit_rf(Xtr, ytr)
    out["rf"] = _proba(m, Xte, m.classes_)
    scores = {}
    for h, a in MLP_GRID:
        scores[(h, a)] = _j(yb, _mlp_proba(Xa, ya, Xb, names, h, a, seeds=(0,)))
    h, a = max(scores, key=scores.get)
    out["mlp"] = _mlp_proba(Xtr, ytr, Xte, names, h, a, SEEDS)
    info["mlp"] = f"Schichten {h}, alpha {a}, {len(SEEDS)} Startwerte"
    gb = out["gbm"] / out["gbm"].sum(1, keepdims=True)
    out["gbm+mlp"] = (gb + out["mlp"]) / 2
    log(f"    Fold fertig: Training {len(train)}, Test {len(test)}, {time.time() - t0:.0f} s, MLP {info['mlp']}")
    return out, info, test


TITEL = {"gbm": "Gradient Boosting (Stufenmodell)", "logreg": "Logistische Regression", "rf": "Random Forest",
         "mlp": "Neuronales Netz (MLP)", "gbm+mlp": "Mittel Gradient Boosting + Netz"}


def vergleich(rows, budget_min=120.0, log=print):
    t_start = time.time()
    A = P.aufteilungen(rows)
    plan = [("zeit", f, tr, te) for f, tr, te in A.get("zeit", [])] + \
           [("winter", f, tr, te) for f, tr, te in A.get("winter", [])]
    res, infos, weg = {}, {}, []
    for name, f, tr, te in plan:
        el = (time.time() - t_start) / 60
        done = max(1, len(res))
        if res and el + el / done > budget_min:            # nächster Fold würde das Budget reissen
            weg.append(f"{name} {f}")
            continue
        log(f"  Vergleich {name} {f} ({el:.0f} min)")
        try:
            pr, info, test = fold(tr, te, log)
        except Exception as e:                              # noqa: BLE001
            log(f"    Fehler {type(e).__name__}: {e}")
            weg.append(f"{name} {f} (Fehler {type(e).__name__})")
            continue
        y = _y(test)
        res[(name, f)] = {k: P.scores(list(y), list(np.array(S.LERN, dtype=object)[v.argmax(1)])) for k, v in pr.items()}
        res[(name, f)]["_ci"] = {k: P.bootstrap(test, list(np.array(S.LERN, dtype=object)[pr["gbm"].argmax(1)]),
                                                list(np.array(S.LERN, dtype=object)[v.argmax(1)]), n=300)
                                 for k, v in pr.items() if k != "gbm"} if name == "zeit" else {}
        res[(name, f)]["_n"] = len(test)
        infos[(name, f)] = info
    L = ["## Modellvergleich Stufe 2: Gradient Boosting, neuronales Netz und andere", "",
         "Gleiche Merkmale und Aufteilungen; Einstellungen nur auf dem Training des Folds gewählt. "
         "Mass: Treffer − Fehlalarm (Mittel über die Klassen).", "",
         "| Lerner | Zeit (Mittel) | Winter (Mittel) | Winter: schlechtester | Unterschied zu Gradient Boosting (Zeit, 95 %) |",
         "|---|---:|---:|---:|---:|"]
    for k, t in TITEL.items():
        z = [v[k]["_j"] for (n, _), v in res.items() if n == "zeit"]
        w = [v[k]["_j"] for (n, _), v in res.items() if n == "winter"]
        ci = [v["_ci"].get(k) for (n, _), v in res.items() if n == "zeit" and v["_ci"].get(k)]
        cis = "–" if k == "gbm" or not ci else ", ".join(f"[{P._s(a)}, {P._s(b)}]" for a, b in ci)
        L.append(f"| {t} | {P._s(np.mean(z) if z else float('nan'))} | {P._s(np.mean(w) if w else float('nan'))} | "
                 f"{P._s(min(w) if w else float('nan'))} | {cis} |")
    L += ["", "### Je Fold", "", "| Fold | Test | " + " | ".join(TITEL) + " |", "|---|---:|" + "---:|" * len(TITEL)]
    for (n, f), v in res.items():
        L.append(f"| {n} {f} | {v['_n']} | " + " | ".join(P._s(v[k]["_j"]) for k in TITEL) + " |")
    L += ["", "### Je Klasse (Zeit-Folds, Mittel)", "", "| Lerner | " + " | ".join(S.GROB_DE[c] for c in S.LERN) + " |",
          "|---|" + "---:|" * K]
    for k, t in TITEL.items():
        vals = [np.nanmean([v[k][c]["j"] for (n, _), v in res.items() if n == "zeit"]) for c in S.LERN]
        L.append(f"| {t} | " + " | ".join(P._s(x) for x in vals) + " |")
    if infos:
        L += ["", "Gewählte Einstellungen: " + "; ".join(f"{n} {f}: Netz {i.get('mlp')}, LogReg {i.get('logreg')}"
                                                       for (n, f), i in infos.items())]
    if weg:
        L += ["", "Ausgelassen (Zeitbudget oder Fehler): " + ", ".join(weg)]
    L += ["", f"Rechenzeit: {(time.time() - t_start) / 60:.0f} min.", ""]
    return L
