"""Stufe 2: Grobklasse gelernt (Gradient Boosting) + Gesamtvorhersage über alle drei Stufen.

Einstellungen fest (dieselben wie im geprüften kombi-Training); gelernt wird nur auf Trainingszeilen.
Gewicht einer Zeile = Gewicht der Quelle x Gewicht der Meldung x Ausgleich der Klassen.

Das Modell wird nur verschlüsselt gespeichert (es ist aus nicht öffentlichen Daten gelernt).
Beim Laden wird geprüft, dass Format, Merkmal- und scikit-learn-Version passen: sonst Abbruch mit
klarer Meldung statt stiller Fehlvorhersagen.
"""
from __future__ import annotations

import gzip
import io
import pickle
from collections import Counter
from datetime import datetime, timezone

import numpy as np

from . import merkmale as M
from . import schema as S
from . import stufen as ST

FORMAT = "stufenmodell/1"
GBM = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0,
           random_state=0)
KATEGORISCH = ("kl.ski6", "kl.ski18", "kl.rules", "kl.rules_rid", "kl.comb", "kl.comb_rid", "st.crust_kind")


def trainierbar(r: dict) -> bool:
    q = S.QUELLEN.get(r.get("quelle"))
    return bool(q and q["training"]) and r.get("grob") in S.LERN and not r.get("holdout")


def gewichte(rows, quell_gewicht=None):
    qg = {k: v["gewicht"] for k, v in S.QUELLEN.items()}
    qg.update(quell_gewicht or {})
    w = np.array([qg[r["quelle"]] * float(r.get("w") or 1.0) for r in rows])
    y = [r["grob"] for r in rows]
    tot = Counter()
    for yi, wi in zip(y, w):
        tot[yi] += wi
    k = len(tot)
    return w * np.array([w.sum() / (k * tot[yi]) for yi in y])


def trainiere(rows, ohne=(), quell_gewicht=None, info=None):
    from sklearn import __version__ as skv
    from sklearn.ensemble import HistGradientBoostingClassifier
    tr = [r for r in rows if trainierbar(r)]
    if len({r["grob"] for r in tr}) < 2:
        raise ValueError("zu wenig Klassen im Training")
    names = M.namen(tr, ohne=ohne)
    X = M.matrix(tr, names)
    y = np.array([r["grob"] for r in tr])
    cat = np.array([n in KATEGORISCH for n in names])
    gbm = HistGradientBoostingClassifier(categorical_features=cat if cat.any() else None, **GBM)
    gbm.fit(X, y, sample_weight=gewichte(tr, quell_gewicht))
    return {"format": FORMAT, "schema": S.SCHEMA_VERSION, "merkmal_version": M.MERKMAL_VERSION,
            "stufen_version": ST.STUFEN_VERSION, "param": dict(ST.PARAM), "sklearn": skv,
            "namen": names, "klassen": list(gbm.classes_), "gbm": gbm,
            "daten": {"n": len(tr), "quellen": dict(Counter(r["quelle"] for r in tr)),
                      "winter": {str(k): v for k, v in sorted(Counter(r["season"] for r in tr).items())},
                      "klassen": dict(Counter(r["grob"] for r in tr))},
            "trainiert": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), **(info or {})}


def wahrscheinlichkeiten(model, rows) -> np.ndarray:
    """(n, 5) in der Reihenfolge schema.LERN (fehlende Klassen = 0)."""
    P = model["gbm"].predict_proba(M.matrix(rows, model["namen"]))
    out = np.zeros((len(rows), len(S.LERN)))
    for j, c in enumerate(model["klassen"]):
        out[:, S.LERN.index(c)] = P[:, j]
    return out


def vorhersage(model, rows, tor=True):
    """Alle drei Stufen: [{grob, p, fein, warum, unsicher, zweite}]."""
    P = wahrscheinlichkeiten(model, rows)
    param = model.get("param") or ST.PARAM
    out = []
    for r, p in zip(rows, P):
        m = M.zeile_merkmale(r)
        g = ST.stufe1(m, param) if tor else None
        order = np.argsort(-p)
        if g is None:
            g = S.LERN[int(order[0])]
        fein, warum = ST.stufe3(g, m, param)
        out.append({"grob": g, "p": float(p[order[0]]), "zweite": S.LERN[int(order[1])],
                    "unsicher": g != "kein_schnee" and float(p[order[0]]) < param["unsicher_p"],
                    "fein": fein, "warum": warum})
    return out


def speichere(model, path, key):
    import datafile
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as g:
        pickle.dump(model, g, protocol=5)
    open(path, "wb").write(datafile.encrypt_bytes(buf.getvalue(), key))


def lade(path, key):
    import datafile
    from sklearn import __version__ as skv
    raw = gzip.decompress(datafile.decrypt_bytes(open(path, "rb").read(), key))
    model = pickle.loads(raw)
    if model.get("format") != FORMAT:
        raise ValueError(f"unbekanntes Modellformat {model.get('format')}")
    if model["merkmal_version"] != M.MERKMAL_VERSION:
        raise ValueError(f"Merkmal-Version {model['merkmal_version']} != {M.MERKMAL_VERSION}: neu trainieren")
    if model["sklearn"].split(".")[:2] != skv.split(".")[:2]:
        raise ValueError(f"scikit-learn {model['sklearn']} beim Training, jetzt {skv}: gleiche Version installieren")
    return model
