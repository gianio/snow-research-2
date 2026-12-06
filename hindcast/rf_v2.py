#!/usr/bin/env python3
"""Random Forest anders aufgesetzt -- fünf Varianten gegen den ausgelieferten RF, gleiche Splits.

Ziel wie surface_rf_train.py: Oberflächenklasse des SLF-Beobachters (7 Klassen) aus dem SNOWPACK-Lauf.
Jeder ICON-Winter einmal Test, trainiert auf den übrigen; alles, was gelernt oder abgestimmt wird
(Kalibrierung, Entscheidungsfaktoren, Hyperparameter), kommt nur aus den Trainingswintern.

  0  RF wie ausgeliefert (200 Bäume, Blatt >= 10, balanced_subsample, isotonisch kalibriert)
  1  Entscheidungsregel: Faktor je Klasse auf die kalibrierten W'keiten (argmax(P * w)), w aus den
     Trainingswintern: max. balancierte Treffer bei höchstens 1 Pp. weniger Treffern. W'keiten bleiben gleich.
  2  + Wetter der letzten Tage (wx_*: Neuschnee, Stunden seit Schnee/Tauwetter, Temperatur, Sonne, Wind, Lee, ...)
  3  Stufenweise: [dünn/kein Schnee | nass | trocken] -> trocken: [Pulver | gebunden] -> gebunden:
     [Kruste | hart | Schwimmschnee]; dünn/kein: [dünn | kein]. W'keit = Produkt der Stufen, dann kalibriert.
  4a Hyperparameter verschachtelt gesucht (innen: jeder Trainingswinter einmal Validierung, Log-Loss)
  4b ExtraTrees, 4c Balanced Random Forest (je Baum gleich viele Beispiele je Klasse)
  5  Beobachter-Unsicherheit: Profile mit widersprechendem Nachbarprofil (gleicher Tag, <= 10 km,
     <= 300 m, ähnliche Lage) zählen halb
  K  Kombination, vorab festgelegt: 2 + 5 + 1

  python hindcast/rf_v2.py --model-dir model --profiles "data/profiles_*.jsonl" \
      --model-out "dl/out/model_ilwr_damped_*.jsonl" --out ml
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import time
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import surface_rf_app as APP  # noqa: E402
from surface_rf_train import make_ts, season_of, fit_iso, apply_iso, N_TREES, MIN_LEAF  # noqa: E402
from ml_v3 import _f, _asp  # noqa: E402
from nn_surface import metrics, boot_diff  # noqa: E402

C = APP.CLASSES
K = len(C)
NEW = "2026/27"
MISS = -999.0


# ------------------------------------------------------------------ Daten
def load(a):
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
    keep = []
    for m in rows:
        p = profiles.get(m["profile_id"])
        if p and p.get("surface") in C and p.get("t"):
            keep.append((m, p))
    wx_keys = sorted({k for m, _ in keep for k, v in (m.get("wx") or {}).items() if isinstance(v, (int, float))})
    D = defaultdict(list)
    for m, p in keep:
        ts = make_ts(m["model"], False)
        q = cl.assess_ski_quality(ts) if ts["n"] else {"label": "no_snow", "total_hs_cm": 0.0}
        D["id"].append(p["id"])
        D["season"].append(season_of(p["t"]))
        D["day"].append(p["t"][:10])
        D["y"].append(C.index(p["surface"]))
        D["tab"].append(APP.features(ts, q, m.get("run_elev"), m.get("run_slope"), m.get("run_aspect"), int(p["t"][5:7])))
        wx = m.get("wx") or {}
        D["wx"].append([float(wx[k]) if isinstance(wx.get(k), (int, float)) else MISS for k in wx_keys])
        D["has_wx"].append(bool(wx))
    n = len(D["id"])
    D["tab"] = np.array(D["tab"], dtype=np.float64)
    D["wx"] = np.array(D["wx"], dtype=np.float64) if wx_keys else np.zeros((n, 0))
    D["tab"] = np.where(np.isnan(D["tab"]), MISS, D["tab"])
    for k in ("y", "season", "day", "has_wx"):
        D[k] = np.array(D[k])
    D["w"] = observer_weights([profiles[i] for i in D["id"]])
    return D, wx_keys


def observer_weights(P, max_km=10, max_dz=300):
    """0.5 für Profile, denen ein Nachbarprofil (gleicher Tag, nah, ähnliche Lage) widerspricht, sonst 1."""
    by = defaultdict(list)
    for i, p in enumerate(P):
        if _f(p.get("lat")) is not None and _f(p.get("lon")) is not None:
            by[p["t"][:10]].append(i)
    w = np.ones(len(P))
    n_pair = n_dis = 0
    for d, ix in by.items():
        for x, i in enumerate(ix):
            for j in ix[x + 1:]:
                a, b = P[i], P[j]
                la, lb = _f(a["lat"]), _f(b["lat"])
                km = 111.2 * math.hypot(la - lb, (_f(a["lon"]) - _f(b["lon"])) * math.cos(math.radians(la)))
                za, zb = _f(a.get("elev")), _f(b.get("elev"))
                if km > max_km or (za is not None and zb is not None and abs(za - zb) > max_dz):
                    continue
                sa, sb = _f(a.get("slope")) or 0, _f(b.get("slope")) or 0
                if not (sa < 10 and sb < 10):
                    aa, ab = _asp(a), _asp(b)
                    if aa is None or ab is None or sa < 10 or sb < 10 or abs((aa - ab + 180) % 360 - 180) > 45:
                        continue
                n_pair += 1
                if a["surface"] != b["surface"]:
                    n_dis += 1
                    w[i] = w[j] = 0.5
    observer_weights.info = (n_pair, n_dis, int((w < 1).sum()))
    return w


# ------------------------------------------------------------------ Modelle
def _p7(model, X):
    p = model.predict_proba(X)
    out = np.zeros((len(X), K))
    for j, c in enumerate(model.classes_):
        out[:, int(c)] = p[:, j]
    return out


def rf(params=None, kind="rf"):
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    prm = dict(n_estimators=N_TREES, min_samples_leaf=MIN_LEAF, class_weight="balanced_subsample", n_jobs=-1, random_state=0)
    prm.update(params or {})

    def fit(X, y, w=None):
        if kind == "et":
            m = ExtraTreesClassifier(**prm)
        elif kind == "brf":
            from imblearn.ensemble import BalancedRandomForestClassifier
            q = {k: v for k, v in prm.items() if k != "class_weight"}
            # Untersampling auf die kleinste Klasse mit >= 50 Beispielen (sonst zieht 'none' mit 6 Profilen
            # jeden Baum auf ~40 Beispiele herunter); kleinere Klassen bleiben ganz.
            cnt = Counter(y.tolist())
            n_t = min([v for v in cnt.values() if v >= 50] or [max(cnt.values())])
            m = BalancedRandomForestClassifier(sampling_strategy={c: min(v, n_t) for c, v in cnt.items()},
                                               replacement=True, bootstrap=False, **q)
        else:
            m = RandomForestClassifier(**prm)
        m.fit(X, y, sample_weight=w)
        return lambda Z: _p7(m, Z)
    return fit


HIER = {"root": {0: [5, 6], 1: [2], 2: [0, 1, 3, 4]},      # dünn/kein | nass | trocken
        "thin": {0: [5], 1: [6]},
        "dry": {0: [0], 1: [1, 3, 4]},                      # Pulver | gebunden
        "bound": {0: [1], 1: [3], 2: [4]}}                  # Kruste | hart | Schwimmschnee
HIER_SUB = {("root", 0): "thin", ("root", 2): "dry", ("dry", 1): "bound"}


def hier():
    base = rf()

    def fit(X, y, w=None):
        nodes = {}
        for name, groups in HIER.items():
            cls = sorted(c for g in groups.values() for c in g)
            m = np.isin(y, cls)
            g_of = {c: g for g, cs in groups.items() for c in cs}
            yy = np.array([g_of[c] for c in y[m]])
            if len(set(yy)) < 2:
                const = np.bincount(yy, minlength=len(groups)) / len(yy)
                nodes[name] = lambda Z, c=const: np.tile(c, (len(Z), 1))
            else:
                f = base(X[m], yy, None if w is None else w[m])
                nodes[name] = lambda Z, f=f, n=len(groups): f(Z)[:, :n]

        def pred(Z):
            P = np.zeros((len(Z), K))

            def walk(name, mass):
                Q = nodes[name](Z)
                for g, cs in HIER[name].items():
                    sub = HIER_SUB.get((name, g))
                    if sub:
                        walk(sub, mass * Q[:, g])
                    else:
                        P[:, cs[0]] += mass * Q[:, g]
            walk("root", np.ones(len(Z)))
            return P
        return pred
    return fit


def calibrated(fit, X, y, seas, tr, te, w=None):
    """Fit auf tr, W'keiten für te; isotonisch kalibriert aus W'keiten je Trainingswinter (wie ausgeliefert).
    Gibt (kalibrierte W'keiten te, kalibrierte OOF-W'keiten tr)."""
    P_oof = np.zeros((len(tr), K))
    for v in sorted(set(seas[tr])):
        a = tr[seas[tr] != v]
        b = np.where(seas[tr] == v)[0]
        P_oof[b] = fit(X[a], y[a], None if w is None else w[a])(X[tr[b]])
    cal = fit_iso(P_oof, [C[k] for k in y[tr]])
    f = fit(X[tr], y[tr], None if w is None else w[tr])
    return apply_iso(f(X[te]), cal), apply_iso(P_oof, cal)


def learn_rule(P, y, slack=0.01):
    """Faktor je Klasse: max. balancierte Treffer, Treffer höchstens `slack` unter argmax."""
    from sklearn.metrics import balanced_accuracy_score
    acc0 = (P.argmax(1) == y).mean()
    grid = np.exp(np.linspace(-1.0, 1.5, 11))
    w = np.ones(K)

    def score(w):
        pr = (P * w).argmax(1)
        return balanced_accuracy_score(y, pr) if (pr == y).mean() >= acc0 - slack else -1
    best = score(w)
    for _ in range(3):
        for k in range(K):
            for g in grid:
                v = w.copy()
                v[k] = g
                s = score(v)
                if s > best + 1e-9:
                    best, w = s, v
    return w


TUNE_GRID = [dict(min_samples_leaf=l, max_features=f, max_depth=d)
             for l, f, d in product([3, 10, 25, 50], ["sqrt", 0.3, 0.5], [None, 12])]


def tune(X, y, seas, tr, log):
    """Innen jeder Trainingswinter einmal Validierung; Kriterium Log-Loss (unkalibriert)."""
    best, arg = 1e9, None
    for prm in TUNE_GRID:
        ll = []
        for v in sorted(set(seas[tr])):
            a, b = tr[seas[tr] != v], tr[seas[tr] == v]
            P = rf(dict(prm, n_estimators=100))(X[a], y[a])(X[b])
            ll.append(-np.log(np.clip(P[np.arange(len(b)), y[b]], 1e-4, 1)).mean())
        if np.mean(ll) < best:
            best, arg = np.mean(ll), prm
    log.append(f"Feinschliff: {arg} (innerer Log-Loss {best:.3f})")
    return arg


# ------------------------------------------------------------------ Hauptteil
def main(a):
    t0 = time.time()
    D, wx_keys = load(a)
    seas, y = D["season"], D["y"]
    old = np.where(seas != NEW)[0]
    new = np.where(seas == NEW)[0]
    W = sorted(set(seas[old]))
    Xb = D["tab"]
    Xw = np.hstack([D["tab"], D["wx"]]) if D["wx"].shape[1] else None
    npair, ndis, nw = observer_weights.info
    L = ["# Random Forest anders aufgesetzt -- fünf Varianten gegen den ausgelieferten RF", "",
         f"{len(old)} Profile in {', '.join(f'{w} ({(seas == w).sum()})' for w in W)}, jeder Winter einmal Test; "
         f"{len(new)} Profile aus {NEW} als Zusatztest. {D['has_wx'][old].mean():.0%} der Profile mit Wetter-Merkmalen "
         f"({len(wx_keys)}: {', '.join(wx_keys)}).", "",
         f"Beobachter-Paare (gleicher Tag, <= 10 km, <= 300 m, ähnliche Lage): {npair}, davon {ndis} uneinig "
         f"({ndis / max(1, npair):.0%}); {nw} Profile erhalten Gewicht 0.5.", ""]
    names = ["0 RF ausgeliefert", "1 RF + Entscheidungsregel", "2 RF + Wetter", "3 Stufenweise",
             "4a RF Feinschliff (verschachtelt)", "4b ExtraTrees", "4c Balanced RF (Untersampling)", "5 RF + Beobachter-Gewichte",
             "K Kombination 2+5+1"]
    if Xw is None:
        names = [n for n in names if not n.startswith(("2", "K"))]
    log = []

    def run(tr, te):
        out = {}
        P0, O0 = calibrated(rf(), Xb, y, seas, tr, te)
        out["0 RF ausgeliefert"] = P0
        wr = learn_rule(O0, y[tr])
        log.append("Entscheidungsfaktoren " + ", ".join(f"{c} {float(v):.2f}" for c, v in zip(C, wr)))
        out["1 RF + Entscheidungsregel"] = (P0, wr)
        if Xw is not None:
            out["2 RF + Wetter"] = calibrated(rf(), Xw, y, seas, tr, te)[0]
        out["3 Stufenweise"] = calibrated(hier(), Xb, y, seas, tr, te)[0]
        out["4a RF Feinschliff (verschachtelt)"] = calibrated(rf(tune(Xb, y, seas, tr, log)), Xb, y, seas, tr, te)[0]
        out["4b ExtraTrees"] = calibrated(rf(kind="et"), Xb, y, seas, tr, te)[0]
        out["4c Balanced RF (Untersampling)"] = calibrated(rf(kind="brf"), Xb, y, seas, tr, te)[0]
        out["5 RF + Beobachter-Gewichte"] = calibrated(rf(), Xb, y, seas, tr, te, w=D["w"])[0]
        if Xw is not None:
            Pk, Ok = calibrated(rf(), Xw, y, seas, tr, te, w=D["w"])
            out["K Kombination 2+5+1"] = (Pk, learn_rule(Ok, y[tr]))
        return out

    def unpack(v):
        if isinstance(v, tuple):
            P, w = v
            return P, (P * w).argmax(1)
        return v, v.argmax(1)

    PRED = {n: np.full(len(y), -1) for n in names}
    PROB = {n: np.zeros((len(y), K)) for n in names}
    for w in W:
        tr, te = old[seas[old] != w], old[seas[old] == w]
        for n, v in run(tr, te).items():
            PROB[n][te], PRED[n][te] = unpack(v)
        print(f"{w} fertig ({time.time() - t0:.0f}s)", file=sys.stderr)

    yo = y[old]
    L += ["## Ergebnis: jeder Winter einmal Test", "",
          "| Variante | Treffer | balanc. Treffer | Makro-F1 | Log-Loss | Kalibrierfehler (ECE) |", "|---|---|---|---|---|---|"]
    res = {}
    for n in names:
        r = metrics(yo, PRED[n][old], PROB[n][old])
        res[n] = r
        L.append(f"| {n} | {r['acc']:.3f} | {r['bal']:.3f} | {r['f1']:.3f} | {r['ll']:.3f} | {r['ece']:.3f} |")
    L += ["", "_Log-Loss und ECE bewerten die W'keiten (kleiner ist besser); bei 1 und K sind die W'keiten dieselben "
          "wie bei 0 bzw. 2+5, nur die angezeigte Klasse ändert sich._", ""]
    L += ["**Je Testwinter** (Treffer / balanciert)", "", "| Variante | " + " | ".join(W) + " |", "|---|" + "---|" * len(W)]
    for n in names:
        cells = []
        for w in W:
            k = old[seas[old] == w]
            r = metrics(y[k], PRED[n][k])
            cells.append(f"{r['acc']:.3f} / {r['bal']:.3f}")
        L.append(f"| {n} | " + " | ".join(cells) + " |")
    L += ["", "**Erkannt je beobachteter Klasse** (Recall)", "",
          "| Variante | " + " | ".join(f"{c} ({(yo == k).sum()})" for k, c in enumerate(C)) + " |", "|---|" + "---|" * K]
    for n in names:
        L.append(f"| {n} | " + " | ".join(f"{(PRED[n][old][yo == k] == k).mean():.0%}" if (yo == k).any() else "–"
                                          for k in range(K)) + " |")
    L += ["", "**Gepaarter Vergleich mit dem ausgelieferten RF** (Bootstrap über Beobachtungstage, 2000x; "
          "Prozentpunkte, 95 %-Intervall; Log-Loss-Differenz: negativ = besser)", "",
          "| Variante − RF ausgeliefert | Treffer | balanc. Treffer | Log-Loss |", "|---|---|---|---|"]
    days = D["day"][old]
    rng = np.random.default_rng(1)
    ud = np.unique(days)
    idx = {d: np.where(days == d)[0] for d in ud}
    ll = lambda n: -np.log(np.clip(PROB[n][old][np.arange(len(old)), yo], 1e-6, 1))
    l0 = ll(names[0])
    for n in names[1:]:
        (m1, a1, b1), (m2, a2, b2) = boot_diff(yo, PRED[n][old], PRED[names[0]][old], days)
        dl = ll(n) - l0
        bs = []
        for _ in range(2000):
            s = np.concatenate([idx[d] for d in rng.choice(ud, len(ud))])
            bs.append(dl[s].mean())
        L.append(f"| {n} | {100 * m1:+.1f} [{100 * a1:+.1f}, {100 * b1:+.1f}] | {100 * m2:+.1f} [{100 * a2:+.1f}, "
                 f"{100 * b2:+.1f}] | {dl.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] |")
    L += ["", "_Enthält das Intervall 0, ist der Unterschied nicht gesichert._", ""]

    if len(new) >= 5:
        out = run(old, new)
        L += [f"## {NEW}: Endmodelle auf allen vier Wintern, Test auf {len(new)} neuen Profilen (nur Plausibilität)", "",
              "| Variante | Treffer | balanc. |", "|---|---|---|"]
        for n in names:
            _, pr = unpack(out[n])
            r = metrics(y[new], pr)
            L.append(f"| {n} | {r['acc']:.2f} ({int(round(r['acc'] * len(new)))}/{len(new)}) | {r['bal']:.2f} |")
        L.append("")
    L += ["### Protokoll", "", "```"] + log + ["```", f"Laufzeit {time.time() - t0:.0f} s", ""]
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "rf_v2_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    json.dump(res, open(o / "rf_v2_metrics.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--profiles", nargs="+", required=True)
    ap.add_argument("--model-out", nargs="+", required=True)
    ap.add_argument("--out", default="ml")
    main(ap.parse_args())
