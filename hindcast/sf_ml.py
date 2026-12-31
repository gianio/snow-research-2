#!/usr/bin/env python3
"""Phase 2: Oberflächenkategorie aus beobachteten Schneeoberflächen lernen (nur intern).

Ziel: die gemeldete Oberfläche je Punkt und Exposition (8 Kategorien, Secrets SF1..), aus dem
SNOWPACK-Lauf an genau diesem Punkt (sf_-Ziele des Hindcasts).

Merkmale, nur was die App am Morgen auch kennt:
  S  SNOWPACK-Zustand: die Merkmale des App-Random-Forest (surface_rf_app.features: oberste
     Schicht, oberste 10 cm, App-Label, Lage, Monat) + Reif-Marker und Reifgrösse (.pro 0513/0514)
  W  Wetter der letzten Tage am Punkt (run_model.weather_features, wx_*)
  T  Gelände (run_model.terrain_features) + Tageszeit

Prüfung:
  - Aufteilung nach Wintern, nie zufällig: A = Training 2024/25, Test 2025/26 (Prüfwinter);
    B = umgekehrt. Meldungen am selben Tag hängen zusammen, ein Zufallssplit wäre zu optimistisch.
  - Hyperparameter vorab fest (kein Abstimmen auf dem Testwinter).
  - Doppelte Meldungen (gleicher Tag, Ort auf ~1 km, Exposition, Kategorie) zählen einmal.
  - Messlatten je Kategorie: Mehrheitsklasse und die feste Physik-Übersetzung aus Phase 1
    (physik_profile.mod_surface_flags). Mass je Kategorie: Treffer − Fehlalarm (Youden J),
    für ML aus der vorhergesagten Klasse, für die Physik aus dem Ja/Nein.
  - 95 %-Intervall der Differenz ML − Physik per Bootstrap über Beobachtungstage (gepaart).
  - Kontrolle: dasselbe Modell mit vertauschten Labels muss auf Zufallsniveau fallen.
  - Merkmalsgruppen einzeln dazu (S, S+W, S+W+T), damit sichtbar ist, was wirkt.
  - Mehrere Physik-Varianten (--exp): gleiche Ziele, gleiche Verfahren -> bringt bessere Physik
    nach dem Lernen noch etwas?
  - --obs: (1) Beobachter-Übereinstimmung: Meldungen am selben Tag, auf ~1 km, gleiche Exposition ->
    wie oft nennen zwei Meldungen dieselbe Kategorie (Obergrenze für «Anteil richtig»);
    (2) Merkmalsgruppe O: Anteile der Kategorien in Meldungen der VORTAGE im Umkreis (gleiche Exposition),
    nie vom selben Tag -> wie viel bringen Meldungen aus der Umgebung (setzt Live-Meldungen voraus).
  - --dichte (mit --obs): (3) Übereinstimmung zweier Meldungen nach Abstand, Tagen und Höhenunterschied
    (räumlich-zeitliche Korrelation, Zufallsniveau aus 100–300 km); (4) Ausdünnen der Vortagesmeldungen
    (100/50/20/5 %) -> Gewinn gegen Meldedichte; (5) je Kategorie: Treffer bei 5/10/20 % Fehlalarm und
    Fehlalarm bei 67 % Treffer (was Gewichte/Schwellen höchstens erreichen können).
  - --krusten: Krusten-Test. Merkmalsgruppe K = Krusten-Geschichte am Hang aus dem Antrieb (cr_*:
    Hang-Einstrahlung, Schmelzenergie, Schmelz-Gefrier-Zyklen, Regen seit Schneefall). Bringt K über
    S+W+T hinaus etwas für hart / Bruchharsch / feucht, lohnt ein eigenes Oberflächenmodul; sonst nicht.
  - --spez: Spezialisten. Alle --exp nach dem ersten sind Spezialisten-Läufe (z.B. Richards für nass,
    alte Basis für Neuschnee, Holtslag für Reif); ihr SNOWPACK-Zustand (S) kommt als Gruppe R dazu.
    Schneehöhe der Spezialisten ist egal, das Lernen nimmt nur, was hilft.
  - --assim (mit --obs): Meldungen ins Modell einrechnen (Nachführung wie optimale Interpolation):
    je Meldung der Vortage die Abweichung Meldung − Modellwahrscheinlichkeit (Modell ohne diese Meldung
    gerechnet), gewichtet mit den gemessenen Halbwertslängen (3 km, 2 Tage, 175 m), gleiche Exposition.
    (a) Nachführung direkt: P + Abweichung · Gewicht/(Gewicht + w0), w0 und Stärke nur im Trainingswinter
    gewählt; (b) Abweichungen als Merkmale I fürs Lernen.
  - --skiklassen --rf <surface_rf.json.gz>: gemeinsame Skiklassen (Stufe 1: Pulver / Nass / Kruste;
    Stufe 2: Pulver frisch/alt, Kruste brechend/tragend). Engine = App-Random-Forest (nicht an SF gelernt)
    auf die gemeinsamen Klassen abgebildet, mit und ohne Nachführung; Schwelle je Klasse so, dass im
    Trainingswinter 85 % Treffer erreicht werden («möglich»-Anzeige, mehrere Klassen je Ort erlaubt);
    gemessen im Testwinter: Treffer, Fehlalarm, wie oft mehr als eine Klasse angezeigt wird.
    Vergleich: internes LightGBM auf denselben Klassen.

Datenschutz: Daten nur aus Secrets; ausgegeben werden nur Kennzahlen je Gruppe. Kein Modell wird
gespeichert (Entscheid: vorerst nur intern).

  python hindcast/sf_ml.py --model-dir model --exp c_kt_p120="dl/out/model_c_kt_p120_*.jsonl" --out ml
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import surface_rf_app as APP  # noqa: E402
from surface_rf_train import make_ts  # noqa: E402
from physik_profile import mod_surface_flags  # noqa: E402

CATS = ["LOOSE_NEW_SNOW", "LOOSE_FACETS", "SURFACE_HOAR_SMALL", "SURFACE_HOAR_LARGE",
        "MOIST", "HARD", "BREAKABLE", "UNEVEN"]
PHYS_KEY = {"SURFACE_HOAR_SMALL": "SURFACE_HOAR", "SURFACE_HOAR_LARGE": "SURFACE_HOAR",
            "LOOSE_NEW_SNOW": "LOOSE_NEW_SNOW_T"}
MISS = -999.0
SEED = 20261212


def season_of(t):
    y, m = int(t[:4]), int(t[5:7])
    s = y if m >= 8 else y - 1
    return f"{s}/{(s + 1) % 100:02d}"


def labels(raw=None):
    import surf_obs as SO
    lab, seen = {}, set()
    for r in (raw if raw is not None else SO.load()):
        for side in ("north", "south", "flat"):
            c = r.get(side)
            if c not in CATS:
                continue
            key = (r["t"][:10], round(r["lat"], 2), round(r["lon"], 2), side, c)
            if key in seen:
                continue
            seen.add(key)
            lab[SO.point_id(r, side)] = {"y": CATS.index(c), "side": side, "t": r["t"], "lat": r["lat"], "lon": r["lon"]}
    return lab


SIDES = ("north", "south", "flat")
OBS_WIN = [(1, 10.0), (3, 10.0), (3, 30.0)]   # (Vortage, Radius km)


def obs_index(raw):
    from collections import defaultdict as dd
    by = dd(list)
    for r in raw:
        for side in SIDES:
            c = r.get(side)
            if c in CATS:
                by[r["t"][:10]].append((r["lat"], r["lon"], SIDES.index(side), CATS.index(c)))
    return {d: tuple(np.array(x) for x in zip(*v)) for d, v in by.items()}


def obs_features(idx, lab, ids):
    """Je Ziel und Fenster: Anteil jeder Kategorie unter den Meldungen der Vortage im Umkreis (gleiche Exposition)
    und deren Anzahl. Nur Vortage, darum keine Überschneidung mit der Meldung selbst."""
    from datetime import date, timedelta
    K = len(CATS)
    F = np.full((len(ids), len(OBS_WIN) * (K + 1)), MISS)
    for j, pid in enumerate(ids):
        L = lab[pid]
        d0 = date.fromisoformat(L["t"][:10])
        sd = SIDES.index(L["side"])
        cl = math.cos(math.radians(L["lat"]))
        for w, (nd, rad) in enumerate(OBS_WIN):
            cnt = np.zeros(K)
            for k in range(1, nd + 1):
                v = idx.get((d0 - timedelta(days=k)).isoformat())
                if v is None:
                    continue
                la, lo, s_, c_ = v
                sel = (s_ == sd) & (((la - L["lat"]) * 111.2) ** 2 + ((lo - L["lon"]) * 111.2 * cl) ** 2 <= rad * rad)
                cnt += np.bincount(c_[sel], minlength=K)
            n = cnt.sum()
            o = w * (K + 1)
            if n > 0:
                F[j, o:o + K] = cnt / n
            F[j, o + K] = n
    return F


DIST_BINS = [(0, 1), (1, 3), (3, 10), (10, 30), (100, 300)]


def agreement_curve(raw, lab, elev):
    """Anteil gleicher Kategorie bei zwei Meldungen (gleiche Exposition) nach Abstand und Tagen Abstand.
    Paare aus verschiedenen Meldungen; 100–300 km am selben Tag = Zufallsniveau der Jahreszeit."""
    from datetime import date, timedelta
    from collections import defaultdict as dd
    import surf_obs as SO
    by = dd(list)
    for r in raw:
        for side in SIDES:
            c = r.get(side)
            if c in CATS:
                pid = SO.point_id(r, side)
                by[r["t"][:10]].append((r["lat"], r["lon"], SIDES.index(side), CATS.index(c), r["t"],
                                        elev.get(pid, np.nan)))
    arr = {d: [np.array(x) for x in zip(*v)] for d, v in by.items()}
    cnt = np.zeros((len(DIST_BINS), 4, 2))
    EB = [(0, 150), (150, 400), (400, 5000)]
    ecnt = np.zeros((len(EB), 2))
    for d, A in arr.items():
        d0 = date.fromisoformat(d)
        for k in range(4):
            B = arr.get((d0 + timedelta(days=k)).isoformat())
            if B is None:
                continue
            la1, lo1, s1, c1, t1, e1 = A
            la2, lo2, s2, c2, t2, e2 = B
            cl = math.cos(math.radians(float(np.mean(la1))))
            D = np.sqrt(((la1[:, None] - la2[None, :]) * 111.2) ** 2 + ((lo1[:, None] - lo2[None, :]) * 111.2 * cl) ** 2)
            ok = s1[:, None] == s2[None, :]
            if k == 0:
                ok &= np.triu(np.ones_like(ok, dtype=bool), 1)
                ok &= ~((t1[:, None] == t2[None, :]) & (D < 0.01))
            same = c1[:, None] == c2[None, :]
            for b, (lo, hi) in enumerate(DIST_BINS):
                m_ = ok & (D >= lo) & (D < hi)
                cnt[b, k, 0] += m_.sum()
                cnt[b, k, 1] += (m_ & same).sum()
            if k <= 1:
                dE = np.abs(e1[:, None] - e2[None, :])
                m0 = ok & (D < 10) & np.isfinite(dE)
                for b, (lo, hi) in enumerate(EB):
                    m_ = m0 & (dE >= lo) & (dE < hi)
                    ecnt[b, 0] += m_.sum()
                    ecnt[b, 1] += (m_ & same).sum()
    return cnt, EB, ecnt


def roc_points(y, P, c):
    """Treffer bei 5/10/20 % Fehlalarm und Fehlalarm bei 67 % Treffer, aus der Wahrscheinlichkeit für c."""
    sc = P[:, c]
    pos, neg = np.sort(sc[y == c])[::-1], np.sort(sc[y != c])[::-1]
    out = []
    for fa in (0.05, 0.10, 0.20):
        thr = neg[min(len(neg) - 1, int(fa * len(neg)))]
        out.append(float((pos > thr).mean()))
    thr = pos[min(len(pos) - 1, int(0.67 * len(pos)))]
    out.append(float((neg > thr).mean()))
    return out


def observer_agreement(raw):
    """Meldungen am selben Tag, Ort auf 0.01° (~1 km), gleiche Exposition, verschiedene Meldungen (Zeit oder Ort):
    Anteil der Paare mit gleicher Kategorie, gesamt und je Kategorie; dazu mit zusammengelegten Nachbarn."""
    from collections import defaultdict as dd
    from itertools import combinations
    grp = dd(dict)
    for r in raw:
        for side in SIDES:
            c = r.get(side)
            if c in CATS:
                grp[(r["t"][:10], round(r["lat"], 2), round(r["lon"], 2), side)][(r["t"], r["lat"], r["lon"])] = CATS.index(c)
    merge = {CATS.index(c): g for c, g in [("HARD", "H"), ("BREAKABLE", "H"), ("UNEVEN", "H"),
                                            ("SURFACE_HOAR_SMALL", "R"), ("SURFACE_HOAR_LARGE", "R")]}
    pairs, same, same_m, n_grp = 0, 0, 0, 0
    per = np.zeros((len(CATS), 2))
    for g in grp.values():
        if len(g) < 2:
            continue
        n_grp += 1
        v = list(g.values())
        for a, b in combinations(v, 2):
            pairs += 1
            same += a == b
            same_m += merge.get(a, a) == merge.get(b, b)
            for x, y_ in ((a, b), (b, a)):
                per[x, 0] += 1
                per[x, 1] += x == y_
    return n_grp, pairs, same, same_m, per


def load(cl, pattern, lab, wx_keys=None, tr_keys=None, rf=None):
    """Merkmale je Ziel. wx_keys/tr_keys aus dem ersten Experiment, damit alle Varianten gleiche Spalten haben."""
    rows = {}
    for f in sorted(glob.glob(pattern)):
        for line in open(f, encoding="utf-8"):
            m = json.loads(line)
            pid = m["profile_id"]
            if pid not in lab or pid in rows or not m.get("model"):
                continue
            L = lab[pid]
            mm = m["model"]
            ts = make_ts(mm, False) if mm.get("layers") else {"n": 0}
            q = cl.assess_ski_quality(ts) if ts["n"] else {"label": "no_snow", "total_hs_cm": 0.0}
            s = APP.features(ts, q, m.get("run_elev"), m.get("run_slope"), m.get("run_aspect"), int(L["t"][5:7]))
            s += [float(mm.get("sh_mark") or 0) > 0, float(mm.get("sh_mm") or 0)]
            h = int(L["t"][11:13])
            wx = {k: v for k, v in (m.get("wx") or {}).items() if isinstance(v, (int, float))}
            tr = {k: v for k, v in (m.get("terrain") or {}).items() if isinstance(v, (int, float))}
            fl = mod_surface_flags(mm) if mm.get("layers") else {}
            prf = APP.proba_calibrated(rf, s[:len(APP.FEATURES)]) if rf is not None else None
            rows[pid] = (s, wx, tr, [math.sin(2 * math.pi * h / 24), math.cos(2 * math.pi * h / 24)], fl,
                         m.get("run_elev"), prf, q.get("label"))
    if wx_keys is None:
        wx_keys = sorted({k for r in rows.values() for k in r[1] if not k.startswith("cr_")})
        tr_keys = sorted({k for r in rows.values() for k in r[2]})
    return rows, wx_keys, tr_keys


def matrix(rows, ids, wx_keys, tr_keys):
    S = np.array([rows[i][0] for i in ids], dtype=np.float64)
    W = np.array([[rows[i][1].get(k, MISS) for k in wx_keys] for i in ids], dtype=np.float64).reshape(len(ids), -1)
    T = np.array([[rows[i][2].get(k, MISS) for k in tr_keys] + rows[i][3] for i in ids], dtype=np.float64)
    return [np.where(np.isfinite(x), x, MISS) for x in (S, W, T)]


def fit_predict(kind, Xtr, ytr, Xte, K):
    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier
        m = RandomForestClassifier(n_estimators=300, min_samples_leaf=10, class_weight="balanced_subsample",
                                   n_jobs=-1, random_state=SEED)
    elif kind == "lgbm":
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
                               random_state=SEED, verbose=-1)
    elif kind == "logreg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        med = np.array([np.median(c[c != MISS]) if (c != MISS).any() else 0.0 for c in Xtr.T])
        fix = lambda X: np.where(X == MISS, med, X)
        Xtr, Xte = fix(Xtr), fix(Xte)
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    m.fit(Xtr, ytr)
    P = np.zeros((len(Xte), K))
    P[:, m.classes_] = m.predict_proba(Xte)
    return P, m


def class_weights(kind, X, y, days, K, classes):
    """Gewicht je Kategorie auf die Wahrscheinlichkeiten (argmax(P * w)), nur aus dem Trainingswinter:
    Vorhersagen ausserhalb der Stichprobe (5 Gruppen nach Beobachtungstag), dann Gewichte so, dass das
    Mittel von Treffer − Fehlalarm dort am grössten ist (Koordinatensuche, 2 Durchgänge)."""
    from sklearn.model_selection import GroupKFold
    P = np.zeros((len(y), K))
    for a, b in GroupKFold(n_splits=5).split(X, y, days):
        P[b], _ = fit_predict(kind, X[a], y[a], X[b], K)
    w = np.ones(K)
    grid = [0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.6]
    score = lambda w: mean_j(per_class(y, ml_bin(P * w)), classes)
    for _ in range(2):
        for c in classes:
            cur = score(w)
            for g in grid:
                cand = np.where(np.arange(K) == c, g, w)
                sc = score(cand)
                if sc > cur + 1e-4:
                    cur, w = sc, cand
    return w


def per_class(y, pred_bin):
    """pred_bin[c] = Ja/Nein-Vektor je Kategorie -> (Treffer, Fehlalarm, J) je Kategorie."""
    out = {}
    for c in range(len(CATS)):
        yes, no = y == c, y != c
        if yes.sum() < 20:
            continue
        hit = pred_bin[c][yes].mean()
        fa = pred_bin[c][no].mean()
        out[c] = (hit, fa, hit - fa)
    return out


def ml_bin(P):
    a = P.argmax(1)
    return {c: a == c for c in range(P.shape[1])}


def phys_bin(rows, ids):
    return {c: np.array([bool(rows[i][4].get(PHYS_KEY.get(CATS[c], CATS[c]), False)) for i in ids])
            for c in range(len(CATS))}


def mean_j(pc, classes):
    v = [pc[c][2] for c in classes if c in pc]
    return float(np.mean(v)) if v else float("nan")


def boot_diff(y, days, bin_a, bin_b, classes, n=500):
    rng = np.random.default_rng(SEED)
    ud = np.unique(days)
    idx = {d: np.where(days == d)[0] for d in ud}
    diffs = []
    for _ in range(n):
        sel = np.concatenate([idx[d] for d in rng.choice(ud, len(ud))])
        ys = y[sel]
        a = per_class(ys, {c: bin_a[c][sel] for c in bin_a})
        b = per_class(ys, {c: bin_b[c][sel] for c in bin_b})
        diffs.append(mean_j(a, classes) - mean_j(b, classes))
    return np.nanpercentile(diffs, [2.5, 97.5])


HALF_KM, HALF_D, HALF_M = 3.0, 2.0, 175.0   # gemessene Halbwertslängen einer Meldung (Phase 2, Lauf 5)


def oof_probs(X, y, tr, te, days, K):
    """Modellwahrscheinlichkeit je Ziel, immer ohne das Ziel selbst gelernt: Trainingswinter in 5 Gruppen
    nach Tag (ausserhalb der Stichprobe), Testwinter aus dem ganzen Trainingswinter."""
    from sklearn.model_selection import GroupKFold
    P = np.zeros((len(y), K))
    itr, ite = np.where(tr)[0], np.where(te)[0]
    for a_, b_ in GroupKFold(n_splits=5).split(X[itr], y[itr], days[itr]):
        P[itr[b_]], _ = fit_predict("lgbm", X[itr[a_]], y[itr[a_]], X[itr[b_]], K)
    P[ite], _ = fit_predict("lgbm", X[itr], y[itr], X[ite], K)
    return P


class Innov:
    """Abweichung Meldung − Modell der Meldungen der Vortage (1–3 Tage, ≤ 30 km, gleiche Exposition)."""

    def __init__(self, common, lab, elev):
        self.n = len(common)
        self.lat = np.array([lab[p]["lat"] for p in common])
        self.lon = np.array([lab[p]["lon"] for p in common])
        self.side = np.array([SIDES.index(lab[p]["side"]) for p in common])
        self.el = np.array([elev.get(p, np.nan) for p in common], dtype=float)
        self.day = [lab[p]["t"][:10] for p in common]
        by = defaultdict(list)
        for j, d in enumerate(self.day):
            by[d].append(j)
        self.by = {d: np.array(v) for d, v in by.items()}
        from datetime import date, timedelta
        self.nb = []   # je Ziel: (Index der Nachbarmeldungen, Gewichte)
        for j in range(self.n):
            d0 = date.fromisoformat(self.day[j])
            cl = math.cos(math.radians(self.lat[j]))
            vs, ws = [], []
            for k in range(1, 4):
                v = self.by.get((d0 - timedelta(days=k)).isoformat())
                if v is None:
                    continue
                v = v[self.side[v] == self.side[j]]
                dist = np.sqrt(((self.lat[v] - self.lat[j]) * 111.2) ** 2 + ((self.lon[v] - self.lon[j]) * 111.2 * cl) ** 2)
                m = dist <= 30.0
                if not m.any():
                    continue
                v, dist = v[m], dist[m]
                dz = np.abs(self.el[v] - self.el[j])
                dz = np.where(np.isfinite(dz), dz, 300.0)
                vs.append(v)
                ws.append(0.5 ** (dist / HALF_KM) * 0.5 ** (k / HALF_D) * 0.5 ** (dz / HALF_M))
            self.nb.append((np.concatenate(vs), np.concatenate(ws)) if vs else (np.zeros(0, int), np.zeros(0)))

    def compute(self, P, y, K):
        D = np.eye(K)[y] - P
        F, Ws = np.zeros((self.n, K)), np.zeros(self.n)
        for j, (v, w) in enumerate(self.nb):
            if len(v):
                F[j] = (w[:, None] * D[v]).sum(0)
                Ws[j] = w.sum()
        return F, Ws


def nudge(P, F, Ws, w0, g):
    return P + g * F / (Ws + w0)[:, None]


def assim_block(a, fname, base, data, exps, common, lab, wx_keys, tr_keys, seas, y_all, days_all, tr, te,
                OB, classes, K, inn):
    yte, ytr = y_all[te], y_all[tr]
    days = days_all[te]
    S, W, T = matrix(data[base], common, wx_keys, tr_keys)
    X0 = np.hstack([S, W, T])
    cand = {"S+W+T": X0}
    R_all = None
    if a.spez and len(exps) > 1:
        Rs = {nm: matrix(data[nm], common, wx_keys, tr_keys)[0] for nm, _ in exps[1:]}
        for nm, R in Rs.items():
            cand[f"S+W+T+R({nm})"] = np.hstack([X0, R])
        if len(Rs) > 1:
            R_all = np.hstack(list(Rs.values()))
            cand["S+W+T+R(alle)"] = np.hstack([X0, R_all])
    out, P_of = {}, {}
    for g, X in cand.items():
        P, _ = fit_predict("lgbm", X[tr], ytr, X[te], K)
        out[g], P_of[g] = ml_bin(P), P
    if OB is not None:
        X = np.hstack([X0, OB])
        P, _ = fit_predict("lgbm", X[tr], ytr, X[te], K)
        out["S+W+T+O"], P_of["S+W+T+O"] = ml_bin(P), P
    info = []
    if a.assim and OB is not None:
        best_g = "S+W+T+R(alle)" if "S+W+T+R(alle)" in cand else "S+W+T"
        for g in dict.fromkeys(["S+W+T", best_g]):
            Xg = cand[g]
            Pf = oof_probs(Xg, y_all, tr, te, days_all, K)
            F, Ws = inn.compute(Pf, y_all, K)
            # (a) direkte Nachführung, w0/Stärke nur im Trainingswinter gewählt
            bestsc, bw = -9, (1.0, 1.0)
            for w0 in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0):
                for st in (0.5, 1.0, 1.5):
                    sc = mean_j(per_class(ytr, ml_bin(nudge(Pf[tr], F[tr], Ws[tr], w0, st))), classes)
                    if sc > bestsc:
                        bestsc, bw = sc, (w0, st)
            Pn = nudge(Pf[te], F[te], Ws[te], *bw)
            out[f"Nachführung {g}"], P_of[f"Nachführung {g}"] = ml_bin(Pn), Pn
            info.append(f"Nachführung {g}: w0 {bw[0]}, Stärke {bw[1]} (aus dem Trainingswinter)")
            # (b) Abweichungen als Merkmale
            I = np.hstack([F / (Ws + 1e-6)[:, None], Ws[:, None]])
            X = np.hstack([Xg, OB, I])
            P, _ = fit_predict("lgbm", X[tr], ytr, X[te], K)
            nm = "S+W+T+O+I" if g == "S+W+T" else "alles: S+W+T+R+O+I"
            out[nm], P_of[nm] = ml_bin(P), P
        cov = (Ws[te] > 0.05).mean()
        info.append(f"Ziele im Testwinter mit Nachführungs-Gewicht > 0.05 (≈ eine Meldung auf ~10 km am Vortag): {100 * cov:.0f} %")
    cols = list(out)
    pcs = {k: per_class(yte, out[k]) for k in cols}
    L = [f"### Spezialisten und Nachführung, Aufteilung {fname}", "",
         "Zellen: Treffer / Fehlalarm (vorhergesagte Klasse).", "",
         "| Kategorie | n | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for c in classes:
        L.append(f"| {CATS[c]} | {int((yte == c).sum())} | " + " | ".join(
            f"{100 * pcs[k][c][0]:.0f} / {100 * pcs[k][c][1]:.0f} %" if c in pcs[k] else "–" for k in cols) + " |")
    L.append("| **Mittel Treffer − Fehlalarm** | | " + " | ".join(f"**{mean_j(pcs[k], classes):+.2f}**" for k in cols) + " |")
    L.append("| Anteil richtig | | " + " | ".join(
        f"{100 * float(np.mean([out[k][c][i] for i, c in enumerate(yte)])):.0f} %" for k in cols) + " |")
    L += [""] + [f"- {t}" for t in info] + [""]
    pairs = [(k, "S+W+T") for k in cols if k.startswith("S+W+T+R")]
    if "S+W+T+O+I" in out:
        pairs += [("Nachführung S+W+T", "S+W+T"), ("S+W+T+O+I", "S+W+T+O")]
    if "alles: S+W+T+R+O+I" in out:
        pairs += [("alles: S+W+T+R+O+I", "S+W+T"), ("alles: S+W+T+R+O+I", "S+W+T+O")]
    for k1, k2 in pairs:
        lo, hi = boot_diff(yte, days, out[k1], out[k2], classes)
        L.append(f"- {k1} gegen {k2}: {mean_j(pcs[k1], classes) - mean_j(pcs[k2], classes):+.2f} "
                 f"(95 %-Intervall {lo:+.2f} bis {hi:+.2f})")
    L += ["", "Fehlalarm bei 67 % Treffer (Schwelle je Kategorie) / Treffer bei 10 % Fehlalarm:", "",
          "| Kategorie | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for c in classes:
        cells = []
        for k in cols:
            r = roc_points(yte, P_of[k], c)
            cells.append(f"{100 * r[3]:.0f} % / {100 * r[1]:.0f} %")
        L.append(f"| {CATS[c]} | " + " | ".join(cells) + " |")
    L.append("")
    return L


G1 = ["Pulver", "Nass", "Kruste"]
SF_TO_G1 = {"LOOSE_NEW_SNOW": 0, "LOOSE_FACETS": 0, "SURFACE_HOAR_SMALL": 0, "SURFACE_HOAR_LARGE": 0,
            "MOIST": 1, "HARD": 2, "BREAKABLE": 2}
RF_TO_G1 = {"powder": 0, "faceted": 0, "wet": 1, "crust": 2, "hard": 2}     # thin/none: wenig Schnee
BREAK_LABELS = {"breaking_crust", "fine_crust", "fine_crust_over_powder", "breaking_crust_over_powder",
                "fine_crust_over_weak", "breaking_crust_over_weak"}
CARRY_LABELS = {"carrying_crust", "carrying_crust_over_weak", "ice", "hard_pack", "settled", "wind_packed", "wind_slab"}
HIT_GOAL = 0.85


def rf_g1(P7, classes):
    out = np.zeros((len(P7), len(G1)))
    for j, c in enumerate(classes):
        if c in RF_TO_G1:
            out[:, RF_TO_G1[c]] += P7[:, j]
    return out


def thr_eval(Ptr, ytr, Pte, yte, goal=HIT_GOAL):
    """Schwelle je Klasse aus dem Trainingswinter (goal Treffer), dann im Testwinter: Treffer, Fehlalarm, Flags."""
    K = Ptr.shape[1]
    thr = np.array([np.quantile(Ptr[ytr == c, c], 1 - goal) if (ytr == c).sum() >= 20 else 1.0 for c in range(K)])
    F = Pte >= thr
    res = {c: ((F[yte == c, c]).mean(), (F[yte != c, c]).mean()) for c in range(K) if (yte == c).sum() >= 20}
    nflag = F.sum(1)
    return thr, res, [float((nflag == k).mean()) for k in range(K + 1)]


def skiklassen_block(fname, base, data, common, lab, wx_keys, tr_keys, y_all, days_all, tr, te, RF):
    rows = data[base]
    keep = np.array([CATS[y_all[i]] in SF_TO_G1 for i in range(len(common))])
    ids = [p for p, k in zip(common, keep) if k]
    y = np.array([SF_TO_G1[CATS[y_all[i]]] for i in range(len(common)) if keep[i]])
    trk, tek, dk = tr[keep], te[keep], days_all[keep]
    K = len(G1)
    P7 = np.array([rows[p][6] for p in ids], dtype=float)
    Prf = rf_g1(P7, RF["classes"])
    S, W, T = matrix(rows, ids, wx_keys, tr_keys)
    X = np.hstack([S, W, T])
    elev = {p: float(rows[p][5]) for p in ids if rows[p][5] is not None}
    inn = Innov(ids, lab, elev)
    eng = {"App-RF": Prf}
    Plg = oof_probs(X, y, trk, tek, dk, K)
    eng["intern LightGBM"] = Plg
    info = []
    for nm, P in list(eng.items()):
        F_, Ws = inn.compute(P, y, K)
        best, bw = -9, (1.0, 1.0)
        for w0 in (0.05, 0.1, 0.2, 0.5, 1.0, 2.0):
            for st in (0.5, 1.0, 1.5):
                sc = mean_j(per_class(y[trk], ml_bin(nudge(P[trk], F_[trk], Ws[trk], w0, st))), range(K))
                if sc > best:
                    best, bw = sc, (w0, st)
        eng[nm + " + Nachführung"] = nudge(P, F_, Ws, *bw)
        info.append(f"{nm} + Nachführung: w0 {bw[0]}, Stärke {bw[1]}")
    yte = y[tek]
    L = [f"### Skiklassen Stufe 1 (Pulver / Nass / Kruste), Aufteilung {fname}", "",
         f"{int(keep.sum())} Ziele (uneben weggelassen). Testwinter: " +
         ", ".join(f"{G1[c]} {int((yte == c).sum())}" for c in range(K)) + ". "
         "Engine App-RF: Random Forest der App (an SLF-Profilen gelernt, nie an diesen Meldungen), Klassen zusammengelegt.", "",
         "**Eine Klasse je Ort** (höchste Wahrscheinlichkeit): Treffer / Fehlalarm", "",
         "| Klasse | " + " | ".join(eng) + " |", "|---|" + "---|" * len(eng)]
    pcs = {nm: per_class(yte, ml_bin(P[tek])) for nm, P in eng.items()}
    for c in range(K):
        L.append(f"| {G1[c]} | " + " | ".join(f"{100 * pcs[n][c][0]:.0f} / {100 * pcs[n][c][1]:.0f} %" for n in eng) + " |")
    L.append("| Anteil richtig | " + " | ".join(
        f"{100 * float((P[tek].argmax(1) == yte).mean()):.0f} %" for P in eng.values()) + " |")
    L += ["", f"**Ziel {int(100 * HIT_GOAL)} % Treffer je Klasse** («möglich», Schwelle aus dem Trainingswinter, "
          "mehrere Klassen je Ort erlaubt): Treffer im Testwinter / Fehlalarm", "",
          "| Klasse | " + " | ".join(eng) + " |", "|---|" + "---|" * len(eng)]
    te_res, flags = {}, {}
    for nm, P in eng.items():
        thr, r, fl = thr_eval(P[trk], y[trk], P[tek], yte)
        te_res[nm], flags[nm] = r, fl
        info.append(f"{nm}: Schwellen " + ", ".join(f"{G1[c]} {thr[c]:.3f}" for c in range(K)))
    for c in range(K):
        L.append(f"| {G1[c]} | " + " | ".join(f"{100 * te_res[n][c][0]:.0f} / {100 * te_res[n][c][1]:.0f} %" for n in eng) + " |")
    L.append("| Orte mit 0 / 1 / 2 / 3 angezeigten Klassen | " + " | ".join(
        " / ".join(f"{100 * v:.0f}" for v in flags[n]) + " %" for n in eng) + " |")
    L += [""] + [f"- {t}" for t in info] + [""]
    # Stufe 2
    labs = [rows[p][7] for p in ids]
    sf_cat = {p: CATS[lab[p]["y"]] for p in ids}
    sel = [i for i, p in enumerate(ids) if tek[i] and sf_cat[p] in ("HARD", "BREAKABLE")]
    if sel:
        cnt = Counter((sf_cat[ids[i]], "brechend" if labs[i] in BREAK_LABELS else "tragend" if labs[i] in CARRY_LABELS
                       else "keine Kruste") for i in sel)
        L += ["**Stufe 2 Kruste** (beobachtete Kruste im Testwinter, App-Label des Modells):", "",
              "| beobachtet | Modell brechend | Modell tragend/hart | Modell keine Kruste |", "|---|---|---|---|"]
        for o, onm in (("BREAKABLE", "Bruchharsch"), ("HARD", "hart/tragend")):
            n = sum(v for (a_, _), v in cnt.items() if a_ == o) or 1
            L.append(f"| {onm} (n {n}) | " + " | ".join(f"{100 * cnt[(o, k)] / n:.0f} %" for k in ("brechend", "tragend", "keine Kruste")) + " |")
        L.append("")
    sel = [i for i, p in enumerate(ids) if tek[i] and SF_TO_G1[sf_cat[p]] == 0]
    if sel:
        pi = RF["classes"].index("powder") if "powder" in RF["classes"] else None
        fi = RF["classes"].index("faceted") if "faceted" in RF["classes"] else None
        if pi is not None and fi is not None:
            fresh = np.array([sf_cat[ids[i]] == "LOOSE_NEW_SNOW" for i in sel])
            mod_fresh = np.array([P7[i, pi] >= P7[i, fi] for i in sel])
            L += ["**Stufe 2 Pulver** (beobachteter Pulver im Testwinter): Modell sagt frisch (powder ≥ faceted) bei "
                  f"{100 * mod_fresh[fresh].mean():.0f} % der frischen und {100 * mod_fresh[~fresh].mean():.0f} % der "
                  f"alten/kantigen/Reif-Meldungen (n {int(fresh.sum())} / {int((~fresh).sum())}).", ""]
    return L


def main(a):
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from variant_a import classify as cl
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    L = ["# Phase 2: Oberfläche aus beobachteten Schneeoberflächen lernen (intern)", ""]
    try:
        import surf_obs as SO
        raw = SO.load()
        lab = labels(raw)
    except SystemExit as ex:
        L.append(f"_übersprungen: {ex}_")
        (out / "sf_ml.md").write_text("\n".join(L) + "\n", encoding="utf-8")
        print("\n".join(L))
        return
    exps = [e.split("=", 1) for e in a.exp]
    RF = APP.load(a.rf) if a.rf else None
    data, wx_keys, tr_keys = {}, None, None
    for nm, pat in exps:
        data[nm], wx_keys, tr_keys = load(cl, pat, lab, wx_keys, tr_keys, RF if nm == exps[0][0] else None)
    common = sorted(set.intersection(*[set(d) for d in data.values()]))
    cr_keys = sorted({k for i in common for k in data[exps[0][0]][i][1] if k.startswith("cr_")}) if a.krusten else []
    KR = None
    if cr_keys:
        KR = np.array([[data[exps[0][0]][i][1].get(k, MISS) for k in cr_keys] for i in common], dtype=np.float64)
        KR = np.where(np.isfinite(KR), KR, MISS)
        n_with = int((KR[:, 0] != MISS).sum())
    elif a.krusten:
        n_with = 0
    seas = np.array([season_of(lab[i]["t"]) for i in common])
    y_all = np.array([lab[i]["y"] for i in common])
    days_all = np.array([lab[i]["t"][:10] for i in common])
    side_all = np.array([lab[i]["side"] for i in common])
    winters = sorted(set(seas))
    L += [f"{len(common)} Ziele mit Modellwerten in allen Varianten ({', '.join(nm for nm, _ in exps)}), "
          f"nach Entfernen doppelter Meldungen. Winter: " + ", ".join(f"{w} {int((seas == w).sum())}" for w in winters) + ".",
          f"Merkmale: S {len(APP.FEATURES) + 2} (SNOWPACK + Reif-Marker), W {len(wx_keys)} (Wetter), "
          f"T {len(tr_keys) + 2} (Gelände + Tageszeit). Hyperparameter vorab fest.", "",
          "| Kategorie | " + " | ".join(f"n {w}" for w in winters) + " |", "|---|" + "---|" * len(winters)]
    for c, nm in enumerate(CATS):
        L.append(f"| {nm} | " + " | ".join(str(int(((y_all == c) & (seas == w)).sum())) for w in winters) + " |")
    L.append("")
    OB = None
    if a.obs:
        n_grp, pairs, same, same_m, per = observer_agreement(raw)
        L += ["## Beobachter-Übereinstimmung (Obergrenze)", "",
              f"{n_grp} Gruppen mit mindestens zwei Meldungen am selben Tag, auf ~1 km, gleiche Exposition; {pairs} Paare.", ""]
        if pairs >= 30:
            L += [f"- Gleiche Kategorie: **{100 * same / pairs:.0f} %** der Paare "
                  f"(zum Vergleich: Anteil richtig des gelernten Modells, siehe unten).",
                  f"- Mit zusammengelegten Nachbarn (hart/brüchig/uneben, Reif klein/gross): {100 * same_m / pairs:.0f} %.", "",
                  "| Kategorie | Meldungen in Paaren | andere Meldung gleich |", "|---|---|---|"]
            for c in range(len(CATS)):
                if per[c, 0] >= 20:
                    L.append(f"| {CATS[c]} | {int(per[c, 0])} | {100 * per[c, 1] / per[c, 0]:.0f} % |")
            L += ["", "_Ein Teil der Paare kann von derselben Person stammen; die Zahl ist dann eher zu hoch._", ""]
        idx = obs_index(raw)
        OB = obs_features(idx, lab, common)
        cov = [(OB[:, w * (len(CATS) + 1) + len(CATS)] > 0).mean() for w in range(len(OBS_WIN))]
        L += ["Merkmalsgruppe O (Meldungen der Vortage, gleiche Exposition): Ziele mit mindestens einer Meldung im Fenster: "
              + ", ".join(f"{nd} Tag(e) / {rad:.0f} km {100 * c:.0f} %" for (nd, rad), c in zip(OBS_WIN, cov)) + ".", ""]
        if a.dichte:
            elev = {pid: float(r[5]) for pid, r in data[exps[0][0]].items() if r[5] is not None}
            cnt, EB, ecnt = agreement_curve(raw, lab, elev)
            chance = cnt[-1, 0, 1] / max(cnt[-1, 0, 0], 1)
            L += ["## Wie weit reicht eine Meldung? (gleiche Exposition)", "",
                  "Anteil gleicher Kategorie bei zwei verschiedenen Meldungen; Zelle: Anteil (Paare). "
                  f"Zufallsniveau (100–300 km, selber Tag): {100 * chance:.0f} %.", "",
                  "| Abstand | selber Tag | 1 Tag später | 2 Tage | 3 Tage |", "|---|---|---|---|---|"]
            for b, (lo, hi) in enumerate(DIST_BINS):
                L.append(f"| {lo}–{hi} km | " + " | ".join(
                    f"{100 * cnt[b, k, 1] / cnt[b, k, 0]:.0f} % ({int(cnt[b, k, 0])})" if cnt[b, k, 0] >= 30 else "–"
                    for k in range(4)) + " |")
            L += ["", "Höhenunterschied (Abstand < 10 km, selber oder nächster Tag; Höhe des Modellpunkts):", "",
                  "| Höhenunterschied | Anteil gleich (Paare) |", "|---|---|"]
            for b, (lo, hi) in enumerate(EB):
                if ecnt[b, 0] >= 30:
                    L.append(f"| {lo}–{hi if hi < 5000 else '…'} m | {100 * ecnt[b, 1] / ecnt[b, 0]:.0f} % ({int(ecnt[b, 0])}) |")
            L.append("")
    inn = None
    if a.assim and OB is not None:
        elev = {pid: float(r[5]) for pid, r in data[exps[0][0]].items() if r[5] is not None}
        inn = Innov(common, lab, elev)
    folds = [("A", "2024/25", "2025/26"), ("B", "2025/26", "2024/25")]
    folds = [f for f in folds if f[1] in winters and f[2] in winters]
    K = len(CATS)
    base = exps[0][0]
    summary = []
    for fname, wtr, wte in folds:
        tr, te = seas == wtr, seas == wte
        ytr, yte = y_all[tr], y_all[te]
        classes = [c for c in range(K) if (ytr == c).sum() >= 50 and (yte == c).sum() >= 20]
        days = days_all[te]
        L += [f"## Aufteilung {fname}: Training {wtr}, Test {wte}" + (" (Prüfwinter)" if fname == "A" else ""), ""]
        res, probs = {}, {}
        for nm, _ in exps:
            S, W, T = matrix(data[nm], common, wx_keys, tr_keys)
            groups = {"S": S, "S+W": np.hstack([S, W]), "S+W+T": np.hstack([S, W, T])}
            if OB is not None:
                groups["O"] = OB
                groups["S+W+T+O"] = np.hstack([S, W, T, OB])
            if KR is not None and nm == base:
                groups["S+W+T+K"] = np.hstack([S, W, T, KR])
            ids_te = [i for i, k in zip(common, te) if k]
            res[(nm, "Physik-Übersetzung")] = phys_bin(data[nm], ids_te)
            if a.spez and nm != base:
                continue
            maj = np.bincount(ytr, minlength=K).argmax()
            res[(nm, "Mehrheitsklasse")] = {c: np.full(te.sum(), c == maj) for c in range(K)}
            kinds = [("lgbm", "S+W+T"), ("rf", "S+W+T"), ("logreg", "S+W+T"), ("lgbm", "S+W"), ("lgbm", "S")] \
                if nm == base else [("lgbm", "S+W+T")]
            if a.spez or a.assim:
                kinds = [("lgbm", "S+W+T")]
            if KR is not None and nm == base:
                kinds = [k for k in kinds if k[0] == "lgbm" and k[1] == "S+W+T"] + [("lgbm", "S+W+T+K")]
            if OB is not None:
                kinds = [k for k in kinds if k[0] == "lgbm"] + [("lgbm", "O"), ("lgbm", "S+W+T+O")]
                if nm == base:
                    # Persistenz: häufigste Kategorie der Vortage im engsten Fenster mit Meldungen, sonst Mehrheitsklasse
                    Kc = len(CATS)
                    pred = np.full(te.sum(), np.bincount(ytr, minlength=K).argmax())
                    Ot = OB[te]
                    for w in reversed(range(len(OBS_WIN))):
                        o = w * (Kc + 1)
                        has = Ot[:, o + Kc] > 0
                        pred[has] = Ot[has, o:o + Kc].argmax(1)
                    res[(nm, "Persistenz (Vortage)")] = {c: pred == c for c in range(K)}
            for kind, g in kinds:
                X = groups[g]
                P, m = fit_predict(kind, X[tr], ytr, X[te], K)
                res[(nm, f"{kind} {g}")] = ml_bin(P)
                probs[(nm, f"{kind} {g}")] = P
                if nm == base and kind == "lgbm" and g == "S+W+T":
                    wts = class_weights("lgbm", X[tr], ytr, days_all[tr], K, classes)
                    res[(nm, "lgbm S+W+T + Gewichte")] = ml_bin(P * wts)
                    wts_txt = ", ".join(f"{CATS[c]} {wts[c]:.1f}" for c in classes)
                    names = list(APP.FEATURES) + ["sh_mark", "sh_mm"] + [f"wx_{k}" for k in wx_keys] + \
                        [f"ter_{k}" for k in tr_keys] + ["hour_sin", "hour_cos"]
                    imp = sorted(zip(m.booster_.feature_importance("gain"), names), reverse=True)[:15]
                    tot = sum(m.booster_.feature_importance("gain")) or 1
                    imp_txt = ", ".join(f"{n} {100 * v / tot:.0f} %" for v, n in imp)
                    best_bin = res[(nm, f"{kind} {g}")]
            if nm == base:
                X = groups["S+W+T"]
                rng = np.random.default_rng(SEED)
                P, _ = fit_predict("lgbm", X[tr], rng.permutation(ytr), X[te], K)
                res[(nm, "Kontrolle: vertauschte Labels")] = ml_bin(P)
        # Tabelle je Kategorie
        cols = list(res)
        L += ["Zellen: Treffer / Fehlalarm. Letzte Zeile: Mittel von Treffer − Fehlalarm über die Kategorien "
              "(0 = Raten, 1 = perfekt).", "",
              "| Kategorie | n | " + " | ".join(f"{k[1]}" + (f" ({k[0]})" if len(exps) > 1 else "") for k in cols) + " |",
              "|---|---|" + "---|" * len(cols)]
        pcs = {k: per_class(yte, res[k]) for k in cols}
        for c in classes:
            L.append(f"| {CATS[c]} | {int((yte == c).sum())} | " + " | ".join(
                f"{100 * pcs[k][c][0]:.0f} / {100 * pcs[k][c][1]:.0f} %" if c in pcs[k] else "–" for k in cols) + " |")
        L.append("| **Mittel Treffer − Fehlalarm** | | " + " | ".join(f"**{mean_j(pcs[k], classes):+.2f}**" for k in cols) + " |")
        acc = {k: float(np.mean([res[k][c][i] for i, c in enumerate(yte)])) for k in cols if "Physik" not in k[1]}
        L.append("| Anteil richtig (eine Klasse) | | " + " | ".join(f"{100 * acc[k]:.0f} %" if k in acc else "–" for k in cols) + " |")
        if OB is not None:
            lo2, hi2 = boot_diff(yte, days, res[(base, "lgbm S+W+T+O")], res[(base, "lgbm S+W+T")], classes)
            dj2 = mean_j(pcs[(base, "lgbm S+W+T+O")], classes) - mean_j(pcs[(base, "lgbm S+W+T")], classes)
            L += ["", f"Meldungen der Vortage dazu (S+W+T+O gegen S+W+T, {base}): {dj2:+.2f}, 95 %-Intervall {lo2:+.2f} bis {hi2:+.2f}."]
            sel_o = OB[te][:, len(CATS)] > 0
            if sel_o.sum() >= 200 and (~sel_o).sum() >= 200:
                for lbl, msk in (("mit Meldung am Vortag ≤ 10 km", sel_o), ("ohne", ~sel_o)):
                    a1 = per_class(yte[msk], {c: v[msk] for c, v in res[(base, "lgbm S+W+T")].items()})
                    a2 = per_class(yte[msk], {c: v[msk] for c, v in res[(base, "lgbm S+W+T+O")].items()})
                    L.append(f"- {lbl} (n {int(msk.sum())}): S+W+T {mean_j(a1, classes):+.2f}, S+W+T+O {mean_j(a2, classes):+.2f}")
            if a.dichte:
                S_, W_, T_ = matrix(data[base], common, wx_keys, tr_keys)
                X0 = np.hstack([S_, W_, T_])
                L += ["", "**Ausdünnen der Vortagesmeldungen** (zufällig, Training und Test gleich; Mittel Treffer − Fehlalarm):", "",
                      "| behalten | Meldungen Vortag ≤ 10 km je Ziel (Mittel) | je 100 km² und Tag | Ziele mit ≥ 1 | Persistenz | S+W+T+O |",
                      "|---|---|---|---|---|---|"]
                rng2 = np.random.default_rng(SEED + 1)
                u = rng2.random(len(raw))
                for frac in (1.0, 0.5, 0.2, 0.05):
                    raw_f = [r for r, v in zip(raw, u) if v < frac]
                    OBf = obs_features(obs_index(raw_f), lab, common)
                    Kc = len(CATS)
                    Ot = OBf[te]
                    pred = np.full(te.sum(), np.bincount(ytr, minlength=K).argmax())
                    for w in reversed(range(len(OBS_WIN))):
                        o = w * (Kc + 1)
                        has = Ot[:, o + Kc] > 0
                        pred[has] = Ot[has, o:o + Kc].argmax(1)
                    jp = mean_j(per_class(yte, {c: pred == c for c in range(K)}), classes)
                    Xf = np.hstack([X0, OBf])
                    Pf, _ = fit_predict("lgbm", Xf[tr], ytr, Xf[te], K)
                    jm = mean_j(per_class(yte, ml_bin(Pf)), classes)
                    n1 = Ot[:, Kc]
                    L.append(f"| {100 * frac:.0f} % | {n1.mean():.1f} | {n1.mean() / (math.pi * 100) * 100:.1f} | "
                             f"{100 * (n1 > 0).mean():.0f} % | {jp:+.2f} | {jm:+.2f} |")
                L += ["", f"Ohne Meldungen (S+W+T): {mean_j(pcs[(base, 'lgbm S+W+T')], classes):+.2f}.", "",
                      "**Was Schwellen/Gewichte je Kategorie höchstens erreichen** (Prüf-Wahrscheinlichkeit der Kategorie, "
                      "alle Schwellen): Treffer bei 5 / 10 / 20 % Fehlalarm; Fehlalarm, wenn 67 % Treffer verlangt.", "",
                      "| Kategorie | S+W+T: Treffer bei 5/10/20 % FA | FA bei 67 % Treffer | S+W+T+O: Treffer bei 5/10/20 % FA | FA bei 67 % Treffer |",
                      "|---|---|---|---|---|"]
                for c in classes:
                    r1 = roc_points(yte, probs[(base, "lgbm S+W+T")], c)
                    r2 = roc_points(yte, probs[(base, "lgbm S+W+T+O")], c)
                    L.append(f"| {CATS[c]} | {100 * r1[0]:.0f} / {100 * r1[1]:.0f} / {100 * r1[2]:.0f} % | {100 * r1[3]:.0f} % | "
                             f"{100 * r2[0]:.0f} / {100 * r2[1]:.0f} / {100 * r2[2]:.0f} % | {100 * r2[3]:.0f} % |")
        if KR is not None:
            kk = (base, "lgbm S+W+T+K")
            lo3, hi3 = boot_diff(yte, days, res[kk], res[(base, "lgbm S+W+T")], classes)
            dj3 = mean_j(pcs[kk], classes) - mean_j(pcs[(base, "lgbm S+W+T")], classes)
            L += ["", f"**Krusten-Test** (K = {len(cr_keys)} Krusten-Merkmale aus dem Antrieb, vorhanden für {n_with} von {len(common)} Zielen): "
                  f"S+W+T+K gegen S+W+T {dj3:+.2f}, 95 %-Intervall {lo3:+.2f} bis {hi3:+.2f}.", "",
                  "| Kategorie | S+W+T: Treffer bei 10 % FA | FA bei 67 % Treffer | S+W+T+K: Treffer bei 10 % FA | FA bei 67 % Treffer |",
                  "|---|---|---|---|---|"]
            for c in classes:
                r1 = roc_points(yte, probs[(base, "lgbm S+W+T")], c)
                r2 = roc_points(yte, probs[kk], c)
                L.append(f"| {CATS[c]} | {100 * r1[1]:.0f} % | {100 * r1[3]:.0f} % | {100 * r2[1]:.0f} % | {100 * r2[3]:.0f} % |")
        if a.skiklassen and RF is not None:
            L += skiklassen_block(fname, base, data, common, lab, wx_keys, tr_keys, y_all, days_all, tr, te, RF)
        if a.spez or a.assim:
            L += assim_block(a, fname, base, data, exps, common, lab, wx_keys, tr_keys, seas, y_all, days_all,
                             tr, te, OB, classes, K, inn)
        lo, hi = boot_diff(yte, days, best_bin, res[(base, "Physik-Übersetzung")], classes)
        dj = mean_j(pcs[(base, "lgbm S+W+T")], classes) - mean_j(pcs[(base, "Physik-Übersetzung")], classes)
        L += ["", f"LightGBM (S+W+T) gegen Physik-Übersetzung ({base}): {dj:+.2f}, 95 %-Intervall {lo:+.2f} bis {hi:+.2f} "
              f"(Bootstrap über {len(np.unique(days))} Beobachtungstage).",
              f"Wichtigste Merkmale (LightGBM, Anteil am Gewinn): {imp_txt}.",
              f"Gewichte je Kategorie (aus dem Trainingswinter): {wts_txt}.", ""]
        # nach Exposition
        L += ["| Exposition | n | Physik-Übersetzung | LightGBM S+W+T |", "|---|---|---|---|"]
        for sd in ("north", "south", "flat"):
            sel = side_all[te] == sd
            if sel.sum() < 100:
                continue
            ph = per_class(yte[sel], {c: v[sel] for c, v in res[(base, "Physik-Übersetzung")].items()})
            ml = per_class(yte[sel], {c: v[sel] for c, v in best_bin.items()})
            L.append(f"| {sd} | {int(sel.sum())} | {mean_j(ph, classes):+.2f} | {mean_j(ml, classes):+.2f} |")
        L.append("")
        summary.append((fname, {k: mean_j(pcs[k], classes) for k in cols}))
    L += ["_Kein Modell gespeichert. Nur Kennzahlen je Gruppe; keine einzelne Meldung._", ""]
    (out / "sf_ml.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--exp", action="append", required=True)
    ap.add_argument("--out", default="ml")
    ap.add_argument("--obs", action="store_true")
    ap.add_argument("--dichte", action="store_true")
    ap.add_argument("--krusten", action="store_true")
    ap.add_argument("--spez", action="store_true")
    ap.add_argument("--assim", action="store_true")
    ap.add_argument("--skiklassen", action="store_true")
    ap.add_argument("--rf", default=None)
    main(ap.parse_args())
