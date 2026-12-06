#!/usr/bin/env python3
"""Kleines neuronales Netz für die Oberflächenklasse -- fairer Vergleich mit allen anderen Verfahren.

Ziel: die Oberflächenklasse, die ein SLF-Beobachter meldet (7 Klassen), aus dem SNOWPACK-Lauf am
virtuellen Hang. Daten und Kette genau wie beim ausgelieferten Random Forest (surface_rf_train.py).

Verfahren (alle mit denselben Splits: jeder Winter einmal Test, trainiert auf den übrigen):
  Mehrheitsklasse, App-Label (assess_ski_quality), SNOWPACK direkt (Beobachter-Regel auf das
  Modellprofil, wie compare.py), logistische Regression, Entscheidungsbaum (6 Ebenen), Random Forest
  (wie ausgeliefert, kalibriert), LightGBM, MLP (45 Merkmale), CNN (45 Merkmale + oberste 60 cm des
  Modellprofils als Schichtfolge), Mittel RF + CNN.

Sorgfalt:
  - Klassengewichte "balanced" für alle gelernten Verfahren (wie beim RF).
  - Netze: Standardisierung und Ersatzwerte nur aus den Trainingswintern; Early Stopping auf einem
    Trainingswinter (nie auf dem Testwinter), danach mit allen Trainingswintern und der gefundenen
    Epochenzahl neu trainiert; 5 Startwerte gemittelt, Streuung der Einzelnetze ausgewiesen.
  - Kontrolle: dasselbe MLP mit zufällig vertauschten Labels muss auf Zufallsniveau fallen.
  - Unsicherheit: Bootstrap über Beobachtungstage (Profile desselben Tages hängen zusammen),
    gepaart -- Differenz CNN/MLP gegen RF und gegen App-Label mit 95 %-Intervall.
  - Zusätzlich: Endmodelle auf allen Trainingswintern, Test auf 2026/27 (nie gesehen, wenige Profile).

  python hindcast/nn_surface.py --model-dir model --profiles "data/profiles_*.jsonl" \
      --model-out "dl/out/model_ilwr_damped_*.jsonl" --out ml
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import surface_rf_app as APP  # noqa: E402
from surface_rf_train import make_ts, season_of, oof, fit_iso, apply_iso, proba7, rf_fit  # noqa: E402

C = APP.CLASSES
K = len(C)
NEW = "2026/27"
SEEDS = [0, 1, 2, 3, 4]
DEPTH_CM, DZ = 60.0, 3.0
NB = int(DEPTH_CM / DZ)
SEQ_CH = ["density", "temp", "lw", "rg", "hard", "age", "dd", "sp"] + [f"g{i}" for i in range(10)] + ["mask"]


# ------------------------------------------------------------------ Daten
def load(a):
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from variant_a import classify as cl, slf_profiles as sp
    import compare as CMP
    profiles = {}
    for f in sorted({x for pat in a.profiles for x in glob.glob(pat)}):
        for line in open(f, encoding="utf-8"):
            p = json.loads(line)
            profiles[p["id"]] = p
    rows, seen = [], set()
    for src, pats in ((0, a.model_out), (1, a.extra or [])):
        for f in sorted({x for pat in pats for x in glob.glob(pat)}):
            for line in open(f, encoding="utf-8"):
                m = json.loads(line)
                if (src, m["profile_id"]) not in seen:
                    seen.add((src, m["profile_id"]))
                    rows.append((src, m))
    D = defaultdict(list)
    for src, m in rows:
        p = profiles.get(m["profile_id"])
        if not p or p.get("surface") not in C or not p.get("t"):
            continue
        ts = make_ts(m["model"], False)
        q = cl.assess_ski_quality(ts) if ts["n"] else {"label": "no_snow", "total_hs_cm": 0.0}
        D["id"].append(p["id"])
        D["src"].append(src)
        D["season"].append(season_of(p["t"]))
        D["day"].append(p["t"][:10])
        D["y"].append(C.index(p["surface"]))
        D["tab"].append(APP.features(ts, q, m.get("run_elev"), m.get("run_slope"), m.get("run_aspect"), int(p["t"][5:7])))
        D["seq"].append(seq_features(m["model"]))
        D["app"].append(C.index(APP.APP_TO_CLASS[q["label"]]) if APP.APP_TO_CLASS.get(q.get("label")) in C else -1)
        # SNOWPACK direkt: Beobachter-Regel auf das Modellprofil (wie compare.py, "Oberfläche Treffer")
        ml = CMP.model_layers(m["model"])
        mhs = m["model"].get("hs")
        mp = sp.Profile(pid="m", t=None, lat=0, lon=0, hs=mhs)
        mp.layers = [sp.Layer(L["bottom"], L["top"], L["form"], L["form2"], L["crust"], L["hardness"], L["wet"]) for L in ml]
        ms = sp.observed(mp)[0] if mhs is not None else None
        D["snp"].append(C.index(ms) if ms in C else -1)
    D["tab"] = np.array(D["tab"], dtype=np.float64)
    D["seq"] = np.array(D["seq"], dtype=np.float32)
    for k in ("y", "app", "snp", "src"):
        D[k] = np.array(D[k])
    D["season"] = np.array(D["season"])
    D["day"] = np.array(D["day"])
    ids0 = [i for i, s_ in zip(D["id"], D["src"]) if s_ == 0]
    assert len(set(ids0)) == len(ids0), "doppelte Profile"
    return D


def seq_features(model):
    """Oberste 60 cm des Modellprofils in 3-cm-Schritten ab der Oberfläche (Kanäle SEQ_CH)."""
    Ls = model.get("layers") or []
    out = np.zeros((len(SEQ_CH), NB), np.float32)
    if not Ls:
        return out
    hs = Ls[-1]["top"]
    j = len(Ls) - 1
    for k in range(NB):
        z = hs - (k + 0.5) * DZ
        if z <= 0:
            break
        while j > 0 and Ls[j]["bottom"] >= z:
            j -= 1
        L = Ls[j]

        def v(key, scale, f=lambda x: x):
            x = L.get(key)
            return 0.0 if x is None else f(float(x)) / scale
        out[0, k] = v("density", 500.0)
        out[1, k] = v("temp", 10.0)
        out[2, k] = v("lw", 5.0)
        out[3, k] = v("rg_mm", 2.0)
        out[4, k] = v("hardness", 6.0, abs)
        out[5, k] = v("age_d", 3.0, lambda x: math.log1p(max(0.0, x)))
        out[6, k] = v("dd", 1.0)
        out[7, k] = v("sp", 1.0)
        g = L.get("grain")
        if g is not None:
            out[8 + min(9, max(0, int(g) // 100)), k] = 1.0
        out[18, k] = 1.0
    return out


# ------------------------------------------------------------------ Merkmals-Vorbereitung (nur aus Training)
class Prep:
    def fit(self, X):
        X = np.where(X <= -998, np.nan, X)
        self.med = np.nanmedian(X, axis=0)
        self.med = np.where(np.isnan(self.med), 0.0, self.med)
        self.miss_cols = np.where(np.isnan(X).any(axis=0))[0]
        Z = self._fill(X)
        self.mu, self.sd = Z.mean(axis=0), Z.std(axis=0) + 1e-6
        return self

    def _fill(self, X):
        return np.where(np.isnan(X), self.med, X)

    def transform(self, X):
        X = np.where(X <= -998, np.nan, X)
        ind = np.isnan(X[:, self.miss_cols]).astype(np.float32)
        Z = (self._fill(X) - self.mu) / self.sd
        return np.hstack([np.clip(Z, -6, 6), ind]).astype(np.float32)


# ------------------------------------------------------------------ Netze
def nets():
    import torch
    import torch.nn as nn

    class MLP(nn.Module):
        def __init__(self, d_in):
            super().__init__()
            self.f = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(), nn.Dropout(0.3),
                                   nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, K))

        def forward(self, x, s=None):
            return self.f(x)

    class CNN(nn.Module):
        """Schichtfolge (Kanäle x Tiefe) -> 2 Faltungen -> Pooling über die Schneetiefe; dazu die 45 Merkmale."""
        def __init__(self, d_in):
            super().__init__()
            ch = len(SEQ_CH)
            self.conv = nn.Sequential(nn.Conv1d(ch, 24, 3, padding=1), nn.ReLU(),
                                      nn.Conv1d(24, 24, 3, padding=1), nn.ReLU())
            self.tab = nn.Sequential(nn.Linear(d_in, 48), nn.ReLU(), nn.Dropout(0.3))
            self.head = nn.Sequential(nn.Linear(48 + 24 * 3, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, K))

        def forward(self, x, s):
            h = self.conv(s)                                   # (B, 24, NB)
            m = s[:, -1:, :]                                   # Maske: wo Schnee ist
            cnt = m.sum(-1)
            n = cnt.clamp(min=1.0)
            mean = (h * m).sum(-1) / n
            mx = (h * m - (1 - m) * 1e4).max(-1).values * (cnt > 0.5).float()   # ohne Schnee: 0
            top = h[:, :, :2].mean(-1)                          # oberste 6 cm extra
            return self.head(torch.cat([self.tab(x), mean, mx, top], 1))
    return MLP, CNN


def train_net(kind, Xtr, Str, ytr, Xva=None, Sva=None, yva=None, epochs=None, seed=0, wts=None):
    """Mit Validierung: Early Stopping, gibt (Netz, beste Epoche). Ohne: feste Epochenzahl."""
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    MLP, CNN = nets()
    net = (MLP if kind == "mlp" else CNN)(Xtr.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    w = torch.tensor(wts, dtype=torch.float32)
    X, S, Y = torch.tensor(Xtr), torch.tensor(Str), torch.tensor(ytr, dtype=torch.long)
    best, best_ep, best_state, bad = 1e9, 0, None, 0
    max_ep = epochs or 300
    for ep in range(1, max_ep + 1):
        net.train()
        perm = torch.randperm(len(Y))
        for i in range(0, len(Y), 128):
            b = perm[i:i + 128]
            loss = F.cross_entropy(net(X[b], S[b]), Y[b], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epochs is None:
            net.eval()
            with torch.no_grad():
                vl = F.cross_entropy(net(torch.tensor(Xva), torch.tensor(Sva)),
                                     torch.tensor(yva, dtype=torch.long), weight=w).item()
            if vl < best - 1e-4:
                best, best_ep, bad = vl, ep, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 25:
                    break
    if epochs is None:
        net.load_state_dict(best_state)
        return net, best_ep
    return net, epochs


def predict_net(net, X, S):
    import torch
    net.eval()
    with torch.no_grad():
        return torch.softmax(net(torch.tensor(X), torch.tensor(S)), 1).numpy()


def class_weights(y):
    c = np.bincount(y, minlength=K).astype(float)
    w = np.where(c > 0, len(y) / (K * np.maximum(c, 1)), 0.0)
    return w


def fit_nets(kind, D, tr, te, log, shuffle=False):
    """5 Startwerte. Pro Startwert: Early Stopping mit dem letzten Trainingswinter als Validierung,
    dann neu auf allen Trainingswintern mit der gefundenen Epochenzahl. Gibt gemittelte und Einzel-W'keiten."""
    seas = D["season"]
    ws = sorted(set(seas[tr]))
    val_w = ws[-1]
    inner = tr[seas[tr] != val_w]
    val = tr[seas[tr] == val_w]
    y = D["y"].copy()
    if shuffle:
        rng = np.random.default_rng(123)
        y[tr] = rng.permutation(y[tr])
    P1 = Prep().fit(D["tab"][inner])
    P2 = Prep().fit(D["tab"][tr])
    singles, eps = [], []
    for sd in SEEDS:
        _, ep = train_net(kind, P1.transform(D["tab"][inner]), D["seq"][inner], y[inner],
                          P1.transform(D["tab"][val]), D["seq"][val], y[val], seed=sd, wts=class_weights(y[inner]))
        ep = max(5, ep)   # gleiche Epochenzahl; mehr Daten ergeben pro Epoche ohnehin mehr Schritte
        net, _ = train_net(kind, P2.transform(D["tab"][tr]), D["seq"][tr], y[tr], epochs=ep, seed=sd,
                           wts=class_weights(y[tr]))
        singles.append(predict_net(net, P2.transform(D["tab"][te]), D["seq"][te]))
        eps.append(ep)
        if shuffle:
            break
    log.append(f"{kind}{' (Labels vertauscht)' if shuffle else ''}: Epochen {eps} (Validierung {val_w})")
    return np.mean(singles, axis=0), singles


# ------------------------------------------------------------------ Kennzahlen
def metrics(y, pred, P=None):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    r = {"acc": accuracy_score(y, pred), "bal": balanced_accuracy_score(y, pred),
         "f1": f1_score(y, pred, average="macro", labels=sorted(set(y)), zero_division=0)}
    if P is not None:
        p = np.clip(P[np.arange(len(y)), y], 1e-6, 1)
        r["ll"] = float(-np.log(p).mean())
        conf, hit = P.max(1), (P.argmax(1) == y)
        bins = np.linspace(0, 1, 11)
        ece = 0.0
        for lo, hi in zip(bins[:-1], bins[1:]):
            k = (conf >= lo) & (conf < hi)
            if k.any():
                ece += k.mean() * abs(hit[k].mean() - conf[k].mean())
        r["ece"] = float(ece)
    return r


def boot_diff(y, a, b, days, n=2000, seed=0):
    """Gepaarter Bootstrap über Tage: Differenz (a - b) in Treffer und balancierten Treffern, 95 %."""
    from sklearn.metrics import balanced_accuracy_score
    rng = np.random.default_rng(seed)
    ud = np.unique(days)
    idx = {d: np.where(days == d)[0] for d in ud}
    da, db = [], []
    for _ in range(n):
        s = np.concatenate([idx[d] for d in rng.choice(ud, len(ud))])
        da.append((a[s] == y[s]).mean() - (b[s] == y[s]).mean())
        db.append(balanced_accuracy_score(y[s], a[s]) - balanced_accuracy_score(y[s], b[s]))
    q = lambda v: (np.mean(v), np.percentile(v, 2.5), np.percentile(v, 97.5))
    return q(da), q(db)


# ------------------------------------------------------------------ Hauptteil
def main(a):
    t0 = time.time()
    import torch
    torch.set_num_threads(4)
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    import lightgbm as lgb
    D = load(a)
    seas = D["season"]
    src = D["src"]
    old = np.where((seas != NEW) & (src == 0))[0]
    new = np.where((seas == NEW) & (src == 0))[0]
    W = sorted(set(seas[old]))
    # Zusatz-Winter (ERA5): nur Training, nie Winter, die auch als Test vorkommen
    ext = np.where((src == 1) & ~np.isin(seas, W + [NEW]))[0]
    EW = sorted(set(seas[ext]))
    MODES = [("nur ICON-Winter", np.array([], int))] + ([(f"plus {len(ext)} ERA5-Profile im Training", ext)] if len(ext) else [])
    L = ["# Kleines neuronales Netz für die Oberflächenklasse -- Vergleich mit allen Verfahren", "",
         f"{len(old)} Profile mit Oberflächenklasse in {', '.join(f'{w} ({(seas == w).sum()})' for w in W)}; "
         f"jeder Winter einmal Test. Zusätzlich {len(new)} Profile aus {NEW} (nie gesehen).", "",
         "Klassen (alle Winter): " + ", ".join(f"{C[k]} {v}" for k, v in sorted(Counter(D['y'][old]).items())), "",
         f"Eingänge: 45 Merkmale wie beim Random Forest (App-Kennzahlen, oberste Schicht, oberste 10 cm, Lage, Monat); "
         f"das CNN zusätzlich die obersten {DEPTH_CM:.0f} cm des Modellprofils in {DZ:.0f}-cm-Schritten "
         f"({len(SEQ_CH)} Kanäle: Dichte, Temperatur, Wasser, Korngrösse, Härte, Alter, Dendrizität, Sphärizität, Kornform, Maske).", ""]
    names = ["Mehrheitsklasse", "App-Label", "SNOWPACK direkt", "Logist. Regression", "Baum (6 Ebenen)",
             "Random Forest (ausgeliefert, kalibriert)", "LightGBM", "MLP (Netz)", "CNN (Netz, mit Schichtfolge)",
             "Mittel RF + CNN", "Kontrolle: MLP mit vertauschten Labels"]
    def fit_all(tr, te):
        out = {}
        y = D["y"]
        Xtr, Xte = D["tab"][tr], D["tab"][te]
        maj = Counter(y[tr]).most_common(1)[0][0]
        out["Mehrheitsklasse"] = (np.full(len(te), maj), None)
        out["App-Label"] = (D["app"][te], None)
        out["SNOWPACK direkt"] = (D["snp"][te], None)
        P = Prep().fit(Xtr)
        lr = LogisticRegression(max_iter=3000, class_weight="balanced", C=0.5).fit(P.transform(Xtr), y[tr])
        out["Logist. Regression"] = (None, expand(lr, lr.predict_proba(P.transform(Xte))))
        dt = DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, class_weight="balanced", random_state=0).fit(Xtr, y[tr])
        out["Baum (6 Ebenen)"] = (None, expand(dt, dt.predict_proba(Xte)))
        # RF wie ausgeliefert: balanced_subsample, isotonisch kalibriert aus Wahrscheinlichkeiten je Winter
        ylab = [C[k] for k in y]
        cal = fit_iso(oof(D["tab"], ylab, list(seas), list(tr)), [ylab[i] for i in tr])   # nur Trainingswinter
        rf = rf_fit(Xtr, [ylab[i] for i in tr])
        out["Random Forest (ausgeliefert, kalibriert)"] = (None, apply_iso(proba7(rf, Xte), cal))
        TRAIN_ACC["Random Forest (ausgeliefert, kalibriert)"].append((rf.predict(Xtr) == np.array([ylab[i] for i in tr])).mean())
        gb = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
                                reg_lambda=1.0, random_state=0, verbose=-1).fit(Xtr, y[tr])
        out["LightGBM"] = (None, expand(gb, gb.predict_proba(Xte)))
        Pm, sm = fit_nets("mlp", D, tr, te, log)
        Pc, sc = fit_nets("cnn", D, tr, te, log)
        out["MLP (Netz)"] = (None, Pm)
        out["CNN (Netz, mit Schichtfolge)"] = (None, Pc)
        out["Mittel RF + CNN"] = (None, (out["Random Forest (ausgeliefert, kalibriert)"][1] + Pc) / 2)
        Ps, _ = fit_nets("mlp", D, tr, te, log, shuffle=True)
        out["Kontrolle: MLP mit vertauschten Labels"] = (None, Ps)
        return out, sm, sc

    log = []
    res_all = {}
    for mode, EXT in MODES:
        L += [f"## Variante: {mode}" + (f" (Winter {', '.join(EW)}, nur Training)" if len(EXT) else ""), ""]
        PRED = {n: np.full(len(seas), -1) for n in names}
        PROB = {n: np.zeros((len(seas), K)) for n in names}
        SINGLE = defaultdict(list)
        TRAIN_ACC = defaultdict(list)

        for w in W:
            tr = np.concatenate([old[seas[old] != w], EXT])
            te = old[seas[old] == w]
            assert not set(np.array(D["id"])[tr]) & set(np.array(D["id"])[te])
            out, sm, sc = fit_all(tr, te)
            for n, (pred, P) in out.items():
                if P is not None:
                    PROB[n][te] = P
                    PRED[n][te] = P.argmax(1)
                else:
                    PRED[n][te] = pred
            for s in sm:
                SINGLE["MLP (Netz)"].append((w, te, s))
            for s in sc:
                SINGLE["CNN (Netz, mit Schichtfolge)"].append((w, te, s))
            print(f"{w} fertig ({time.time() - t0:.0f}s)", file=sys.stderr)

        y = D["y"]
        # ---- Gesamttabelle
        L += ["## Ergebnis: jeder Winter einmal Test", "",
              "| Verfahren | Treffer | balanc. Treffer | Makro-F1 | Log-Loss | Kalibrierfehler (ECE) |", "|---|---|---|---|---|---|"]
        res = {}
        for n in names:
            has_p = PROB[n][old].sum() > 0
            r = metrics(y[old], PRED[n][old], PROB[n][old] if has_p else None)
            res[n] = r
            L.append(f"| {n} | {r['acc']:.3f} | {r['bal']:.3f} | {r['f1']:.3f} | "
                     f"{r.get('ll', float('nan')):.3f} | {r.get('ece', float('nan')):.3f} |".replace("nan", "–"))
        L += ["", "_Log-Loss und ECE nur für Verfahren mit Wahrscheinlichkeiten; kleiner ist besser. "
              "Treffer bevorzugt die häufige Klasse Pulver, balancierte Treffer gewichten alle Klassen gleich._", ""]
        # ---- je Winter
        L += ["**Je Testwinter** (Treffer / balanciert)", "", "| Verfahren | " + " | ".join(W) + " |", "|---|" + "---|" * len(W)]
        for n in names[:-1]:
            cells = []
            for w in W:
                k = old[seas[old] == w]
                r = metrics(y[k], PRED[n][k])
                cells.append(f"{r['acc']:.3f} / {r['bal']:.3f}")
            L.append(f"| {n} | " + " | ".join(cells) + " |")
        L.append("")
        # ---- je Klasse
        L += ["**Erkannt je beobachteter Klasse** (Recall, alle Testwinter)", "",
              "| Verfahren | " + " | ".join(f"{c} ({(y[old] == k).sum()})" for k, c in enumerate(C)) + " |", "|---|" + "---|" * K]
        for n in names[:-1]:
            cells = []
            for k in range(K):
                m = old[y[old] == k]
                cells.append(f"{(PRED[n][m] == k).mean():.0%}" if len(m) else "–")
            L.append(f"| {n} | " + " | ".join(cells) + " |")
        L.append("")
        # ---- Streuung der Einzelnetze
        L += ["**Streuung der Netze über 5 Startwerte** (jeweils ein einzelnes Netz statt des Mittels)", "",
              "| Netz | Treffer: Mittel ± SD | balanc.: Mittel ± SD |", "|---|---|---|"]
        for n, lst in SINGLE.items():
            accs, bals = [], []
            for s_i in range(len(SEEDS)):
                pred = np.full(len(seas), -1)
                for (w, te, s) in [x for j, x in enumerate(lst) if j % len(SEEDS) == s_i]:
                    pred[te] = s.argmax(1)
                r = metrics(y[old], pred[old])
                accs.append(r["acc"])
                bals.append(r["bal"])
            L.append(f"| {n} | {np.mean(accs):.3f} ± {np.std(accs):.3f} | {np.mean(bals):.3f} ± {np.std(bals):.3f} |")
        L.append("")
        # ---- gepaarte Bootstrap-Vergleiche
        L += ["**Gepaarter Vergleich** (Bootstrap über Beobachtungstage, 2000 Wiederholungen; Differenz in Prozentpunkten, 95 %-Intervall)", "",
              "| Vergleich | Treffer | balanc. Treffer |", "|---|---|---|"]
        days = D["day"][old]
        for a_, b_ in (("CNN (Netz, mit Schichtfolge)", "Random Forest (ausgeliefert, kalibriert)"),
                       ("MLP (Netz)", "Random Forest (ausgeliefert, kalibriert)"),
                       ("CNN (Netz, mit Schichtfolge)", "MLP (Netz)"),
                       ("Mittel RF + CNN", "Random Forest (ausgeliefert, kalibriert)"),
                       ("CNN (Netz, mit Schichtfolge)", "App-Label"),
                       ("Random Forest (ausgeliefert, kalibriert)", "App-Label"),
                       ("LightGBM", "Random Forest (ausgeliefert, kalibriert)")):
            (m1, l1, h1), (m2, l2, h2) = boot_diff(y[old], PRED[a_][old], PRED[b_][old], days)
            L.append(f"| {a_} − {b_} | {100 * m1:+.1f} [{100 * l1:+.1f}, {100 * h1:+.1f}] | "
                     f"{100 * m2:+.1f} [{100 * l2:+.1f}, {100 * h2:+.1f}] |")
        L += ["", "_Enthält das Intervall 0, ist der Unterschied nicht gesichert._", ""]
        L += ["**Überanpassung**: RF trifft auf den eigenen Trainingsdaten im Mittel "
              f"{np.mean(TRAIN_ACC['Random Forest (ausgeliefert, kalibriert)']):.0%} (Test oben). "
              "Kontrolle mit vertauschten Labels: " + f"{res['Kontrolle: MLP mit vertauschten Labels']['acc']:.3f} / "
              f"{res['Kontrolle: MLP mit vertauschten Labels']['bal']:.3f} (Zufall balanciert = {1 / K:.3f}).", ""]
        # ---- 2026/27
        if len(new) >= 5:
            out, _, _ = fit_all(np.concatenate([old, EXT]), new)
            L += [f"## {NEW}: Endmodelle auf allen Trainingswintern, Test auf {len(new)} neuen Profilen", "",
                  "Zu wenige Profile für eine Aussage; nur als Plausibilitätsprüfung.", "",
                  "| Verfahren | Treffer | balanc. |", "|---|---|---|"]
            for n in names[:-1]:
                pred, P = out[n]
                pred = P.argmax(1) if P is not None else pred
                r = metrics(y[new], pred)
                L.append(f"| {n} | {r['acc']:.2f} ({int(round(r['acc'] * len(new)))}/{len(new)}) | {r['bal']:.2f} |")
            L.append("")
        res_all[mode] = res
        L += ["### Protokoll", "", "```"] + log + ["```", f"Laufzeit bisher {time.time() - t0:.0f} s", ""]
        log.clear()
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "nn_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
        json.dump({"metrics": res_all}, open(Path(a.out) / "nn_metrics.json", "w"), indent=1)
    print("\n".join(L))


def expand(model, p):
    """predict_proba auf alle 7 Klassen erweitern (fehlende Klassen im Training -> 0)."""
    out = np.zeros((len(p), K))
    for j, c in enumerate(model.classes_):
        out[:, int(c)] = p[:, j]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--profiles", nargs="+", required=True)
    ap.add_argument("--model-out", nargs="+", required=True)
    ap.add_argument("--extra", nargs="*", default=[], help="Zusatz-Modellläufe (z. B. ERA5), nur Training")
    ap.add_argument("--out", default="ml")
    main(ap.parse_args())
