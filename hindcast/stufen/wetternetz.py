"""Wetter-Netz: neuronales Netz auf rohen Wetter-Zeitreihen, an SF trainiert, fair verglichen mit der Physik.

Lerner (alle auf denselben Zielen, gleiche Aufteilungen, Einstellungen fest oder nur auf dem Training gewählt):
    netz_wetter        1D-Faltungsnetz: 72 h stündlich + 30 Tage täglich + Saison-Summen + Gelände
    gbm_wetter         Gradient Boosting auf denselben Wetterdaten (zusammengefasst) + Gelände
    gbm_physik         das Stufenmodell (SNOWPACK + snowclass + alte Klassen)
    gbm_physik_wetter  Stufenmodell + Wetterdaten als zusätzliche Merkmale
    netz+physik        Mittel der Wahrscheinlichkeiten Wetter-Netz und Stufenmodell
    app                App heute (ski6 mit RF, Zuordnung auf dem Training)

Aufteilungen: Zeit-Blöcke über Kreuz (A, B) und jeder ganze Winter als Test. Ein Zeitbudget verhindert, dass der
Job die Grenze reisst. Bericht nur mit Kennzahlen.

Fehlt PyTorch, wird das Netz durch ein Mehrschicht-Perzeptron (scikit-learn) auf den flachgelegten Reihen ersetzt
und das im Bericht vermerkt.
"""
from __future__ import annotations

import json
import time
from collections import Counter

import numpy as np

from . import merkmale as M
from . import modell as MD
from . import pruefung as P
from . import schema as S
from . import wetter as W

K = len(S.LERN)
LAPSE = -0.0065
LOG_KAN_H = [2, 3]          # Niederschlag, Schneefall: log1p
LOG_KAN_D = [2, 3]


# ------------------------------------------------------------------ Daten
def lade(rows, npz_files, log=print):
    """Zeilen mit Wetter verbinden -> (rows, H, D, A) mit Höhenkorrektur der Temperatur."""
    idx, H, D, A, Z = {}, [], [], [], []
    off = 0
    for f in npz_files:
        d = np.load(f)
        for i, k in enumerate(d["keys"]):
            idx[str(k)] = off + i
        H.append(d["H"]); D.append(d["D"]); A.append(d["A"]); Z.append(d["Z"])
        off += len(d["keys"])
    if not idx:
        return [], None, None, None
    H, D, A, Z = (np.concatenate(x) for x in (H, D, A, Z))
    keep, sel = [], []
    for r in rows:
        j = idx.get(W.key_von_zeile(r))
        if j is not None:
            keep.append(r); sel.append(j)
    sel = np.array(sel, int)
    H, D, A, Z = H[sel].astype(np.float32), D[sel].astype(np.float32), A[sel], Z[sel]
    dz = np.array([float(r["terrain"]["elev"]) for r in keep]) - Z
    corr = (LAPSE * np.nan_to_num(dz)).astype(np.float32)
    H[:, :, 0] += corr[:, None]
    D[:, :, 0] += corr[:, None]
    D[:, :, 1] += corr[:, None]
    A = np.concatenate([A, dz[:, None].astype(np.float32)], 1)
    log(f"  Wetter verbunden: {len(keep)} von {len(rows)} Zielen")
    return keep, H, D, A


def _static(rows):
    names = sorted({n for r in rows[:2000] for n in M.zeile_merkmale(r) if n.startswith(("ge.", "kx."))})
    return M.matrix(rows, names)


def _wetter_flach(H, D, A):
    """Zusammenfassung für Gradient Boosting: 30 Tage täglich + letzte 24 h stündlich + Saison."""
    return np.concatenate([D.reshape(len(D), -1), H[:, -24:, :].reshape(len(H), -1), A], 1)


# ------------------------------------------------------------------ Netz
def _norm_fit(H, D, A, St):
    H2, D2 = H.copy(), D.copy()
    H2[:, :, LOG_KAN_H] = np.log1p(np.clip(H2[:, :, LOG_KAN_H], 0, None))
    D2[:, :, LOG_KAN_D] = np.log1p(np.clip(D2[:, :, LOG_KAN_D], 0, None))
    st = {"H": (np.nanmean(H2, (0, 1)), np.nanstd(H2, (0, 1)) + 1e-6),
          "D": (np.nanmean(D2, (0, 1)), np.nanstd(D2, (0, 1)) + 1e-6),
          "A": (np.nanmean(A, 0), np.nanstd(A, 0) + 1e-6), "S": (np.nanmean(St, 0), np.nanstd(St, 0) + 1e-6)}
    return st


def _norm(H, D, A, St, st):
    H2, D2 = H.copy(), D.copy()
    H2[:, :, LOG_KAN_H] = np.log1p(np.clip(H2[:, :, LOG_KAN_H], 0, None))
    D2[:, :, LOG_KAN_D] = np.log1p(np.clip(D2[:, :, LOG_KAN_D], 0, None))
    f = lambda x, k: np.nan_to_num((x - st[k][0]) / st[k][1]).astype(np.float32)  # noqa: E731
    return f(H2, "H"), f(D2, "D"), f(A, "A"), f(St, "S")


def _torch_netz(nh, nd, na, ns):
    import torch.nn as nn

    class Netz(nn.Module):
        def __init__(self):
            super().__init__()
            self.h = nn.Sequential(nn.Conv1d(nh, 32, 5, padding=2), nn.ReLU(),
                                   nn.Conv1d(32, 32, 5, padding=4, dilation=2), nn.ReLU(),
                                   nn.Conv1d(32, 32, 5, padding=8, dilation=4), nn.ReLU())
            self.d = nn.Sequential(nn.Conv1d(nd, 32, 3, padding=1), nn.ReLU(),
                                   nn.Conv1d(32, 32, 3, padding=2, dilation=2), nn.ReLU())
            self.s = nn.Sequential(nn.Linear(na + ns, 64), nn.ReLU())
            self.out = nn.Sequential(nn.Linear(32 * 3 + 32 * 2 + 64, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, K))

        def forward(self, h, d, a, s):
            import torch
            xh = self.h(h.transpose(1, 2))
            xd = self.d(d.transpose(1, 2))
            z = torch.cat([xh.mean(2), xh.amax(2), xh[:, :, -1], xd.mean(2), xd[:, :, -1],
                           self.s(torch.cat([a, s], 1))], 1)
            return self.out(z)
    return Netz()


def _fit_netz(tr, va, seed, log=print, epochs=40, patience=6):
    """tr/va: (H, D, A, St, y_idx). Gibt eine Funktion proba(H, D, A, St) zurück."""
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    H, D, A, St, y = tr
    net = _torch_netz(H.shape[2], D.shape[2], A.shape[1], St.shape[1])
    cnt = np.bincount(y, minlength=K).astype(float)
    w = torch.tensor(len(y) / (K * np.maximum(cnt, 1)), dtype=torch.float32)
    lossf = torch.nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    T = [torch.from_numpy(x) for x in (H, D, A, St)] + [torch.from_numpy(y.astype(np.int64))]
    V = [torch.from_numpy(x) for x in va[:4]]
    yv = va[4]
    best, best_state, bad = -9.0, None, 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(y))
        for b in range(0, len(y), 512):
            ii = perm[b:b + 512]
            opt.zero_grad()
            loss = lossf(net(*(t[ii] for t in T[:4])), T[4][ii])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pv = torch.softmax(net(*V), 1).numpy()
        j = P.scores(list(np.array(S.LERN, dtype=object)[yv]), list(np.array(S.LERN, dtype=object)[pv.argmax(1)]))["_j"]
        if j > best + 1e-4:
            best, bad = j, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()

    def proba(H, D, A, St):
        with torch.no_grad():
            out = []
            for b in range(0, len(H), 4096):
                out.append(torch.softmax(net(*(torch.from_numpy(x[b:b + 4096]) for x in (H, D, A, St))), 1).numpy())
            return np.concatenate(out)
    return proba, best, ep + 1


def _netz_proba(trd, ted, val_mask, log=print, seeds=(0, 1, 2)):
    """Wetter-Netz trainieren (Torch, sonst MLP) und Testwahrscheinlichkeiten (balanciert) liefern."""
    H, D, A, St, y = trd
    st = _norm_fit(H[~val_mask], D[~val_mask], A[~val_mask], St[~val_mask])
    Hn, Dn, An, Sn = _norm(H, D, A, St, st)
    Ht, Dt, At, Stt = _norm(*ted, st)
    try:
        import torch  # noqa: F401  (nur prüfen, ob vorhanden)
        ps, info = [], []
        for s in seeds:
            pr, j, ep = _fit_netz((Hn[~val_mask], Dn[~val_mask], An[~val_mask], Sn[~val_mask], y[~val_mask]),
                                  (Hn[val_mask], Dn[val_mask], An[val_mask], Sn[val_mask], y[val_mask]), s, log)
            ps.append(pr(Ht, Dt, At, Stt))
            info.append(f"{ep} Epochen")
        return np.mean(ps, 0), "Faltungsnetz (PyTorch), " + ", ".join(info)
    except ImportError:
        from sklearn.neural_network import MLPClassifier
        X = np.concatenate([Hn.reshape(len(Hn), -1), Dn.reshape(len(Dn), -1), An, Sn], 1)
        Xt = np.concatenate([Ht.reshape(len(Ht), -1), Dt.reshape(len(Dt), -1), At, Stt], 1)
        m = MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-3, early_stopping=True, max_iter=200,
                          batch_size=256, random_state=0).fit(X, y)
        p = np.zeros((len(Xt), K))
        p[:, m.classes_] = m.predict_proba(Xt)
        prior = np.bincount(y, minlength=K) / len(y)
        p = p / np.maximum(prior, 1e-9)
        return p / p.sum(1, keepdims=True), "MLP (scikit-learn, ohne PyTorch)"


# ------------------------------------------------------------------ Gradient Boosting
def _gbm(Xtr, ytr, Xte, cat_mask=None):
    from sklearn.ensemble import HistGradientBoostingClassifier
    cnt = np.bincount(ytr, minlength=K).astype(float)
    sw = (len(ytr) / (K * np.maximum(cnt, 1)))[ytr]
    m = HistGradientBoostingClassifier(categorical_features=cat_mask, **MD.GBM)
    m.fit(Xtr, ytr, sample_weight=sw)
    p = np.zeros((len(Xte), K))
    p[:, m.classes_] = m.predict_proba(Xte)
    return p


# ------------------------------------------------------------------ Vergleich
TITEL = {"netz_wetter": "Wetter-Netz (rohe Zeitreihen)", "gbm_wetter": "Gradient Boosting auf Wetter",
         "gbm_physik": "Stufenmodell (Physik)", "gbm_physik_wetter": "Stufenmodell + Wetter",
         "netz+physik": "Mittel Wetter-Netz + Stufenmodell", "app": "App heute (ski6 mit RF)"}


def _jj(y, p):
    return P.scores(list(np.array(S.LERN, dtype=object)[y]), list(np.array(S.LERN, dtype=object)[p.argmax(1)]))


def vergleich(rows, H, D, A, budget_min=180.0, log=print):
    t0 = time.time()
    y = np.array([S.LERN.index(r["grob"]) for r in rows])
    St = _static(rows)
    Wf = _wetter_flach(H, D, A)
    pos = {id(r): i for i, r in enumerate(rows)}
    A_ = P.aufteilungen(rows)
    plan = [("zeit", f, tr, te) for f, tr, te in A_.get("zeit", [])] + \
           [("winter", f, tr, te) for f, tr, te in A_.get("winter", [])]
    res, weg, netz_info = {}, [], ""
    for name, f, tr, te in plan:
        el = (time.time() - t0) / 60
        if res and el + el / len(res) > budget_min:
            weg.append(f"{name} {f}")
            continue
        itr = np.array([pos[id(r)] for r in tr if MD.trainierbar(r)])
        ite = np.array([pos[id(r)] for r in te])
        if len(itr) < 500 or len(ite) < 100:
            weg.append(f"{name} {f} (zu wenig)")
            continue
        log(f"  Wetter-Netz {name} {f}: Training {len(itr)}, Test {len(ite)} ({el:.0f} min)")
        trr, ter = [rows[i] for i in itr], [rows[i] for i in ite]
        P_ = {}
        # Validierung fürs frühe Stoppen: jeder 5. 2-Wochen-Block des Trainings
        blocks = sorted({(r["season"], P._block(r)[0]) for r in trr})
        rank = {b: i for i, b in enumerate(blocks)}
        vm = np.array([rank[(r["season"], P._block(r)[0])] % 5 == 4 for r in trr])
        if vm.sum() < 50 or (~vm).sum() < 200:           # zu wenige Blöcke: zufällige 15 %
            vm = np.random.default_rng(0).random(len(trr)) < 0.15
        P_["netz_wetter"], netz_info = _netz_proba((H[itr], D[itr], A[itr], St[itr], y[itr]),
                                                   (H[ite], D[ite], A[ite], St[ite]), vm, log)
        P_["gbm_wetter"] = _gbm(np.concatenate([Wf[itr], St[itr]], 1), y[itr], np.concatenate([Wf[ite], St[ite]], 1))
        g = MD.trainiere(trr)
        P_["gbm_physik"] = MD.wahrscheinlichkeiten(g, ter)
        Xp_tr, Xp_te = M.matrix(trr, g["namen"]), M.matrix(ter, g["namen"])
        cat = np.array([n in MD.KATEGORISCH for n in g["namen"]] + [False] * Wf.shape[1])
        P_["gbm_physik_wetter"] = _gbm(np.concatenate([Xp_tr, Wf[itr]], 1), y[itr],
                                       np.concatenate([Xp_te, Wf[ite]], 1), cat)
        gp = P_["gbm_physik"] / P_["gbm_physik"].sum(1, keepdims=True)
        P_["netz+physik"] = (gp + P_["netz_wetter"]) / 2
        mp, ov = P.fit_mapping(trr, "ski6")
        P_["app"] = np.eye(K)[[S.LERN.index(mp.get(r.get("ski6"), ov)) for r in ter]]
        res[(name, f)] = {k: _jj(y[ite], v) for k, v in P_.items()}
        if name == "zeit":
            ref = list(np.array(S.LERN, dtype=object)[P_["gbm_physik"].argmax(1)])
            res[(name, f)]["_ci"] = {k: P.bootstrap(ter, ref, list(np.array(S.LERN, dtype=object)[v.argmax(1)]), n=300)
                                     for k, v in P_.items() if k != "gbm_physik"}
        res[(name, f)]["_n"] = len(ite)
    L = ["# Wetter-Netz gegen Physik (SF, ganze Schweiz)", "",
         "Nur Kennzahlen. Gleiche Ziele für alle Lerner (Ziele mit Wetter-Zeitreihe und allen Karten). "
         "Wetter: ERA5 über das Open-Meteo-Archiv, festes 20-km-Raster, Temperatur auf die Höhe des Ziels umgerechnet. "
         f"Netz: {netz_info or '–'}.", "",
         f"- Ziele: {len(rows)}; Winter: " + ", ".join(f"{s}/{(s + 1) % 100:02d}: {n}"
                                                      for s, n in sorted(Counter(r['season'] for r in rows).items())),
         "- Mass: Treffer − Fehlalarm (Mittel über die Klassen); Klammer: 95 %-Intervall des Unterschieds zum "
         "Stufenmodell (Bootstrap über Testtage).", "",
         "| Lerner | Zeit (Mittel) | Winter (Mittel) | Winter: schlechtester | Unterschied zum Stufenmodell (Zeit A, B) |",
         "|---|---:|---:|---:|---:|"]
    for k, t in TITEL.items():
        z = [v[k]["_j"] for (n, _), v in res.items() if n == "zeit"]
        w = [v[k]["_j"] for (n, _), v in res.items() if n == "winter"]
        ci = [v["_ci"][k] for (n, _), v in res.items() if n == "zeit" and k in v.get("_ci", {})]
        L.append(f"| {t} | {P._s(np.mean(z) if z else np.nan)} | {P._s(np.mean(w) if w else np.nan)} | "
                 f"{P._s(min(w) if w else np.nan)} | " + (", ".join(f"[{P._s(a)}, {P._s(b)}]" for a, b in ci) or "–") + " |")
    L += ["", "## Je Fold", "", "| Fold | Test | " + " | ".join(TITEL.values()) + " |", "|---|---:|" + "---:|" * len(TITEL)]
    for (n, f), v in res.items():
        L.append(f"| {n} {f} | {v['_n']} | " + " | ".join(P._s(v[k]["_j"]) for k in TITEL) + " |")
    L += ["", "## Je Klasse (Zeit-Folds, Mittel)", "", "| Lerner | " + " | ".join(S.GROB_DE[c] for c in S.LERN) + " |",
          "|---|" + "---:|" * K]
    for k, t in TITEL.items():
        vals = [np.nanmean([v[k][c]["j"] for (n, _), v in res.items() if n == "zeit"]) for c in S.LERN]
        L.append(f"| {t} | " + " | ".join(P._s(x) for x in vals) + " |")
    if weg:
        L += ["", "Ausgelassen: " + ", ".join(weg)]
    L += ["", f"Rechenzeit: {(time.time() - t0) / 60:.0f} min.", ""]
    return "\n".join(L) + "\n"


def main(rows_path, npz_files, out, budget_min=180.0, log=print):
    rows = [json.loads(x) for x in open(rows_path, encoding="utf-8") if x.strip()]
    rows = [r for r in rows if not S.pruefe_zeile(r) and r.get("grob") in S.LERN
            and r.get("va") is not None and r.get("rules") is not None]
    rows, H, D, A = lade(rows, npz_files, log)
    if not rows:
        md = "# Wetter-Netz\n\nKeine Ziele mit Wetter-Zeitreihe.\n"
    else:
        md = vergleich(rows, H, D, A, budget_min, log)
    from pathlib import Path
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(md, encoding="utf-8")
    print(md)
