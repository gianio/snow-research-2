#!/usr/bin/env python3
"""Skiklassen-Engine: regelbasierte Ereignis-Logik je Hang und Tageszeit, geeicht an beobachteten
Schneeoberflächen (SF, Secrets), geprüft im anderen Winter und an SLF-Profilen (nur intern).

Klassen (gemeinsam mit SF): Pulver (frisch / alt-locker), Nass (Sulz / faul), Kruste (Sonne / Wind /
Regen-Kälte), Hart-gesetzt, Wenig Schnee (< 20 cm, Zusatz nass / gefroren / locker). Reif und uneben
nur als Zusatzmerkmal; brechend / tragend nur, wenn der Test es trägt.

Entscheidungsfolge (je Ziel, aus den App-Zeitreihen des Hindcasts, run_model.app_digest "ev" und
weather_slots "wxs": 6-h-Fenster über 10 Tage):
  1) genug Schnee? HS < 3 cm: kein Schnee; HS < 20 cm: Wenig Schnee (nass / gefroren / locker)
  2) jetzt nass? Wasser in den obersten 5 cm (top_lw) >= wet_lw -> Nass; Sulz, wenn die Oberfläche
     letzte Nacht gefroren war (App «refrozen» oder ein trockenes Fenster in den letzten 24 h), sonst faul
  3) das letzte Ereignis entscheidet: Schneefall (24 h >= snow_mm) -> Pulver frisch (<= fresh_h) /
     alt-locker (noch lockere Auflage >= loose_cm) / Hart-gesetzt; Schmelzen (top_lw >= melt_lw) und
     wieder gefroren -> Kruste Sonne; Windtransport (Wind >= wind_ms mit lockerem Schnee, oder App-Windindex
     >= scour) -> Kruste Wind; Regen (>= rain_mm) -> Kruste Regen-Kälte
  4) sonst (kein Ereignis in 10 Tagen): locker-kantig -> Pulver alt-locker, sonst Hart-gesetzt
  Nicht verwendet: crust_thick (meist 0) und Dichte-Schwellen oben (Modell 40–75 kg/m³ zu locker).

Wahrscheinlichkeiten: je Ausgang der Folge × Exposition × Tageszeit eine Trefferquote-Tabelle aus dem
Trainingswinter (8 SF-Kategorien, geglättet zum Ausgang allein) -> Wahrscheinlichkeit je Klasse; Anzeige
sicher (>= 0.8) / wahrscheinlich (>= 0.5) / möglich (Schwelle für 85 % Treffer im Trainingswinter).
Darauf die Nachführung mit Meldungen der Vortage (sf_ml.Innov, wie Phase 2 Lauf 6).

Prüfung: Schwellen und Tabellen nur im Trainingswinter (A: 2024/25 -> Test 2025/26, B: umgekehrt).
Vergleich: ski6 nach Regeln (App main), ski6 mit RF (RF_MAP=1 wie live), App-RF (Klassen zusammengelegt),
Physik-Übersetzung, intern LightGBM S+W+T (Messlatte). Zweite Wahrheit: SLF-Profile (alle Winter im Lauf).

Datenschutz: SF nur aus Secrets, SLF-Profile nur aus dem Cache des Laufs; ausgegeben werden nur Kennzahlen
je Gruppe und die Modellwerte an den Fallbeispiel-Zielen (keine Beobachtung). Kein gelerntes Modell
wird gespeichert.

  python hindcast/ski_engine.py --model-dir model --app-dir app --rf rf_app.json.gz \
      --exp "dl/out/model_c_kt_p120_*.jsonl" --profiles "data/profiles_*.jsonl" --out ml
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sf_ml as SM  # noqa: E402
import surface_rf_app as APP  # noqa: E402
from surface_rf_train import make_ts  # noqa: E402

CATS = SM.CATS
K8 = len(CATS)
G1 = ["Pulver", "Nass", "Kruste"]
SF_G1 = SM.SF_TO_G1                                       # UNEVEN: keine G1-Klasse
CL_G1 = {"powder": 0, "faceted": 0, "wet": 1, "crust": 2, "hard": 2}    # ski6 / SLF-Profil
SIDES = ("north", "south", "flat")

LEAVES = ["PF", "PA", "NS", "NF", "KS", "KW", "KR", "HG", "WN", "WG", "WL", "--"]
LEAF_NAME = {"PF": "Pulver frisch", "PA": "Pulver alt-locker", "NS": "Nass Sulz", "NF": "Nass faul",
             "KS": "Kruste Sonne", "KW": "Kruste Wind", "KR": "Kruste Regen-Kälte", "HG": "Hart-gesetzt",
             "WN": "Wenig Schnee nass", "WG": "Wenig Schnee gefroren", "WL": "Wenig Schnee locker",
             "--": "kein Schnee"}
LEAF_G1 = np.array([0, 0, 1, 1, 2, 2, 2, 2, 1, 2, 0, -1])
TOP = {"PF": "Pulver", "PA": "Pulver", "NS": "Nass", "NF": "Nass", "KS": "Kruste", "KW": "Kruste", "KR": "Kruste",
       "HG": "Hart-gesetzt", "WN": "Wenig Schnee", "WG": "Wenig Schnee", "WL": "Wenig Schnee", "--": "kein Schnee"}
NS_ = 40                       # 6-h-Fenster (10 Tage)
SLOT_H = 6

# Startwerte (Physik/App) und Raster für die Eichung im Trainingswinter
P0 = {"wet_lw": 1.0, "snow_mm": 5.0, "fresh_h": 48, "loose_cm": 5.0, "melt_lw": 0.3, "wind_ms": 12.0,
      "scour": 0.45, "rain_mm": 1.0}
GRID = {"wet_lw": [0.1, 0.3, 0.5, 1.0, 2.0, 3.0], "snow_mm": [2.0, 3.0, 5.0, 8.0, 12.0],
        "fresh_h": [24, 36, 48, 72, 96, 144], "loose_cm": [2.0, 5.0, 10.0, 20.0],
        "melt_lw": [0.1, 0.3, 0.5, 1.0, 2.0], "wind_ms": [6.0, 8.0, 10.0, 12.0, 15.0, 99.0],
        "scour": [0.3, 0.45, 0.6, 0.8, 9.0], "rain_mm": [0.3, 1.0, 2.0, 5.0, 99.0]}
LEVELS = (0.8, 0.5)            # sicher, wahrscheinlich


# ── Daten ──────────────────────────────────────────────────────────────────

def _series(d, k, n=NS_, fill=0.0):
    v = (d or {}).get(k)
    if not v:
        return np.full(n, np.nan if fill is None else fill)
    v = [np.nan if x is None else float(x) for x in v][-n:]
    v = [np.nan] * (n - len(v)) + v
    a = np.array(v, float)
    return a if fill is None else np.where(np.isfinite(a), a, fill)


def load_rows(pattern, want, cl, RF):
    """Je Ziel in `want`: Engine-Eingaben, App-Klasse (Regeln), RF-Wahrscheinlichkeiten (App-RF)."""
    out = {}
    for f in sorted(glob.glob(pattern)):
        for line in open(f, encoding="utf-8"):
            m = json.loads(line)
            pid = m["profile_id"]
            if pid not in want or pid in out:
                continue
            app, wxs = m.get("app") or {}, m.get("wxs")
            if not app.get("ev") or not wxs or not m.get("model"):
                continue
            ev, mm = app["ev"], app.get("m") or {}
            r = {q: _series(wxs, q) for q in ("snow", "rain", "vw")}
            r["ta_min"] = _series(wxs, "ta_min", fill=None)
            r["top_lw"] = _series(ev, "top_lw")
            r["powder"] = _series(ev, "powder_depth_cm")
            r["scour"] = _series(ev, "wind_scour")
            r["hs_ser"] = _series(ev, "total_hs_cm")
            for k, k2 in (("hs_now", "total_hs_cm"), ("toplw_now", "top_lw"), ("powder_now", "powder_depth_cm"),
                          ("facet_now", "powder_facet"), ("refrozen_now", "refrozen"), ("slw_now", "surface_lw")):
                r[k] = float(mm.get(k2) or 0.0)
            r["sh_now"] = float((ev.get("last") or {}).get("sh_surface") or 0.0)
            r["k6"] = int(app.get("k6", 1))
            r["ski6"] = app.get("mod") or "hard"
            mod = m["model"]
            ts = make_ts(mod, False) if mod.get("layers") else {"n": 0}
            q = cl.assess_ski_quality(ts) if ts["n"] else {"label": "no_snow", "total_hs_cm": 0.0}
            month = int(want[pid][5:7])
            s = APP.features(ts, q, m.get("run_elev"), m.get("run_slope"), m.get("run_aspect"), month)
            r["rf"] = APP.proba_calibrated(RF, s[:len(APP.FEATURES)]) if RF is not None else None
            r["elev"] = m.get("run_elev")
            r["sh_mark"] = float(mod.get("sh_mark") or 0) > 0
            out[pid] = r
    return out


def stack(rows, ids):
    keys = [k for k in rows[ids[0]] if isinstance(rows[ids[0]][k], np.ndarray)]
    D = {k: np.array([rows[i][k] for i in ids]) for k in keys}
    for k in ("hs_now", "toplw_now", "powder_now", "facet_now", "refrozen_now", "slw_now", "sh_now", "k6"):
        D[k] = np.array([rows[i][k] for i in ids], float)
    D["sh_mark"] = np.array([rows[i]["sh_mark"] for i in ids])
    return D


# ── Engine ─────────────────────────────────────────────────────────────────

def _last(ev):
    """Index des letzten Fensters mit Ereignis (0 = ältestes, NS_-1 = jetzt), -1 = keins."""
    any_ = ev.any(1)
    return np.where(any_, ev.shape[1] - 1 - np.argmax(ev[:, ::-1], 1), -1)


def _roll(a, w):
    c = np.cumsum(np.pad(a, ((0, 0), (w, 0))), 1)
    return c[:, w:] - c[:, :-w]


def engine(D, p):
    """-> (Ausgang je Ziel als Index in LEAVES, Hilfsgrössen)."""
    n = len(D["hs_now"])
    S = D["snow"].shape[1]
    hs, tl = D["hs_now"], D["toplw_now"]
    snow24 = _roll(D["snow"], 4)
    i_snow = _last((snow24 >= p["snow_mm"]) & (D["snow"] >= 0.3))
    i_melt = _last(D["top_lw"] >= p["melt_lw"])
    loose = (D["powder"] >= 2.0) | (snow24 >= 1.0)
    i_wind = _last(((D["vw"] >= p["wind_ms"]) & loose) | (D["scour"] >= p["scour"]))
    i_rain = _last(D["rain"] >= p["rain_mm"])
    # letztes Ereignis; bei Gleichstand im selben Fenster: Regen > Schnee > Wind > Schmelzen
    E = np.stack([i_rain * 4 + 3, i_snow * 4 + 2, i_wind * 4 + 1, i_melt * 4 + 0], 1)
    E = np.where(np.stack([i_rain, i_snow, i_wind, i_melt], 1) >= 0, E, -1)
    kind = np.argmax(E, 1)                       # 0 Regen, 1 Schnee, 2 Wind, 3 Schmelzen
    none_ev = E.max(1) < 0
    leaf = np.full(n, LEAVES.index("HG"))
    age_h = (S - 1 - i_snow) * SLOT_H
    loose_now = D["powder_now"] >= p["loose_cm"]
    old_loose = (D["powder_now"] >= 2.0) & (D["facet_now"] >= 0.5)
    # 3) letztes Ereignis
    is_snow = ~none_ev & (kind == 1)
    leaf[is_snow & (age_h <= p["fresh_h"])] = LEAVES.index("PF")
    leaf[is_snow & (age_h > p["fresh_h"]) & loose_now] = LEAVES.index("PA")
    leaf[is_snow & (age_h > p["fresh_h"]) & ~loose_now] = LEAVES.index("HG")
    leaf[~none_ev & (kind == 3)] = LEAVES.index("KS")
    leaf[~none_ev & (kind == 2)] = LEAVES.index("KW")
    leaf[~none_ev & (kind == 0)] = LEAVES.index("KR")
    # 4) kein Ereignis
    leaf[none_ev & old_loose] = LEAVES.index("PA")
    # 2) jetzt nass (geht vor dem letzten Ereignis)
    wet = tl >= p["wet_lw"]
    night_dry = (np.nanmin(D["top_lw"][:, S - 4:S - 1], 1) < 0.1) | (D["refrozen_now"] >= 0.5)
    leaf[wet & night_dry] = LEAVES.index("NS")
    leaf[wet & ~night_dry] = LEAVES.index("NF")
    # 1) genug Schnee?
    thin = hs < 20.0
    frozen = (np.maximum(i_melt, i_rain) > i_snow) | (i_wind > i_snow)
    leaf[thin] = LEAVES.index("WG")
    leaf[thin & ~frozen & (D["powder_now"] >= 2.0)] = LEAVES.index("WL")
    leaf[thin & wet] = LEAVES.index("WN")
    leaf[hs < 3.0] = LEAVES.index("--")
    # Zusätze
    cm = np.cumsum(D["top_lw"] >= p["melt_lw"], 1)
    before = np.where(i_snow > 0, cm[np.arange(n), np.maximum(i_snow - 1, 0)], 0)
    melt_since_snow = np.where(i_snow >= 0, cm[:, -1] - before, 99)
    info = {"i_snow": i_snow, "i_melt": i_melt, "i_wind": i_wind, "i_rain": i_rain,
            "wind_since_snow": (i_wind > i_snow) & (i_wind >= 0),
            "reif": (D["sh_now"] >= 0.5) | D["sh_mark"],
            "brechend": np.isin(leaf, [LEAVES.index(x) for x in ("KS", "KR", "KW")]) & (i_snow >= 0) & (melt_since_snow <= 2)}
    return leaf, info


# ── Masse ──────────────────────────────────────────────────────────────────

def g1_bin(g):
    return {c: g == c for c in range(3)}


def _pc(y, bins, classes):
    out = {}
    for c in classes:
        yes, no = y == c, y != c
        if yes.sum() < 20:
            continue
        out[c] = (bins[c][yes].mean(), bins[c][no].mean(), bins[c][yes].mean() - bins[c][no].mean())
    return out


def mean_j3(y, bins):
    pc = _pc(y, bins, range(3))
    return pc, SM.mean_j(pc, range(3))


def calibrate(D, yg, sel):
    """Koordinatensuche (3 Durchgänge) im Trainingswinter: Mittel Treffer − Fehlalarm der Engine-Klasse (G1)."""
    p = dict(P0)
    score = lambda q: mean_j3(yg[sel], g1_bin(LEAF_G1[engine(_sub(D, sel), q)[0]]))[1]
    best = score(p)
    for _ in range(3):
        moved = False
        for k, grid in GRID.items():
            for v in grid:
                q = {**p, k: v}
                sc = score(q)
                if sc > best + 1e-4:
                    best, p, moved = sc, q, True
        if not moved:
            break
    return p, best


def _sub(D, sel):
    return {k: v[sel] for k, v in D.items()}


def tod_of(t):
    h = int(t[11:13])
    return 0 if h < 9 else 1 if h < 12 else 2        # UTC: morgens / Mittag / Nachmittag (Ortszeit 10 / 13 Uhr)


def side_of(aspect, slope):
    if aspect is None or not slope or slope < 10:
        return 2
    a = float(aspect) % 360
    return 0 if min(a, 360 - a) <= 67.5 else 1 if abs(a - 180) <= 67.5 else 3


def leaf_table(leaf, side, tod, y, K, a_leaf=5.0, a_key=20.0, nleaf=None):
    """Trefferquote je Ausgang × Exposition × Tageszeit (geglättet zum Ausgang, dieser zur Häufigkeit)."""
    nleaf = nleaf or (int(leaf.max()) + 1)
    p0 = (np.bincount(y, minlength=K) + 1.0) / (len(y) + K)
    PL = np.zeros((nleaf, K))
    for l in range(nleaf):
        c = np.bincount(y[leaf == l], minlength=K)
        PL[l] = (c + a_leaf * p0) / (c.sum() + a_leaf)
    PK = {}
    for l in range(nleaf):
        for s in range(4):
            for t in range(3):
                m = (leaf == l) & (side == s) & (tod == t)
                c = np.bincount(y[m], minlength=K)
                PK[(l, s, t)] = (c + a_key * PL[l]) / (c.sum() + a_key)
    return PL, PK, Counter(leaf.tolist())


def apply_table(tab, leaf, side, tod):
    PL, PK, _ = tab
    return np.array([PK.get((l, s, t), PL[l]) for l, s, t in zip(leaf, side, tod)])


def p8_to_g1(P8):
    G = np.zeros((len(P8), 3))
    for c, g in SF_G1.items():
        G[:, g] += P8[:, CATS.index(c)]
    s = G.sum(1, keepdims=True)
    return G / np.where(s > 0, s, 1)


def nudge_fit(P, y, inn, tr, classes):
    F, Ws = inn.compute(P, y, P.shape[1])
    best, bw = -9, (1.0, 1.0)
    for w0 in (0.05, 0.1, 0.2, 0.5, 1.0, 2.0):
        for st in (0.5, 1.0, 1.5):
            sc = SM.mean_j(SM.per_class(y[tr], SM.ml_bin(SM.nudge(P[tr], F[tr], Ws[tr], w0, st))), classes)
            if sc > best:
                best, bw = sc, (w0, st)
    return np.clip(SM.nudge(P, F, Ws, *bw), 0, None), bw


def levels(G, yg, thr):
    """Anzeige je Ziel aus G1-Wahrscheinlichkeiten: höchste Klasse mit Stufe sicher / wahrscheinlich /
    möglich. -> Anteil Ziele je Stufe und dort Anteil richtig; dazu «möglich» je Klasse (Schwelle thr)."""
    k = G.argmax(1)
    pk = G.max(1)
    out = []
    for nm, lo, hi in (("sicher", LEVELS[0], 9), ("wahrscheinlich", LEVELS[1], LEVELS[0]), ("unter 0.5", -1, LEVELS[1])):
        m = (pk >= lo) & (pk < hi)
        out.append((nm, float(m.mean()), float((k[m] == yg[m]).mean()) if m.any() else float("nan")))
    return out


# ── Hauptprogramm ──────────────────────────────────────────────────────────

def fmt_hf(pc, c):
    return f"{100 * pc[c][0]:.0f} / {100 * pc[c][1]:.0f} %" if c in pc else "–"


def main(a):
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from variant_a import classify as cl
    import run_model as RM
    C, SP, _W = RM._load_app(a.app_dir)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    L = ["# Skiklassen-Engine: Ereignis-Logik je Hang und Tageszeit (intern)", ""]
    RF = APP.load(a.rf) if a.rf else None
    L += [f"App-Stand: RF_MAP {C.RF_MAP:g}, Gewichte " + ", ".join(f"{c} {w:.2f}" for c, w in zip(C.RF_CLASSES, C.rf_weights())) +
          f"; Regeln wie classify_ski6 (App main). Engine-Startwerte: {P0}.", ""]
    # Ziele: SF, SLF-Profile, Fälle
    try:
        import surf_obs as SO
        raw = SO.load()
        lab = SM.labels(raw)
    except SystemExit as ex:
        lab, raw = {}, []
        L.append(f"_SF übersprungen: {ex}_")
    prof = {}
    for f in sorted({x for p in a.profiles for x in glob.glob(p)}):
        for line in open(f, encoding="utf-8"):
            p = json.loads(line)
            if p.get("kind") == "case" or str(p["id"]).startswith("case_"):
                prof[p["id"]] = p
            elif p.get("surface") in CL_G1 and not str(p["id"]).startswith(("sf_", "fp_")):
                prof[p["id"]] = p
    if a.cases:
        import case_points as CP
        for case in json.load(open(a.cases, encoding="utf-8")).get("case_points") or []:
            for p in CP.targets(case):
                prof[p["id"]] = p
    want = {pid: v["t"] for pid, v in lab.items()}
    want.update({pid: p["t"] for pid, p in prof.items()})
    rows = load_rows(a.exp, want, cl, RF)
    print(f"Zeilen mit App-Reihen: {len(rows)}", flush=True)

    # ski6 mit RF wie live (classify.ski6_rf auf der Regel-Klasse)
    def ski6_cats(ids):
        k6 = np.array([rows[i]["k6"] for i in ids], np.uint8)
        rules = [SP.SKI6_CAT.get(int(k), "hard") for k in k6]
        if RF is None:
            return rules, rules
        P = np.array([rows[i]["rf"] for i in ids], float)
        rf = {f"rf_{c}": P[:, j] for j, c in enumerate(RF["classes"])}
        kr = C.ski6_rf(k6, rf, np.array([rows[i]["powder_now"] for i in ids]), np.array([rows[i]["hs_now"] for i in ids]))
        return rules, [SP.SKI6_CAT.get(int(k), "hard") for k in kr]

    # ── SF ──
    params_of = {}
    if lab:
        sfr, wx_keys, tr_keys = SM.load(cl, a.exp, lab)
        ids = sorted(set(sfr) & set(rows))
        y8 = np.array([lab[i]["y"] for i in ids])
        seas = np.array([SM.season_of(lab[i]["t"]) for i in ids])
        days = np.array([lab[i]["t"][:10] for i in ids])
        side = np.array([SIDES.index(lab[i]["side"]) for i in ids])
        tod = np.array([tod_of(lab[i]["t"]) for i in ids])
        g1 = np.array([SF_G1.get(CATS[c], -1) for c in y8])
        D = stack(rows, ids)
        rules, rfcat = ski6_cats(ids)
        rules_g = np.array([CL_G1.get(c, -1) for c in rules])
        rf_g = np.array([CL_G1.get(c, -1) for c in rfcat])
        CLS_ALL = ["powder", "crust", "wet", "hard", "faceted", "thin", "none"]
        rules_i = np.array([CLS_ALL.index(c) if c in CLS_ALL else 3 for c in rules])
        rfc_i = np.array([CLS_ALL.index(c) if c in CLS_ALL else 3 for c in rfcat])
        Prf = SM.rf_g1(np.array([rows[i]["rf"] for i in ids], float), RF["classes"]) if RF is not None else None
        S, W, T = SM.matrix(sfr, ids, wx_keys, tr_keys)
        X = np.hstack([S, W, T])
        phys = SM.phys_bin(sfr, ids)
        phys_g = {0: phys[0] | phys[1] | phys[2] | phys[3], 1: phys[4], 2: phys[5] | phys[6]}
        elev = {p: float(rows[p]["elev"]) for p in ids if rows[p]["elev"] is not None}
        inn = SM.Innov(ids, lab, elev)
        gsel = g1 >= 0
        inn_g = SM.Innov([i for i, k in zip(ids, gsel) if k], lab, elev)
        winters = sorted(set(seas))
        L += [f"## Beobachtete Oberflächen (SF): {len(ids)} Ziele mit App-Reihen", "",
              "Winter: " + ", ".join(f"{w} {int((seas == w).sum())}" for w in winters) +
              f". G1-Klassen (ohne uneben): " + ", ".join(f"{G1[c]} {int((g1 == c).sum())}" for c in range(3)) + ".", ""]
        folds = [f for f in (("A", "2024/25", "2025/26"), ("B", "2025/26", "2024/25")) if f[1] in winters and f[2] in winters]
        for fname, wtr, wte in folds:
            tr, te = seas == wtr, seas == wte
            trg, teg = tr & (g1 >= 0), te & (g1 >= 0)
            p, sc_tr = calibrate(D, g1, trg)
            params_of[fname] = p
            leaf, info = engine(D, p)
            leaf0, _ = engine(D, P0)
            classes8 = [c for c in range(K8) if (y8[tr] == c).sum() >= 50 and (y8[te] == c).sum() >= 20]
            L += [f"## Aufteilung {fname}: Schwellen und Tabellen aus {wtr}, Test {wte}", "",
                  "Geeichte Schwellen: " + ", ".join(f"{k} {v:g}" + ("" if v == P0[k] else f" (Start {P0[k]:g})") for k, v in p.items()) +
                  f". Mittel Treffer − Fehlalarm (G1) im Trainingswinter {sc_tr:+.2f}.", ""]
            # Trefferquote-Tabellen (8 Kategorien) aus dem Trainingswinter
            tab_e = leaf_table(leaf[tr], side[tr], tod[tr], y8[tr], K8, nleaf=len(LEAVES))
            tab_r = leaf_table(rules_i[tr], side[tr], tod[tr], y8[tr], K8, nleaf=7)
            tab_f = leaf_table(rfc_i[tr], side[tr], tod[tr], y8[tr], K8, nleaf=7)
            P8 = {"ski6 Regeln (Tabelle)": apply_table(tab_r, rules_i, side, tod),
                  "ski6 RF live (Tabelle)": apply_table(tab_f, rfc_i, side, tod),
                  "Engine (Tabelle)": apply_table(tab_e, leaf, side, tod)}
            P8["intern LightGBM"] = SM.oof_probs(X, y8, tr, te, days, K8)
            info_n = []
            for nm in list(P8):
                Pn, bw = nudge_fit(P8[nm], y8, inn, tr, classes8)
                P8[nm + " + Nachführung"] = Pn
                info_n.append(f"{nm}: w0 {bw[0]}, Stärke {bw[1]}")
            # Ausgänge: Anteile und Trefferquote im Trainingswinter
            L += ["**Ausgänge der Entscheidungsfolge** (Trainingswinter): Anteil der Ziele und beobachtete Kategorie "
                  "(Anteile der SF-Meldungen; Pulver = Neuschnee + kantig + Reif, Kruste = hart + brüchig).", "",
                  "| Ausgang | Anteil | Pulver | davon Neuschnee | Nass | Kruste | davon brüchig | uneben |", "|---|---|---|---|---|---|---|---|"]
            ytr = y8[tr]
            for l, nm in enumerate(LEAVES):
                m = leaf[tr] == l
                if m.sum() < 30:
                    continue
                cc = np.bincount(ytr[m], minlength=K8) / m.sum()
                pul = cc[[0, 1, 2, 3]].sum()
                kru = cc[[5, 6]].sum()
                L.append(f"| {LEAF_NAME[nm]} | {100 * m.mean():.1f} % | {100 * pul:.0f} % | {100 * cc[0]:.0f} % | {100 * cc[4]:.0f} % | "
                         f"{100 * kru:.0f} % | {100 * cc[6]:.0f} % | {100 * cc[7]:.0f} % |")
            L.append("")
            # 1) Klasse, wie die Regel sie nennt (G1)
            yte = g1[teg]
            nom = {"ski6 Regeln": rules_g, "ski6 RF live (RF_MAP=1)": rf_g, "Engine Startwerte": LEAF_G1[leaf0],
                   "Engine geeicht": LEAF_G1[leaf]}
            L += ["**Genannte Klasse** (eine je Ort; dünne Schneedecke / kein Schnee der App zählt als keine Klasse; "
                  "Wenig Schnee der Engine mit Zusatz nass → Nass, gefroren → Kruste, locker → Pulver). Testwinter, Treffer / Fehlalarm:", "",
                  "| Klasse | " + " | ".join(nom) + " | Physik-Übersetzung |", "|---|" + "---|" * (len(nom) + 1)]
            pcs = {k: mean_j3(yte, g1_bin(v[teg])) for k, v in nom.items()}
            pph = mean_j3(yte, {c: phys_g[c][teg] for c in range(3)})
            for c in range(3):
                L.append(f"| {G1[c]} | " + " | ".join(fmt_hf(pcs[k][0], c) for k in nom) + f" | {fmt_hf(pph[0], c)} |")
            L.append("| **Mittel Treffer − Fehlalarm** | " + " | ".join(f"**{pcs[k][1]:+.2f}**" for k in nom) + f" | **{pph[1]:+.2f}** |")
            L.append("| Anteil richtig | " + " | ".join(f"{100 * (v[teg] == yte).mean():.0f} %" for v in nom.values()) + " | – |")
            thick = teg & (D["hs_now"] >= 20)
            L.append(f"| Mittel T − F, nur Modell-HS ≥ 20 cm (n {int(thick.sum())}) | " + " | ".join(
                f"{mean_j3(g1[thick], g1_bin(v[thick]))[1]:+.2f}" for v in nom.values()) +
                f" | {mean_j3(g1[thick], {c: phys_g[c][thick] for c in range(3)})[1]:+.2f} |")
            for k1, k2 in (("Engine geeicht", "ski6 RF live (RF_MAP=1)"), ("Engine geeicht", "ski6 Regeln")):
                lo, hi = SM.boot_diff(yte, days[teg], g1_bin(nom[k1][teg]), g1_bin(nom[k2][teg]), range(3))
                L.append(("\n" if k2 == "ski6 RF live (RF_MAP=1)" else "") + f"- {k1} gegen {k2}: {pcs[k1][1] - pcs[k2][1]:+.2f} (95 %-Intervall {lo:+.2f} bis {hi:+.2f})")
            lo, hi = SM.boot_diff(yte, days[teg], g1_bin(nom["Engine geeicht"][teg]), {c: phys_g[c][teg] for c in range(3)}, range(3))
            L.append(f"- Engine geeicht gegen Physik-Übersetzung: {pcs['Engine geeicht'][1] - pph[1]:+.2f} (95 %-Intervall {lo:+.2f} bis {hi:+.2f})")
            L.append("")
            # 2) Wahrscheinlichkeiten aus den Tabellen (8 Kategorien wie Phase 2, und G1)
            cols = list(P8)
            yte8 = y8[te]
            pc8 = {k: SM.per_class(yte8, SM.ml_bin(P8[k][te])) for k in cols}
            L += ["**Mit Trefferquote-Tabellen** (Ausgang × Exposition × Tageszeit, Trainingswinter) und Nachführung. "
                  "8 Kategorien wie Phase 2 (vergleichbar mit Physik-Übersetzung +0.18 bis +0.22 und LightGBM +0.27):", "",
                  "| Kategorie | n | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
            for c in classes8:
                L.append(f"| {CATS[c]} | {int((yte8 == c).sum())} | " + " | ".join(fmt_hf(pc8[k], c) for k in cols) + " |")
            L.append("| **Mittel Treffer − Fehlalarm (8)** | | " + " | ".join(f"**{SM.mean_j(pc8[k], classes8):+.2f}**" for k in cols) + " |")
            phys8 = SM.mean_j(SM.per_class(yte8, {c: phys[c][te] for c in range(K8)}), classes8)
            L.append(f"\nPhysik-Übersetzung (8 Kategorien, gleiche Ziele): {phys8:+.2f}.")
            G = {k: p8_to_g1(P8[k]) for k in cols}
            pcg = {k: mean_j3(yte, g1_bin(G[k][teg].argmax(1))) for k in cols}
            if Prf is not None:
                Prf_n = Prf.copy()
                Pg, _ = nudge_fit(Prf[gsel], g1[gsel], inn_g, trg[gsel], range(3))
                Prf_n[gsel] = Pg
                G["App-RF (zusammengelegt)"] = Prf
                G["App-RF + Nachführung"] = Prf_n
                pcg["App-RF (zusammengelegt)"] = mean_j3(yte, g1_bin(Prf[teg].argmax(1)))
                pcg["App-RF + Nachführung"] = mean_j3(yte, g1_bin(Prf_n[teg].argmax(1)))
            colg = list(G)
            L += ["", "Dieselben Wahrscheinlichkeiten auf Pulver / Nass / Kruste (höchste Klasse; Testwinter):", "",
                  "| Klasse | " + " | ".join(colg) + " |", "|---|" + "---|" * len(colg)]
            for c in range(3):
                L.append(f"| {G1[c]} | " + " | ".join(fmt_hf(pcg[k][0], c) for k in colg) + " |")
            L.append("| **Mittel T − F (G1)** | " + " | ".join(f"**{pcg[k][1]:+.2f}**" for k in colg) + " |")
            L.append("| **Anteil richtig** | " + " | ".join(f"**{100 * (G[k][teg].argmax(1) == yte).mean():.0f} %**" for k in colg) + " |")
            ke, kr = "Engine (Tabelle) + Nachführung", "ski6 RF live (Tabelle) + Nachführung"
            lo, hi = SM.boot_diff(yte, days[teg], g1_bin(G[ke][teg].argmax(1)), g1_bin(G[kr][teg].argmax(1)), range(3))
            L += ["", f"- {ke} gegen {kr}: {pcg[ke][1] - pcg[kr][1]:+.2f} (95 %-Intervall {lo:+.2f} bis {hi:+.2f})"]
            kl = "intern LightGBM + Nachführung"
            lo, hi = SM.boot_diff(yte, days[teg], g1_bin(G[ke][teg].argmax(1)), g1_bin(G[kl][teg].argmax(1)), range(3))
            L += [f"- {ke} gegen {kl}: {pcg[ke][1] - pcg[kl][1]:+.2f} (95 %-Intervall {lo:+.2f} bis {hi:+.2f})"]
            L += [f"- Nachführung (w0, Stärke aus dem Trainingswinter): " + "; ".join(info_n), ""]
            # 3) Anzeige sicher / wahrscheinlich / möglich
            L += ["**Anzeige** (Engine, G1-Wahrscheinlichkeit der höchsten Klasse; Testwinter): Anteil der Orte / dort richtig", "",
                  "| Stufe | Engine (Tabelle) | Engine + Nachführung | ski6 RF live (Tabelle) + Nachführung |", "|---|---|---|---|"]
            lv = {k: levels(G[k][teg], yte, None) for k in ("Engine (Tabelle)", ke, kr)}
            for j in range(3):
                L.append(f"| {lv['Engine (Tabelle)'][j][0]} | " + " | ".join(
                    f"{100 * lv[k][j][1]:.0f} % / {100 * lv[k][j][2]:.0f} %" for k in ("Engine (Tabelle)", ke, kr)) + " |")
            L += ["", "«möglich» je Klasse (Schwelle für 85 % Treffer im Trainingswinter, mehrere Klassen je Ort): Treffer / Fehlalarm im Testwinter", "",
                  "| Klasse | " + " | ".join(colg) + " |", "|---|" + "---|" * len(colg)]
            res, flags, thr_t = {}, {}, {}
            for k in colg:
                thr, r, fl = SM.thr_eval(G[k][trg], g1[trg], G[k][teg], yte)
                res[k], flags[k], thr_t[k] = r, fl, thr
            for c in range(3):
                L.append(f"| {G1[c]} | " + " | ".join(f"{100 * res[k][c][0]:.0f} / {100 * res[k][c][1]:.0f} %" for k in colg) + " |")
            L.append("| Orte mit 0 / 1 / 2 / 3 Klassen | " + " | ".join(" / ".join(f"{100 * v:.0f}" for v in flags[k]) + " %" for k in colg) + " |")
            L += ["", "Schwellen «möglich» Engine + Nachführung: " + ", ".join(f"{G1[c]} {thr_t[ke][c]:.2f}" for c in range(3)), ""]
            # 4) Kruste fein, Zusätze
            hard, brk = CATS.index("HARD"), CATS.index("BREAKABLE")
            kr_m = te & np.isin(y8, [hard, brk])
            br = info["brechend"][kr_m]
            yb = y8[kr_m] == brk
            jb = br[yb].mean() - br[~yb].mean() if yb.any() and (~yb).any() else float("nan")
            un = te & (g1 >= -1)
            yu = y8[un] == CATS.index("UNEVEN")
            wu = info["wind_since_snow"][un]
            hoar = np.isin(y8[un], [2, 3])
            rf_ = info["reif"][un]
            L += ["**Zusätze** (Testwinter, Treffer / Fehlalarm, Treffer − Fehlalarm):", "",
                  f"- brechend (Engine: Kruste mit Schneefall darunter, höchstens 2 Schmelzfenster) gegen tragend, unter beobachteter Kruste "
                  f"(n {int(kr_m.sum())}): {100 * br[yb].mean():.0f} / {100 * br[~yb].mean():.0f} %, {jb:+.2f}"
                  + (" → **trägt nicht**, nicht anzeigen" if not (jb >= 0.2) else " → trägt"),
                  f"- uneben (Wind seit dem letzten Schneefall) gegen SF uneben: {100 * wu[yu].mean():.0f} / {100 * wu[~yu].mean():.0f} %, "
                  f"{wu[yu].mean() - wu[~yu].mean():+.2f}",
                  f"- Reif (Reif an der Oberfläche im Modell) gegen SF Reif klein/gross: {100 * rf_[hoar].mean():.0f} / {100 * rf_[~hoar].mean():.0f} %, "
                  f"{rf_[hoar].mean() - rf_[~hoar].mean():+.2f}", ""]
            # Unterklassen Anteile
            cnt = Counter(leaf[te].tolist())
            L += ["Engine-Ausgänge im Testwinter: " + ", ".join(f"{LEAF_NAME[LEAVES[l]]} {100 * v / te.sum():.0f} %"
                                                            for l, v in sorted(cnt.items(), key=lambda x: -x[1])), ""]
        # Fold-unabhängige Auswertung der 3. SF-Winter (falls vorhanden): nicht nötig
    # ── SLF-Profile (zweite Wahrheit) ──
    pids = sorted(i for i in prof if i in rows and not i.startswith("case_"))
    if pids and params_of:
        Dp = stack(rows, pids)
        yp_cls = [prof[i]["surface"] for i in pids]
        yp = np.array([CL_G1[c] for c in yp_cls])
        rules, rfcat = ski6_cats(pids)
        seasp = np.array([SM.season_of(prof[i]["t"]) for i in pids])
        L += ["## Zweite Wahrheit: SLF-Profile", "",
              f"{len(pids)} Profile mit beobachteter Oberfläche (Pulver, kantig, nass, Kruste, hart). Winter: " +
              ", ".join(f"{w} {int((seasp == w).sum())}" for w in sorted(set(seasp))) +
              ". Engine-Schwellen aus SF (je Aufteilung); die Profile sind für die Engine nie Training. "
              "Achtung: der App-RF wurde an diesen Profilen gelernt (Vorteil für ski6 RF).", ""]
        nom = {"ski6 Regeln": np.array([CL_G1.get(c, -1) for c in rules]),
               "ski6 RF live": np.array([CL_G1.get(c, -1) for c in rfcat])}
        leafs = {}
        for fname, p in params_of.items():
            lf, _ = engine(Dp, p)
            leafs[fname] = lf
            nom[f"Engine ({fname})"] = LEAF_G1[lf]
        L += ["| Klasse (n) | " + " | ".join(nom) + " |", "|---|" + "---|" * len(nom)]
        for c in range(3):
            L.append(f"| {G1[c]} ({int((yp == c).sum())}) | " + " | ".join(fmt_hf(_pc(yp, g1_bin(v), range(3)), c) for v in nom.values()) + " |")
        L.append("| **Mittel T − F** | " + " | ".join(f"**{mean_j3(yp, g1_bin(v))[1]:+.2f}**" for v in nom.values()) + " |")
        L.append("| Anteil richtig | " + " | ".join(f"{100 * (v == yp).mean():.0f} %" for v in nom.values()) + " |")
        ycr = np.array([c == "crust" for c in yp_cls])
        L.append(f"| Treffer «Kruste» im Profil (n {int(ycr.sum())}) | " + " | ".join(f"{100 * (v[ycr] == 2).mean():.0f} %" for v in nom.values()) + " |")
        for w in sorted(set(seasp)):
            m = seasp == w
            if m.sum() >= 100:
                L.append(f"| Mittel T − F {w} | " + " | ".join(f"{mean_j3(yp[m], g1_bin(v[m]))[1]:+.2f}" for v in nom.values()) + " |")
        L.append("")
    # ── Fallbeispiele (nur Modellwerte) ──
    cids = sorted(i for i in prof if i.startswith("case_") and i in rows)
    if cids and params_of:
        Dc = stack(rows, cids)
        rules, rfcat = ski6_cats(cids)
        p = params_of.get("A") or next(iter(params_of.values()))
        lf, inf = engine(Dc, p)
        L += ["## Fallbeispiele (Modellwerte, keine Beobachtung)", "",
              "Engine mit Schwellen aus Aufteilung A. HS / Wasser oben (top_lw %) / lockere Auflage (cm) am letzten Bild; "
              "letztes Ereignis in Stunden vor dem Ziel (S Schnee, M Schmelzen, W Wind, R Regen).", "",
              "| Ziel | Höhe Hang | HS | top_lw | Pulver | Ereignisse (h) | Engine | ski6 Regeln | ski6 RF live |", "|---|---|---|---|---|---|---|---|---|"]
        for j, i in enumerate(cids):
            S_ = Dc["snow"].shape[1]
            evs = " ".join(f"{t}{(S_ - 1 - inf[k][j]) * SLOT_H}" for t, k in (("S", "i_snow"), ("M", "i_melt"), ("W", "i_wind"), ("R", "i_rain")) if inf[k][j] >= 0)
            L.append(f"| {i[5:]} | {rows[i]['elev']} | {Dc['hs_now'][j]:.0f} | {Dc['toplw_now'][j]:.1f} | {Dc['powder_now'][j]:.0f} | {evs or '–'} | "
                     f"{LEAF_NAME[LEAVES[lf[j]]]} | {rules[j]} | {rfcat[j]} |")
        L.append("")
    L += ["_Kein Modell gespeichert. Nur Kennzahlen je Gruppe; keine einzelne Meldung, kein einzelnes Profil._", ""]
    (out / "ski_engine.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--app-dir", required=True)
    ap.add_argument("--exp", required=True, help="Muster der Modellzeilen (ein Experiment)")
    ap.add_argument("--profiles", action="append", default=[])
    ap.add_argument("--rf", default=None)
    ap.add_argument("--cases", default=None, help="control.json mit case_points (Fallbeispiele)")
    ap.add_argument("--out", default="ml")
    main(ap.parse_args())
