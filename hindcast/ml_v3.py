#!/usr/bin/env python3
"""ML v3: Was lernt das Modell eigentlich, und was bringt mehr?

A  Schwellen oder Muster?  Flacher Entscheidungsbaum (2-6 Ebenen = "gelernte Schwellen") gegen
   Random Forest, gleiche Merkmale, jeder Winter einmal Test. Die Regeln des 3-Ebenen-Baums
   werden ausgegeben (lesbar, direkt in die App übertragbar).
B  Beobachtungen in der Nähe als Eingang. Für jedes Profil: was haben andere SLF-Profile in der
   Nähe (<= 40 km, <= 500 m Höhenunterschied) an den 1-4 Tagen davor gemeldet? Nur frühere Tage,
   wie es die App am Morgen wüsste. Vergleich: Modell allein / Modell + Nachbarn / nur Nachbarn.
C  Andere Zielgrössen statt 7 Klassen: Härte der obersten Schicht (Handhärte 1-6), nass ja/nein,
   Kornform-Gruppe (Neuschnee / rund / kantig / Schmelzform). Je mit SNOWPACK direkt als Vergleich.
D  Physik-Experimente (Winderosion, Neuschnee-Dichte, Höhenwind): wie gut ist App-Label und
   Random Forest je Experiment, auf denselben Profilen.
E  Ältere Winter mit ERA5-Antrieb dazu: hilft es, wenn getestet wird auf den ICON-Wintern?

  python hindcast/ml_v3.py --model-dir model --profiles "data/profiles_*.jsonl" \
      --exp ilwr_damped="dl/out/model_ilwr_damped_*.jsonl" --exp dmp_erosion="dl/out/model_dmp_erosion_*.jsonl" \
      --extra "dl/out/model_era5_damped_*.jsonl" --out ml
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import traceback
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import surface_rf_app as APP  # noqa: E402
from surface_rf_train import make_ts, season_of  # noqa: E402

C = APP.CLASSES
MISSING = APP.MISSING
NB_DAYS, NB_KM, NB_DZ = 4, 40.0, 500.0
WET_INDEX = 3
GRAIN_GROUP = {"PP": "neu", "PPgp": "neu", "DF": "neu", "RG": "rund", "FC": "kantig", "FCxr": "kantig",
               "DH": "kantig", "SH": "kantig", "MF": "schmelz", "MFcr": "schmelz", "IF": "schmelz"}
SNP_GROUP = {0: "neu", 1: "neu", 2: "neu", 3: "rund", 4: "kantig", 5: "kantig", 6: "kantig", 9: "kantig",
             7: "schmelz", 8: "schmelz"}
GROUPS = ["neu", "rund", "kantig", "schmelz"]


# ---------------------------------------------------------------- Daten
def load_profiles(pats):
    P = {}
    for f in sorted({x for pat in pats for x in glob.glob(pat)}):
        for line in open(f, encoding="utf-8"):
            p = json.loads(line)
            P[p["id"]] = p
    return P


def load_rows(pat):
    rows, seen = [], set()
    for f in sorted(glob.glob(pat)):
        for line in open(f, encoding="utf-8"):
            m = json.loads(line)
            if m["profile_id"] not in seen:
                seen.add(m["profile_id"])
                rows.append(m)
    return rows


def _f(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- B: Nachbarn
NB_FEATURES = (["nb_n"] + [f"nb_share_{c}" for c in C] + [f"nb_w_{c}" for c in C] + [f"nb_best_{c}" for c in C]
               + ["nb_best_days", "nb_best_km", "nb_best_dz", "nb_powder_cm", "nb_wet_share", "nb_hard_mean"])


def neighbour_index(profiles):
    by = defaultdict(list)
    for p in profiles.values():
        if p.get("t") and p.get("surface") in C and _f(p.get("lat")) is not None and _f(p.get("lon")) is not None:
            by[p["t"][:10]].append(p)
    return by


def _top(p):
    L = p.get("layers") or []
    return L[-1] if L else None


def nb_features(p, by):
    lat, lon, z = _f(p.get("lat")), _f(p.get("lon")), _f(p.get("elev"))
    f = {k: None for k in NB_FEATURES}
    f["nb_n"] = 0.0
    if lat is None or lon is None or not p.get("t"):
        return [MISSING if f[k] is None else f[k] for k in NB_FEATURES], None
    d0 = date.fromisoformat(p["t"][:10])
    nbs = []
    for dd in range(1, NB_DAYS + 1):
        day = date.fromordinal(d0.toordinal() - dd).isoformat()
        for q in by.get(day, []):
            if q["id"] == p["id"]:
                continue
            km = 111.2 * math.hypot(q["lat"] - lat, (q["lon"] - lon) * math.cos(math.radians(lat)))
            qz = _f(q.get("elev"))
            dz = abs(qz - z) if (qz is not None and z is not None) else 250.0
            if km <= NB_KM and dz <= NB_DZ:
                w = 1.0 / ((1 + km / 10) * dd * (1 + dz / 300))
                nbs.append((w, dd, km, dz, q))
    if not nbs:
        return [MISSING if f[k] is None else f[k] for k in NB_FEATURES], None
    n = len(nbs)
    W = sum(x[0] for x in nbs)
    f["nb_n"] = float(n)
    for c in C:
        f[f"nb_share_{c}"] = sum(1 for x in nbs if x[4]["surface"] == c) / n
        f[f"nb_w_{c}"] = sum(x[0] for x in nbs if x[4]["surface"] == c) / W
    best = max(nbs, key=lambda x: x[0])
    for c in C:
        f[f"nb_best_{c}"] = 1.0 if best[4]["surface"] == c else 0.0
    f["nb_best_days"], f["nb_best_km"], f["nb_best_dz"] = float(best[1]), best[2], best[3]
    pw = [_f(x[4].get("powder_cm")) for x in nbs]
    pw = [v for v in pw if v is not None]
    f["nb_powder_cm"] = sum(pw) / len(pw) if pw else None
    tops = [_top(x[4]) for x in nbs]
    wet = [t.get("wet") for t in tops if t and t.get("wet") is not None]
    f["nb_wet_share"] = sum(1 for v in wet if v >= WET_INDEX) / len(wet) if wet else None
    hd = [t.get("hardness") for t in tops if t and t.get("hardness") is not None]
    f["nb_hard_mean"] = sum(hd) / len(hd) if hd else None
    return [MISSING if f[k] is None else float(f[k]) for k in NB_FEATURES], best[4]["surface"]


# ---------------------------------------------------------------- Datensatz
def dataset(cl, profiles, rows, by):
    D = defaultdict(list)
    for m in rows:
        p = profiles.get(m["profile_id"])
        if not p or not p.get("t"):
            continue
        ts = make_ts(m["model"], False)
        q = cl.assess_ski_quality(ts) if ts["n"] else {"label": "no_snow", "total_hs_cm": 0.0}
        x = APP.features(ts, q, m.get("run_elev"), m.get("run_slope"), m.get("run_aspect"), int(p["t"][5:7]))
        nb, nb_best = nb_features(p, by)
        top = _top(p)
        Ls = m["model"].get("layers") or []
        mt = Ls[-1] if Ls else {}
        g = mt.get("grain")
        D["id"].append(p["id"])
        D["season"].append(season_of(p["t"]))
        D["X"].append(x)
        D["NB"].append(nb)
        D["has_nb"].append(nb_best is not None)
        D["nb_best"].append(nb_best)
        D["surface"].append(p.get("surface") if p.get("surface") in C else None)
        D["app"].append(APP.APP_TO_CLASS.get(q.get("label"), "?"))
        # C: Zielgrössen aus der obersten beobachteten Schicht, Vergleich SNOWPACK oberste Schicht
        D["obs_hard"].append(_f(top.get("hardness")) if top else None)
        D["obs_wet"].append(None if not top or top.get("wet") is None else int(top["wet"] >= WET_INDEX))
        D["obs_group"].append(GRAIN_GROUP.get((top.get("form") or "").strip()) if top else None)
        h = _f(mt.get("hardness"))
        D["snp_hard"].append(abs(h) if h is not None else None)
        lw = _f(mt.get("lw"))
        D["snp_wet"].append(None if lw is None else int(lw > 1.0))
        D["snp_group"].append(SNP_GROUP.get(int(g) // 100) if g is not None else None)
    return D


# ---------------------------------------------------------------- Werkzeuge
def lowo(make, X, y, seas, idx):
    """Vorhersagen je Testwinter, Modell ohne diesen Winter (idx: verwendete Zeilen)."""
    pred = {}
    for w in sorted({seas[i] for i in idx}):
        tr = [i for i in idx if seas[i] != w]
        te = [i for i in idx if seas[i] == w]
        if len({y[i] for i in tr}) < 2 or not te:
            continue
        mdl = make().fit([X[i] for i in tr], [y[i] for i in tr])
        for i, v in zip(te, mdl.predict([X[i] for i in te])):
            pred[i] = v
    return pred


def acc_bal(yt, yp):
    if not yt:
        return float("nan"), float("nan")
    acc = sum(a == b for a, b in zip(yt, yp)) / len(yt)
    rec = []
    for c in set(yt):
        k = [j for j, t in enumerate(yt) if t == c]
        rec.append(sum(yp[j] == c for j in k) / len(k))
    return acc, sum(rec) / len(rec)


def rf(n=200, leaf=10):
    from sklearn.ensemble import RandomForestClassifier
    return lambda: RandomForestClassifier(n_estimators=n, min_samples_leaf=leaf, class_weight="balanced_subsample",
                                          n_jobs=-1, random_state=0)


def rf_reg():
    from sklearn.ensemble import RandomForestRegressor
    return lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=10, n_jobs=-1, random_state=0)


def tree(depth):
    from sklearn.tree import DecisionTreeClassifier
    return lambda: DecisionTreeClassifier(max_depth=depth, min_samples_leaf=20, class_weight="balanced", random_state=0)


def per_winter(L, title, y, preds, seas, idx):
    """Tabelle Treffer / balanc. je Testwinter für mehrere Vorhersagen {Name: {i: Klasse}}."""
    names = list(preds)
    L += [f"**{title}**", "", "| Testwinter | n | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    ws = sorted({seas[i] for i in idx})
    for w in ws + ["alle"]:
        ii = [i for i in idx if (w == "alle" or seas[i] == w) and all(i in preds[n] for n in names)]
        cells = []
        for n in names:
            a, b = acc_bal([y[i] for i in ii], [preds[n][i] for i in ii])
            cells.append(f"{a:.3f} / {b:.3f}")
        lab = "**alle**" if w == "alle" else w
        L.append(f"| {lab} | {len(ii)} | " + " | ".join(cells) + " |")
    L += ["", "_Zellen: Treffer / balancierte Treffer (alle Klassen gleich gewichtet)._", ""]


# ---------------------------------------------------------------- Abschnitte
def part_a(D, L):
    from sklearn.tree import export_text
    y, seas = D["surface"], D["season"]
    idx = [i for i, v in enumerate(y) if v]
    X = D["X"]
    preds = {"App-Label": {i: D["app"][i] for i in idx}}
    for d in (2, 3, 4, 6):
        preds[f"Baum {d} Ebenen"] = lowo(tree(d), X, y, seas, idx)
    preds["Random Forest"] = lowo(rf(), X, y, seas, idx)
    L += ["## A  Gelernte Schwellen oder Muster?", "",
          "Flacher Baum = wenige Schwellen auf wenigen Grössen, lesbar. Kommt er nahe an den Random Forest, "
          "ist der Gewinn im Wesentlichen eine bessere Grenzziehung.", ""]
    per_winter(L, "Oberflächenklasse (7 Klassen)", y, preds, seas, idx)
    m = tree(3)().fit([X[i] for i in idx], [y[i] for i in idx])
    L += ["Regeln des 3-Ebenen-Baums (alle Winter):", "", "```",
          export_text(m, feature_names=list(APP.FEATURES), decimals=2), "```", ""]


def part_b(D, L):
    y, seas = D["surface"], D["season"]
    idx = [i for i, v in enumerate(y) if v]
    nb_idx = [i for i in idx if D["has_nb"][i]]
    XB = [D["X"][i] + D["NB"][i] for i in range(len(y))]
    loc = [APP.FEATURES.index(k) for k in ("elev", "slope", "asp_sin", "asp_cos", "month_sin", "month_cos")]
    XN = [[D["X"][i][k] for k in loc] + D["NB"][i] for i in range(len(y))]
    L += ["## B  Beobachtungen in der Nähe als Eingang", "",
          f"Nachbarn: andere SLF-Profile <= {NB_KM:.0f} km, <= {NB_DZ:.0f} m Höhenunterschied, 1-{NB_DAYS} Tage davor "
          f"(nie derselbe Tag). {len(nb_idx)} von {len(idx)} Profilen ({len(nb_idx) / max(1, len(idx)):.0%}) haben "
          "mindestens einen Nachbarn.", ""]
    for nm, ii in (("alle Profile", idx), ("nur Profile mit Nachbarn", nb_idx)):
        preds = {"App-Label": {i: D["app"][i] for i in ii},
                 "RF Modell": lowo(rf(), D["X"], y, seas, ii),
                 "RF Modell + Nachbarn": lowo(rf(), XB, y, seas, ii),
                 "RF nur Nachbarn + Lage": lowo(rf(), XN, y, seas, ii)}
        if ii is nb_idx:
            preds["nächster Nachbar übernehmen"] = {i: D["nb_best"][i] for i in ii}
        per_winter(L, f"Oberflächenklasse, {nm}", y, preds, seas, ii)
    return XB


def part_c(D, L, XB):
    import numpy as np
    seas = D["season"]
    L += ["## C  Andere Zielgrössen statt 7 Klassen", "",
          "Aus der obersten beobachteten Schicht. Vergleich: die oberste SNOWPACK-Schicht direkt.", ""]
    # Härte (Regression)
    y = D["obs_hard"]
    idx = [i for i, v in enumerate(y) if v is not None]
    L += ["**Handhärte der obersten Schicht** (1 = Faust ... 6 = Eis)", "",
          "| Testwinter | n | SNOWPACK direkt: MAE / ±1 Stufe | Median: MAE | RF Modell: MAE / ±1 | RF + Nachbarn: MAE / ±1 |",
          "|---|---|---|---|---|---|"]
    preds = {}
    for nm, X in (("rf", D["X"]), ("rfnb", XB)):
        pr = {}
        for w in sorted({seas[i] for i in idx}):
            tr = [i for i in idx if seas[i] != w]
            te = [i for i in idx if seas[i] == w]
            m = rf_reg()().fit([X[i] for i in tr], [y[i] for i in tr])
            pr.update(zip(te, m.predict([X[i] for i in te])))
        preds[nm] = pr
    for w in sorted({seas[i] for i in idx}) + ["alle"]:
        ii = [i for i in idx if w == "alle" or seas[i] == w]
        tr_med = float(np.median([y[i] for i in idx if w == "alle" or seas[i] != w]))
        sn = [i for i in ii if D["snp_hard"][i] is not None]

        def mae(v):
            return f"{np.mean(v):.2f}" if v else "–"
        e_s = [abs(D["snp_hard"][i] - y[i]) for i in sn]
        e_m = [abs(tr_med - y[i]) for i in ii]
        e_r = [abs(preds["rf"][i] - y[i]) for i in ii]
        e_n = [abs(preds["rfnb"][i] - y[i]) for i in ii]
        w1 = lambda e: f"{np.mean([v <= 1 for v in e]):.0%}" if e else "–"
        L.append(f"| {'**alle**' if w == 'alle' else w} | {len(ii)} | {mae(e_s)} / {w1(e_s)} | {mae(e_m)} | "
                 f"{mae(e_r)} / {w1(e_r)} | {mae(e_n)} / {w1(e_n)} |")
    L.append("")
    # nass
    y = D["obs_wet"]
    idx = [i for i, v in enumerate(y) if v is not None]
    preds = {"SNOWPACK direkt (LWC > 1 %)": {i: D["snp_wet"][i] for i in idx if D["snp_wet"][i] is not None},
             "RF Modell": lowo(rf(), D["X"], y, seas, idx),
             "RF + Nachbarn": lowo(rf(), XB, y, seas, idx)}
    per_winter(L, f"Oberfläche nass (Nässe-Index >= {WET_INDEX}) ja/nein -- {sum(y[i] for i in idx)} nass von {len(idx)}",
               y, preds, seas, idx)
    # Kornform-Gruppe
    y = D["obs_group"]
    idx = [i for i, v in enumerate(y) if v]
    preds = {"SNOWPACK direkt": {i: D["snp_group"][i] for i in idx if D["snp_group"][i]},
             "RF Modell": lowo(rf(), D["X"], y, seas, idx),
             "RF + Nachbarn": lowo(rf(), XB, y, seas, idx)}
    cnt = Counter(y[i] for i in idx)
    per_winter(L, "Kornform-Gruppe der obersten Schicht (" + ", ".join(f"{g} {cnt[g]}" for g in GROUPS) + ")",
               y, preds, seas, idx)


def part_d(cl, profiles, by, exps, L):
    L += ["## D  Physik-Experimente: App-Label und Random Forest auf denselben Profilen", ""]
    data = {}
    for name, pat in exps:
        rows = load_rows(pat)
        if rows:
            data[name] = dataset(cl, profiles, rows, by)
    if len(data) < 2:
        L += ["_Nur ein Experiment vorhanden -- übersprungen._", ""]
        return
    common = set.intersection(*[{i for i, s in zip(d["id"], d["surface"]) if s} for d in data.values()])
    L += [f"{len(common)} Profile, die in allen {len(data)} Experimenten gerechnet wurden.", "",
          "| Experiment | App-Label: Treffer / balanc. | RF: Treffer / balanc. | SNOWPACK Härte MAE | SNOWPACK nass: balanc. | hart+Harsch erkannt (App) |",
          "|---|---|---|---|---|---|"]
    for name, d in data.items():
        idx = [i for i, pid in enumerate(d["id"]) if pid in common]
        y = d["surface"]
        pr = lowo(rf(), d["X"], y, d["season"], idx)
        ii = [i for i in idx if i in pr]
        a0, b0 = acc_bal([y[i] for i in ii], [d["app"][i] for i in ii])
        a1, b1 = acc_bal([y[i] for i in ii], [pr[i] for i in ii])
        hs = [abs(d["snp_hard"][i] - d["obs_hard"][i]) for i in idx
              if d["snp_hard"][i] is not None and d["obs_hard"][i] is not None]
        wi = [i for i in idx if d["snp_wet"][i] is not None and d["obs_wet"][i] is not None]
        _, bw = acc_bal([d["obs_wet"][i] for i in wi], [d["snp_wet"][i] for i in wi])
        hc = [i for i in idx if y[i] in ("hard", "crust")]
        rec = sum(d["app"][i] in ("hard", "crust") for i in hc) / max(1, len(hc))
        L.append(f"| {name} | {a0:.3f} / {b0:.3f} | {a1:.3f} / {b1:.3f} | {sum(hs) / max(1, len(hs)):.2f} | "
                 f"{bw:.3f} | {rec:.0%} |")
    L.append("")


def part_e(cl, profiles, by, D, extra_pat, L):
    rows = load_rows(extra_pat) if extra_pat else []
    L += ["## E  Ältere Winter (ERA5-Antrieb) zusätzlich im Training", ""]
    if not rows:
        L += ["_Keine ERA5-Läufe gefunden -- übersprungen._", ""]
        return
    E = dataset(cl, profiles, rows, by)
    ei = [i for i, v in enumerate(E["surface"]) if v]
    y, seas = D["surface"], D["season"]
    idx = [i for i, v in enumerate(y) if v]
    L += [f"Zusätzlich {len(ei)} Profile aus " + ", ".join(sorted(set(E['season'][i] for i in ei))) +
          ". Getestet wird nur auf den ICON-Wintern (jeder einmal).", ""]
    p0, p1 = {}, {}
    for w in sorted({seas[i] for i in idx}):
        tr = [i for i in idx if seas[i] != w]
        te = [i for i in idx if seas[i] == w]
        m0 = rf()().fit([D["X"][i] for i in tr], [y[i] for i in tr])
        m1 = rf()().fit([D["X"][i] for i in tr] + [E["X"][i] for i in ei], [y[i] for i in tr] + [E["surface"][i] for i in ei])
        Xt = [D["X"][i] for i in te]
        p0.update(zip(te, m0.predict(Xt)))
        p1.update(zip(te, m1.predict(Xt)))
    per_winter(L, "Oberflächenklasse", y, {"nur ICON-Winter": p0, "ICON + ERA5-Winter": p1}, seas, idx)


ASP = {"N": 0, "NNE": 22.5, "NE": 45, "ENE": 67.5, "E": 90, "ESE": 112.5, "SE": 135, "SSE": 157.5, "S": 180,
       "SSW": 202.5, "SW": 225, "WSW": 247.5, "W": 270, "WNW": 292.5, "NW": 315, "NNW": 337.5}


def _asp(p):
    a = p.get("aspect")
    if isinstance(a, str):
        return ASP.get(a.strip().upper(), _f(a))
    return _f(a)


def part_f(profiles, L):
    """Obergrenze: wie oft stimmen zwei Beobachter überein (gleicher Tag, nah, ähnliche Lage)?"""
    by = defaultdict(list)
    for p in profiles.values():
        if p.get("t") and p.get("surface") in C and _f(p.get("lat")) is not None and _f(p.get("lon")) is not None:
            by[p["t"][:10]].append(p)
    L += ["## F  Obergrenze: Übereinstimmung zwischen zwei Beobachtern", "",
          "Paare von SLF-Profilen am selben Tag (bzw. 1 Tag auseinander). Ähnliche Lage: Exposition höchstens "
          "45° verschieden (oder beide flach, Neigung < 10°). So gut kann kein Modell werden, das nur die Lage kennt.", ""]
    L += ["| Paare | n | gleiche Oberflächenklasse | Härte ±1 Stufe | gleiche Kornform-Gruppe |", "|---|---|---|---|---|"]

    def stats(name, pairs):
        if not pairs:
            L.append(f"| {name} | 0 | – | – | – |")
            return
        same = sum(a["surface"] == b["surface"] for a, b in pairs) / len(pairs)
        hp = [(_top(a), _top(b)) for a, b in pairs]
        hp = [(x.get("hardness"), y.get("hardness")) for x, y in hp if x and y]
        hp = [(x, y) for x, y in hp if x is not None and y is not None]
        gp = [(GRAIN_GROUP.get((_top(a) or {}).get("form") or ""), GRAIN_GROUP.get((_top(b) or {}).get("form") or ""))
              for a, b in pairs]
        gp = [(x, y) for x, y in gp if x and y]
        h = f"{sum(abs(x - y) <= 1 for x, y in hp) / len(hp):.0%}" if hp else "–"
        g = f"{sum(x == y for x, y in gp) / len(gp):.0%}" if gp else "–"
        L.append(f"| {name} | {len(pairs)} | {same:.0%} | {h} | {g} |")

    def pairs(max_km, max_dz, similar, lag):
        out = []
        days = sorted(by)
        for d in days:
            d2 = date.fromordinal(date.fromisoformat(d).toordinal() + lag).isoformat()
            A, B = by[d], by.get(d2, [])
            for i, a in enumerate(A):
                for b in (A[i + 1:] if lag == 0 else B):
                    km = 111.2 * math.hypot(a["lat"] - b["lat"], (a["lon"] - b["lon"]) * math.cos(math.radians(a["lat"])))
                    za, zb = _f(a.get("elev")), _f(b.get("elev"))
                    if km > max_km or (za is not None and zb is not None and abs(za - zb) > max_dz):
                        continue
                    if similar:
                        sa, sb = _f(a.get("slope")) or 0, _f(b.get("slope")) or 0
                        aa, ab = _asp(a), _asp(b)
                        flat = sa < 10 and sb < 10
                        if not flat:
                            if aa is None or ab is None or sa < 10 or sb < 10:
                                continue
                            if abs((aa - ab + 180) % 360 - 180) > 45:
                                continue
                    out.append((a, b))
        return out
    stats("gleicher Tag, <= 5 km, <= 200 m, ähnliche Lage", pairs(5, 200, True, 0))
    stats("gleicher Tag, <= 10 km, <= 300 m, ähnliche Lage", pairs(10, 300, True, 0))
    stats("gleicher Tag, <= 10 km, <= 300 m, beliebige Lage", pairs(10, 300, False, 0))
    stats("1 Tag später, <= 10 km, <= 300 m, ähnliche Lage", pairs(10, 300, True, 1))
    stats("gleicher Tag, beliebig weit (Zufall)", pairs(1e9, 1e9, False, 0)[:20000])
    L += ["", "_Zum Vergleich: Modell + Random Forest 47 % gleiche Klasse; App-Label 45 %._", ""]


def main(a):
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from variant_a import classify as cl
    profiles = load_profiles(a.profiles)
    by = neighbour_index(profiles)
    exps = [tuple(e.split("=", 1)) for e in a.exp]
    base_rows = load_rows(exps[0][1])
    D = dataset(cl, profiles, base_rows, by)
    L = ["# ML v3: Schwellen oder Muster, Nachbar-Beobachtungen, andere Zielgrössen, Physik, ältere Winter", "",
         f"Basis: Experiment {exps[0][0]}, {sum(1 for s in D['surface'] if s)} Profile mit Oberflächenklasse; "
         "Winter: " + ", ".join(f"{w} {n}" for w, n in sorted(Counter(D['season']).items())), ""]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    XB = None

    def run(nm, fn):
        try:
            return fn()
        except Exception:
            L.extend([f"## {nm}: Fehler", "", "```", traceback.format_exc()[-1500:], "```", ""])
            print(traceback.format_exc(), file=sys.stderr)
        finally:
            (out / "ml_v3_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    if not a.skip_abc:
        run("A", lambda: part_a(D, L))
        XB = run("B", lambda: part_b(D, L))
    if XB is None:
        XB = [D["X"][i] + D["NB"][i] for i in range(len(D["X"]))]
    if not a.skip_abc:
        run("C", lambda: part_c(D, L, XB))
    run("D", lambda: part_d(cl, profiles, by, exps, L))
    run("E", lambda: part_e(cl, profiles, by, D, a.extra, L))
    run("F", lambda: part_f(profiles, L))
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--profiles", nargs="+", required=True)
    ap.add_argument("--exp", action="append", required=True, help="name=muster; das erste ist die Basis")
    ap.add_argument("--extra", default=None, help="Modellprofile älterer Winter (ERA5) für Teil E")
    ap.add_argument("--out", default="ml")
    ap.add_argument("--skip-abc", action="store_true", help="nur D, E, F")
    main(ap.parse_args())
