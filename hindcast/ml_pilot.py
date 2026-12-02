#!/usr/bin/env python3
"""ML-Pilot: lernt aus SNOWPACK-Schichten die beobachtete Kornform (und die Oberflächenklasse).

Daten: Modellprofile (run_model.py) + SLF-Profile (sds_profiles.py). Jedes Beobachtungsprofil
wird mit seinem Modellprofil per Schicht-Ausrichtung (DTW, compare.dtw_align) verbunden; jede
Stützstelle (3 cm) ergibt ein Beispiel: Merkmale der Modellschicht -> beobachtete Kornform.

Modelle: Random Forest (scikit-learn) und Gradient Boosting (LightGBM).
Prüfung: Training auf einem Winter, Test auf dem anderen (--train / --test), nie gemischt.
Messlatten: SNOWPACK allein (Kornform der Modellschicht) und Klimatologie (häufigste
beobachtete Kornform je Monat, 500-m-Band und Tiefenklasse, aus dem Trainingswinter).

  python hindcast/ml_pilot.py --model-dir model --profiles "data/profiles_*.jsonl" \
      --model-out "dl/out/model_baseline_*.jsonl" --train 2024/25 --test 2025/26 --out ml
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare as C  # noqa: E402

# Zielklassen: seltene/ähnliche Formen zusammengefasst
GROUP = {"PP": "PP", "DF": "DF", "RG": "RG", "FC": "FC", "FCxr": "FC", "DH": "DH", "SH": "SH",
         "MF": "MF", "IF": "MF"}
CLASSES = ["PP", "DF", "RG", "FC", "DH", "SH", "MF"]
WX = True                     # Wetter-Merkmale verwenden (ml_v2 schaltet für den Vergleich ab)
FORM_NUM = {f: i for i, f in enumerate(["PP", "DF", "RG", "FC", "FCxr", "DH", "SH", "MF", "IF"])}


def season_of(t):
    y, m = int(t[:4]), int(t[5:7])
    s = y if m >= 9 else y - 1
    return f"{s}/{(s + 1) % 100:02d}"


def model_layers_full(m):
    """Modellschichten mit allen Merkmalen, unten -> oben."""
    out = []
    for L in m["model"]["layers"]:
        g = L.get("grain")
        f1 = C.F1.get(g // 100) if g else None
        f2 = C.F1.get((g // 10) % 10) if g else None
        out.append({**L, "form": f1, "form2": f2, "crust": bool(g) and g // 100 == 7 and g % 10 == 2,
                    "hardness": abs(L["hardness"]) if L.get("hardness") is not None else None})
    return out


def features(L, below, above, depth, hs, p, m):
    """Merkmalsvektor einer Modellschicht."""
    tg = None
    if L.get("temp") is not None and below and below.get("temp") is not None:
        dz = ((L["top"] + L["bottom"]) - (below["top"] + below["bottom"])) / 2 / 100.0
        tg = abs(L["temp"] - below["temp"]) / dz if dz > 0 else None
    asp = p.get("aspect")
    mo = int(p["t"][5:7])
    v = {
        "m_form": FORM_NUM.get(L.get("form"), -1), "m_form2": FORM_NUM.get(L.get("form2"), -1),
        "m_crust": int(bool(L.get("crust"))),
        "density": L.get("density"), "temp": L.get("temp"), "temp_grad": tg, "lw": L.get("lw"),
        "rg_mm": L.get("rg_mm"), "hardness": L.get("hardness"), "thick": L["top"] - L["bottom"],
        "age_d": L.get("age_d"), "dd": L.get("dd"), "sp": L.get("sp"),
        "depth": depth, "rel_h": (hs - depth) / hs if hs else None, "hs": hs,
        "dens_above": above.get("density") if above else None,
        "hard_above": above.get("hardness") if above else None,
        "elev": p.get("elev"), "slope": p.get("slope") or 0.0,
        "asp_sin": math.sin(math.radians(asp)) if asp is not None else 0.0,
        "asp_cos": math.cos(math.radians(asp)) if asp is not None else 0.0,
        "flat": int(not p.get("slope") or p["slope"] < 10),
        "forcing_km": _forcing_km(m.get("forcing")),
        "month_sin": math.sin(2 * math.pi * mo / 12), "month_cos": math.cos(2 * math.pi * mo / 12),
    }
    if WX:                                   # Wetter der letzten Tage (run_model.weather_features)
        for k, x in (m.get("wx") or {}).items():
            v[f"wx_{k}"] = x
    return v


def _forcing_km(label):
    """Auflösung des Wettermodells, das den Hang antrieb (Label aus forcing.py)."""
    s = (label or "").lower()
    return 1.0 if "icon_ch1" in s else 2.1 if "icon_ch2" in s else 2.2 if "icon_d2" in s else \
        25.0 if "archive" in s else None


def build(profiles, model_rows):
    """Beispiele (Schichten) und Profil-Beispiele (Oberfläche)."""
    X, y, meta = [], [], []
    S, sy, smeta = [], [], []
    T, ty, tmeta = [], [], []              # oberste 50 cm, feste Tiefe ab Oberfläche
    for m in model_rows:
        p = profiles.get(m["profile_id"])
        if not p or not p.get("layers") or not m["model"]["layers"]:
            continue
        ol = sorted(p["layers"], key=lambda L: L["bottom"])
        ml = model_layers_full(m)
        ohs = p.get("hs") or ol[-1]["top"]
        mhs = m["model"]["hs"]
        if not ohs or not mhs:
            continue
        so = [C.at_depth(ol, ohs, d) for d in _depths(ohs)]
        sm = [C.at_depth(ml, mhs, d) for d in _depths(mhs)]
        path = C.dtw_align([(L["form"], L.get("hardness")) if L else (None, None) for L in so],
                           [(L["form"], L.get("hardness")) if L else (None, None) for L in sm])
        idx = {id(L): k for k, L in enumerate(ml)}
        season = season_of(p["t"])
        for i, j in path:
            o, q = so[i], sm[j]
            if not o or not q or GROUP.get(o["form"]) is None:
                continue
            k = idx[id(q)]
            d = _depths(mhs)[j]
            X.append(features(q, ml[k - 1] if k > 0 else None, ml[k + 1] if k + 1 < len(ml) else None,
                              d, mhs, p, m))
            y.append(GROUP[o["form"]])
            meta.append({"season": season, "profile": p["id"], "month": p["t"][5:7],
                         "band": int((p.get("elev") or 0) // 500 * 500), "dbin": min(5, int(d // 20)),
                         "snowpack": GROUP.get(q["form"])})
        for d in range(1, C.TOP_CM, 2):
            o, q = C.at_depth(ol, ohs, d), C.at_depth(ml, mhs, d)
            if not o or not q or GROUP.get(o["form"]) is None:
                continue
            k = idx[id(q)]
            T.append(features(q, ml[k - 1] if k > 0 else None, ml[k + 1] if k + 1 < len(ml) else None,
                              d, mhs, p, m))
            ty.append(GROUP[o["form"]])
            tmeta.append({"season": season, "month": p["t"][5:7], "band": int((p.get("elev") or 0) // 500 * 500),
                          "dbin": min(4, d // 10), "snowpack": GROUP.get(q["form"])})
        # Oberfläche: oberste Modellschicht + Zusammenfassung der obersten 10 cm
        if p.get("surface"):
            top = ml[-1]
            t10 = [L for L in ml if mhs - L["top"] < 10]
            v = features(top, ml[-2] if len(ml) > 1 else None, None, 0.0, mhs, p, m)
            for key in ("density", "hardness", "lw", "rg_mm"):
                xs = [L.get(key) for L in t10 if L.get(key) is not None]
                v[f"top10_{key}"] = sum(xs) / len(xs) if xs else None
            S.append(v)
            sy.append(p["surface"])
            mp = C.model_layers(m["model"])
            prof = SP.Profile(pid="m", t=None, lat=0, lon=0, hs=mhs)
            prof.layers = [SP.Layer(L["bottom"], L["top"], L["form"], L["form2"], L["crust"], L["hardness"], L["wet"])
                           for L in mp]
            smeta.append({"season": season, "month": p["t"][5:7], "band": int((p.get("elev") or 0) // 500 * 500),
                          "snowpack": SP.observed(prof)[0]})
    return X, y, meta, S, sy, smeta, T, ty, tmeta


def _depths(hs, dz=C.DTW_DZ):
    out, d = [], dz / 2
    while d < hs:
        out.append(d)
        d += dz
    return out


def evaluate(name, y_true, y_pred, labels):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    yt = [a for a, b in zip(y_true, y_pred) if b is not None]
    yp = [b for b in y_pred if b is not None]
    gsim = sum((C.sim(a, b) or 0.0) for a, b in zip(yt, yp)) / len(yt) if yt else None
    return {"name": name, "n": len(yt), "accuracy": accuracy_score(yt, yp),
            "balanced_accuracy": balanced_accuracy_score(yt, yp),
            "macro_f1": f1_score(yt, yp, labels=labels, average="macro", zero_division=0),
            "grain_sim": gsim}


def climatology(meta_tr, y_tr, meta_te, keyf):
    c = defaultdict(Counter)
    for mt, yy in zip(meta_tr, y_tr):
        c[keyf(mt)][yy] += 1
    overall = Counter(y_tr).most_common(1)[0][0]
    return [c[keyf(mt)].most_common(1)[0][0] if c.get(keyf(mt)) else overall for mt in meta_te]


def run_task(title, X, y, meta, train, test, labels, keyf, L, outdir, tag, detail=True):
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.inspection import permutation_importance
    import lightgbm as lgb

    tr = [i for i, mt in enumerate(meta) if mt["season"] in train]
    te = [i for i, mt in enumerate(meta) if mt["season"] == test]
    if detail:
        L += [f"## {title}", "", f"Training {', '.join(train)}: {len(tr)} Beispiele, Test {test}: {len(te)} Beispiele", ""]
    if len(tr) < 50 or len(te) < 50:
        if detail:
            L += ["Zu wenig Daten für diesen Vergleich.", ""]
        return None
    # alle Merkmale als Zahl (fehlende -> NaN); Spalten ohne jeden Wert fallen weg
    df = pd.DataFrame(X).apply(pd.to_numeric, errors="coerce").astype(float)
    empty = [c for c in df.columns if df[c].isna().all()]
    df = df.drop(columns=empty)
    if empty and detail:
        L += [f"_Ohne Werte, nicht verwendet: {', '.join(empty)}_", ""]
    Xtr, Xte = df.iloc[tr], df.iloc[te]
    ytr = [y[i] for i in tr]
    yte = [y[i] for i in te]
    res = [evaluate("SNOWPACK allein", yte, [meta[i]["snowpack"] for i in te], labels),
           evaluate("Klimatologie", yte, climatology([meta[i] for i in tr], ytr, [meta[i] for i in te], keyf), labels)]

    rf = RandomForestClassifier(n_estimators=400, min_samples_leaf=5, class_weight="balanced_subsample",
                                n_jobs=-1, random_state=0)
    rf.fit(Xtr.fillna(-999), ytr)
    res.append(evaluate("Random Forest", yte, list(rf.predict(Xte.fillna(-999))), labels))

    gb = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=30,
                            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
                            random_state=0, verbose=-1)
    gb.fit(Xtr, ytr)
    res.append(evaluate("Gradient Boosting (LightGBM)", yte, list(gb.predict(Xte)), labels))
    for r in res:
        r["n_train"] = len(tr)
    if not detail:
        return res

    L += ["| Verfahren | n | Treffer | balanc. Treffer | Makro-F1 | Kornform-Ähnl. |", "|---|---|---|---|---|---|"]
    for r in res:
        L.append(f"| {r['name']} | {r['n']} | {r['accuracy']:.3f} | {r['balanced_accuracy']:.3f} | "
                 f"{r['macro_f1']:.3f} | {r['grain_sim']:.3f} |" if r["grain_sim"] is not None else
                 f"| {r['name']} | {r['n']} | {r['accuracy']:.3f} | {r['balanced_accuracy']:.3f} | {r['macro_f1']:.3f} | – |")
    L.append("")

    # Verwechslungstabelle des besten Modells (Gradient Boosting) vs. SNOWPACK allein
    from sklearn.metrics import confusion_matrix
    for nm, pred in (("SNOWPACK allein", [meta[i]["snowpack"] or "?" for i in te]), ("Gradient Boosting", list(gb.predict(Xte)))):
        cm = confusion_matrix(yte, pred, labels=labels)
        L += [f"**{nm}** (Zeilen beobachtet, % je Zeile)", "", "| beob. \\\\ vorhergesagt | " + " | ".join(labels) + " | n |",
              "|---" * (len(labels) + 2) + "|"]
        for k, lab in enumerate(labels):
            n = cm[k].sum()
            if n:
                L.append(f"| {lab} | " + " | ".join(f"{100 * v / n:.0f}" for v in cm[k]) + f" | {n} |")
        L.append("")

    # Wichtigste Merkmale (Permutation auf einer Stichprobe des Testwinters)
    rng = np.random.default_rng(0)
    sub = rng.choice(len(te), size=min(4000, len(te)), replace=False)
    pi = permutation_importance(gb, Xte.iloc[sub], [yte[k] for k in sub], n_repeats=3, random_state=0,
                                scoring="balanced_accuracy")
    order = np.argsort(-pi.importances_mean)[:12]
    L += ["**Wichtigste Merkmale** (Gradient Boosting, Verlust an balanc. Treffern wenn gemischt)", "",
          "| Merkmal | Wichtigkeit |", "|---|---|"]
    L += [f"| {Xte.columns[k]} | {pi.importances_mean[k]:.3f} |" for k in order]
    L.append("")
    json.dump(res, open(outdir / f"metrics_{tag}.json", "w"), indent=1)
    return res


def main(a):
    global SP
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from variant_a import slf_profiles as SP  # noqa
    profiles = {}
    for f in sorted({x for pat in a.profiles for x in glob.glob(pat)}):
        for line in open(f, encoding="utf-8"):
            p = json.loads(line)
            profiles[p["id"]] = p
    rows, seen = [], set()
    for f in sorted({x for pat in a.model_out for x in glob.glob(pat)}):
        for line in open(f, encoding="utf-8"):
            m = json.loads(line)
            if m["profile_id"] not in seen:          # Profil an Subregionsgrenze nur einmal
                seen.add(m["profile_id"])
                rows.append(m)
    X, y, meta, S, sy, smeta, T, ty, tmeta = build(profiles, rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    L = ["# ML-Pilot: Kornform und Oberfläche aus SNOWPACK-Schichten", "",
         f"{len(profiles)} Profile, {len(rows)} Modellprofile, {len(X)} Schicht-Beispiele, {len(S)} Oberflächen-Beispiele.",
         f"Seasons: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(m['season'] for m in meta).items())), ""]
    train = [t.strip() for t in a.train.split(",") if t.strip()]
    L += ["_Hinweis: Die Schicht-Ausrichtung ordnet nach Kornform zu und begünstigt damit SNOWPACK allein "
          "gegenüber der Klimatologie. Fair ist der Vergleich in fester Tiefe (oberste 50 cm)._", ""]
    tasks = [
        ("layer", "Kornform pro Schicht, Schicht-Ausrichtung", X, y, meta, CLASSES,
         lambda mt: (mt["month"], mt["band"], mt["dbin"])),
        ("top50", "Kornform oberste 50 cm, feste Tiefe ab Oberfläche (fairer Vergleich mit der Klimatologie)",
         T, ty, tmeta, CLASSES, lambda mt: (mt["month"], mt["band"], mt["dbin"])),
        ("surface", "Oberflächenklasse pro Profil", S, sy, smeta,
         ["powder", "crust", "wet", "hard", "faceted", "thin", "none"], lambda mt: (mt["month"], mt["band"])),
    ]
    # Lernkurve: mit den letzten 1, 2, ... Trainingswintern, Test immer derselbe Winter
    if len(train) > 1:
        L += ["## Lernkurve (Test immer " + a.test + ")", "",
              "Trainiert mit den letzten k Wintern vor dem Test. Steigt die Leistung mit k, helfen mehr Daten.", "",
              "| Aufgabe | Trainingswinter | Beispiele | SNOWPACK allein | Klimatologie | Random Forest | Gradient Boosting |",
              "|---|---|---|---|---|---|---|"]
        for tag, title, XX, yy, mm, labels, keyf in tasks:
            for k in range(1, len(train) + 1):
                tr_k = train[-k:]
                res = run_task(title, XX, yy, mm, tr_k, a.test, labels, keyf, L, out, tag, detail=False)
                if not res:
                    continue
                cell = lambda r: f"{r['accuracy']:.3f} / {r['balanced_accuracy']:.3f}"
                L.append(f"| {tag} | {', '.join(tr_k)} | {res[0]['n_train']} | " + " | ".join(cell(r) for r in res) + " |")
        L += ["", "_Zellen: Treffer / balancierte Treffer._", ""]
    for tag, title, XX, yy, mm, labels, keyf in tasks:
        run_task(f"{title} (Training {', '.join(train)}, Test {a.test})", XX, yy, mm, train, a.test, labels, keyf,
                 L, out, tag)
    (out / "ml_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--profiles", nargs="+", required=True)
    ap.add_argument("--model-out", nargs="+", required=True)
    ap.add_argument("--train", default="2024/25", help="Trainingswinter, kommagetrennt, älteste zuerst")
    ap.add_argument("--test", default="2025/26")
    ap.add_argument("--out", default="ml")
    main(ap.parse_args())
