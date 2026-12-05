#!/usr/bin/env python3
"""A: Fehler-Diagnose -- unter welchen Bedingungen liegt SNOWPACK daneben?

Nicht die Schneeart vorhersagen, sondern den FEHLER des Modells (SNOWPACK direkt, ohne ML) gegen
die SLF-Profile, und schauen, ob Wetter und Lage ihn erklären:

  Zahlen (Modell − Beobachtung):
    hs_err      Schneehöhe [cm]
    tss_err     Temperatur an der Schneeoberfläche [°C] (oberster Messpunkt)
    t10_err     Temperatur 10 cm unter der Oberfläche [°C]
    t30_err     Temperatur 30 cm unter der Oberfläche [°C]
  Ja/Nein (nur auf der passenden Teilmenge):
    crust_miss  Beobachter: Kruste, Modell: keine Kruste
    wet_miss    Beobachter: nass, Modell: nicht nass
    wet_false   Modell: nass, Beobachter: nicht nass
    hard_miss   Beobachter: hart, Modell: Pulver
    powder_false Modell: Pulver, Beobachter: kein Pulver

Merkmale: 24 Wetter-Merkmale der letzten Stunden/Tage aus dem Hang-Antrieb (wx_*), dazu Höhe,
Neigung, Exposition (sin/cos), Monat, Uhrzeit, Sonne auf den Hang (Strahlung x Ausrichtung),
Klarheit (Strahlung / Strahlung bei klarem Himmel).

Pro Zielgrösse:
  1. Lässt sich der Fehler überhaupt vorhersagen? RF, jeder Winter einmal Test: R² bzw. AUC.
     Kein Können = kein systematisches Muster in diesen Grössen (dann ist es Zufall/Beobachter).
  2. Welche Grössen tragen? Permutations-Wichtigkeit auf den Testwintern.
  3. Wie? Fehler je Fünftel der wichtigsten Grössen (rohe Mittel, mit n) und Exposition x Klarheit.

  python hindcast/error_diag.py --model-dir model --profiles "data/profiles_*.jsonl" \
      --model-out "dl/out/model_ilwr_damped_*.jsonl" --out ml
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from surface_rf_train import season_of  # noqa: E402

NEW = "2026/27"
ASP = {"N": 0, "NNE": 22.5, "NE": 45, "ENE": 67.5, "E": 90, "ESE": 112.5, "SE": 135, "SSE": 157.5, "S": 180,
       "SSW": 202.5, "SW": 225, "WSW": 247.5, "W": 270, "WNW": 292.5, "NW": 315, "NNW": 337.5}
NAMES = {"hs_err": "Schneehöhe Modell − Beobachtung [cm]", "tss_err": "Oberflächentemperatur Modell − Beob. [°C]",
         "t10_err": "Temperatur 10 cm tief Modell − Beob. [°C]", "t30_err": "Temperatur 30 cm tief Modell − Beob. [°C]",
         "crust_miss": "Kruste verpasst (Beob. Kruste, Modell nicht)", "wet_miss": "Nass verpasst (Beob. nass, Modell nicht)",
         "wet_false": "Nass zu viel (Modell nass, Beob. nicht)", "hard_miss": "Hart verpasst (Beob. hart, Modell Pulver)",
         "powder_false": "Pulver zu viel (Modell Pulver, Beob. nicht)"}
FEAT_DE = {"elev": "Höhe", "slope": "Neigung", "asp_sin": "Exposition Ost(+)/West(−)", "asp_cos": "Exposition Nord(+)/Süd(−)",
           "month": "Monat", "hour": "Uhrzeit (UTC)", "sun_slope24": "Sonne auf den Hang 24 h", "sun_slope72": "Sonne auf den Hang 72 h",
           "clear24": "Klarheit 24 h (1 = wolkenlos)", "clear72": "Klarheit 72 h", "mod_hs": "Schneehöhe Modell"}


def _f(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def aspect_deg(a):
    if isinstance(a, str):
        return ASP.get(a.strip().upper(), _f(a))
    return _f(a)


def clear_sky_mj(lat, doy, hours=24):
    """Tagessumme Globalstrahlung bei klarem Himmel, horizontal [MJ/m²] (Haurwitz)."""
    d = math.radians(23.44) * math.sin(2 * math.pi * (284 + doy) / 365)
    la = math.radians(lat)
    tot = 0.0
    for m in range(0, 24 * 60, 10):
        h = math.radians(15 * (m / 60 - 12))
        cz = math.sin(la) * math.sin(d) + math.cos(la) * math.cos(d) * math.cos(h)
        if cz > 0:
            tot += 1098 * cz * math.exp(-0.057 / cz) * 600
    return tot / 1e6 * hours / 24


def temp_at_depth(points, hs, depth):
    """Temperatur in `depth` cm unter der Oberfläche aus [(Höhe, T)], linear interpoliert."""
    if not points or hs is None:
        return None
    z = hs - depth
    pts = sorted(points)
    if z > pts[-1][0] + 2 or z < pts[0][0] - 2:
        return None
    for (h0, t0), (h1, t1) in zip(pts, pts[1:]):
        if h0 <= z <= h1:
            return t0 if h1 == h0 else t0 + (t1 - t0) * (z - h0) / (h1 - h0)
    return pts[-1][1] if z >= pts[-1][0] else pts[0][1]


def load(a):
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from variant_a import slf_profiles as sp
    import compare as CMP
    profiles = {}
    for f in sorted({x for pat in a.profiles for x in glob.glob(pat)}):
        for line in open(f, encoding="utf-8"):
            p = json.loads(line)
            profiles[p["id"]] = p
    rows, seen = [], set()
    for f in sorted({x for pat in a.model_out for x in glob.glob(pat)}):
        for line in open(f, encoding="utf-8"):
            m = json.loads(line)
            if m["profile_id"] not in seen and m["profile_id"] in profiles:
                seen.add(m["profile_id"])
                rows.append(m)
    wx_keys = sorted({k for m in rows for k, v in (m.get("wx") or {}).items() if isinstance(v, (int, float))})
    R = []
    for m in rows:
        p = profiles[m["profile_id"]]
        if not p.get("t") or not m.get("wx"):
            continue
        mod = m["model"]
        Ls = mod.get("layers") or []
        mhs = mod.get("hs")
        t = datetime.fromisoformat(p["t"].replace("Z", ""))
        lat = _f(p.get("lat")) or 46.5
        asp = aspect_deg(m.get("run_aspect") if m.get("run_aspect") is not None else p.get("aspect"))
        sl = _f(m.get("run_slope") if m.get("run_slope") is not None else p.get("slope")) or 0.0
        wx = m["wx"]
        r = {"id": p["id"], "season": season_of(p["t"]), "day": p["t"][:10]}
        for k in wx_keys:
            r["wx_" + k] = _f(wx.get(k))
        r["elev"] = _f(m.get("run_elev") if m.get("run_elev") is not None else p.get("elev"))
        r["slope"] = sl
        r["asp_sin"] = math.sin(math.radians(asp)) if asp is not None and sl >= 5 else 0.0
        r["asp_cos"] = math.cos(math.radians(asp)) if asp is not None and sl >= 5 else 0.0
        r["month"] = t.month
        r["hour"] = t.hour + t.minute / 60
        cs = clear_sky_mj(lat, t.timetuple().tm_yday)
        # Ausrichtung zur Sonne (Mittag, grob): Südhang steil = mehr, Nordhang steil = weniger
        fac = 1 + math.sin(math.radians(sl)) * (-(r["asp_cos"]) if sl >= 5 else 0.0)
        for h in (24, 72):
            s = _f(wx.get(f"iswr_sum{h}"))
            r[f"clear{h}"] = None if s is None else min(1.5, s / (cs * h / 24))
            r[f"sun_slope{h}"] = None if s is None else s * fac
        r["mod_hs"] = mhs
        # Zielgrössen
        r["hs_err"] = (mhs - p["hs"]) if mhs is not None and _f(p.get("hs")) is not None else None
        ot = [(float(h), float(v)) for h, v in (p.get("temps") or [])]
        ohs = _f(p.get("hs"))
        mt = [(L["top"], L["temp"]) for L in Ls if L.get("temp") is not None]
        if ot and ohs and mt and mhs:
            r["tss_err"] = mt[-1][1] - max(ot)[1] if max(ot)[0] >= ohs - 2 else None
            for d, k in ((10, "t10_err"), (30, "t30_err")):
                a_, b_ = temp_at_depth(mt, mhs, d), temp_at_depth(ot, ohs, d)
                r[k] = None if a_ is None or b_ is None or mhs < d + 5 or ohs < d + 5 else a_ - b_
        # Oberflächenklasse: SNOWPACK direkt gegen Beobachter
        obs = p.get("surface")
        ml = CMP.model_layers(mod)
        mp = sp.Profile(pid="m", t=None, lat=0, lon=0, hs=mhs)
        mp.layers = [sp.Layer(L["bottom"], L["top"], L["form"], L["form2"], L["crust"], L["hardness"], L["wet"]) for L in ml]
        ms = sp.observed(mp)[0] if mhs is not None else None
        r["obs_s"], r["mod_s"] = obs, ms
        if obs and ms:
            r["crust_miss"] = float(ms != "crust") if obs == "crust" else None
            r["wet_miss"] = float(ms != "wet") if obs == "wet" else None
            r["wet_false"] = float(obs != "wet") if ms == "wet" else None
            r["hard_miss"] = float(ms == "powder") if obs == "hard" else None
            r["powder_false"] = float(obs != "powder") if ms == "powder" else None
        R.append(r)
    feats = ["wx_" + k for k in wx_keys] + ["elev", "slope", "asp_sin", "asp_cos", "month", "hour",
                                            "sun_slope24", "sun_slope72", "clear24", "clear72", "mod_hs"]
    return R, feats


def fdesc(f):
    return FEAT_DE.get(f, f.replace("wx_", "Wetter: "))


def analyse(R, feats, target, L, log):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.metrics import r2_score, roc_auc_score
    rows = [r for r in R if r.get(target) is not None and r["season"] != NEW]
    is_bin = target not in ("hs_err", "tss_err", "t10_err", "t30_err")
    L += [f"## {NAMES[target]}", ""]
    if len(rows) < 80:
        L += [f"Zu wenige Fälle ({len(rows)}).", ""]
        return None
    X = np.array([[np.nan if r.get(f) is None else r[f] for f in feats] for r in rows], float)
    X = np.where(np.isnan(X), -999.0, X)
    y = np.array([r[target] for r in rows], float)
    seas = np.array([r["season"] for r in rows])
    W = sorted(set(seas))
    pred = np.full(len(y), np.nan)
    imp = np.zeros(len(feats))
    rng = np.random.default_rng(0)
    for w in W:
        tr, te = seas != w, seas == w
        if is_bin and len(set(y[tr])) < 2:
            continue
        if is_bin:
            m = RandomForestClassifier(300, min_samples_leaf=15, class_weight="balanced", n_jobs=-1, random_state=0).fit(X[tr], y[tr])
            pr = lambda Z: m.predict_proba(Z)[:, 1]
            sc = lambda yy, pp: roc_auc_score(yy, pp) if len(set(yy)) > 1 else np.nan
        else:
            m = RandomForestRegressor(300, min_samples_leaf=15, n_jobs=-1, random_state=0).fit(X[tr], y[tr])
            pr = lambda Z: m.predict(Z)
            sc = r2_score
        pred[te] = pr(X[te])
        base = sc(y[te], pred[te])
        for j in range(len(feats)):
            Z = X[te].copy()
            Z[:, j] = rng.permutation(Z[:, j])
            imp[j] += (base - sc(y[te], pr(Z))) * te.sum()
    ok = ~np.isnan(pred)
    imp /= ok.sum()
    if is_bin:
        skill = roc_auc_score(y[ok], pred[ok])
        L.append(f"{len(y)} Fälle, Rate {y.mean():.0%}. **Vorhersagbarkeit** (jeder Winter einmal Test): AUC {skill:.2f} "
                 f"(0.5 = Zufall, 1 = perfekt).")
    else:
        skill = r2_score(y[ok], pred[ok])
        L.append(f"{len(y)} Fälle, Mittel {y.mean():+.1f}, Streuung {y.std():.1f}. **Vorhersagbarkeit** "
                 f"(jeder Winter einmal Test): R² {skill:.2f} (0 = nicht besser als das Mittel; Anteil erklärbarer Streuung).")
    # Zufallsniveau: gleiche Kette mit innerhalb jedes Winters vertauschten Fehlern
    yn = y.copy()
    for w in W:
        k = np.where(seas == w)[0]
        yn[k] = rng.permutation(yn[k])
    pn = np.full(len(y), np.nan)
    for w in W:
        tr, te = seas != w, seas == w
        if is_bin and len(set(yn[tr])) < 2:
            continue
        M = (RandomForestClassifier if is_bin else RandomForestRegressor)(
            150, min_samples_leaf=15, n_jobs=-1, random_state=1, **({"class_weight": "balanced"} if is_bin else {}))
        M.fit(X[tr], yn[tr])
        pn[te] = M.predict_proba(X[te])[:, 1] if is_bin else M.predict(X[te])
    okn = ~np.isnan(pn)
    null = roc_auc_score(yn[okn], pn[okn]) if is_bin else r2_score(yn[okn], pn[okn])
    L.append(f"Zum Vergleich mit vertauschten Fehlern (Zufall): {null:.2f}.")
    per_w = []
    for w in W:
        k = (seas == w) & ok
        if k.sum() > 20:
            per_w.append(f"{w}: {(roc_auc_score(y[k], pred[k]) if is_bin and len(set(y[k])) > 1 else r2_score(y[k], pred[k])):.2f}"
                         + (f" (Mittel {y[k].mean():+.1f})" if not is_bin else f" (Rate {y[k].mean():.0%})"))
    L += ["Je Winter: " + ", ".join(per_w), ""]
    order = np.argsort(-imp)
    L += ["**Wichtigste Grössen** (Permutations-Wichtigkeit auf den Testwintern: um so viel sinkt "
          + ("die AUC" if is_bin else "das R²") + ", wenn die Grösse zufällig vertauscht wird)", "",
          "| Grösse | Wichtigkeit |", "|---|---|"]
    for j in order[:8]:
        L.append(f"| {fdesc(feats[j])} | {imp[j]:+.3f} |")
    L.append("")
    # rohe Mittel je Fünftel der 4 wichtigsten Grössen
    for j in order[:4]:
        if imp[j] <= 0.002:
            continue
        v = X[:, j]
        k = v > -998
        if k.sum() < 50:
            continue
        qs = np.unique(np.quantile(v[k], [0, .2, .4, .6, .8, 1]))
        cells = []
        for lo, hi in zip(qs[:-1], qs[1:]):
            s = k & (v >= lo) & (v <= hi if hi == qs[-1] else v < hi)
            if s.sum():
                cells.append(f"{lo:.4g}–{hi:.4g}: " + (f"{y[s].mean():.0%}" if is_bin else f"{y[s].mean():+.1f}") + f" (n={s.sum()})")
        L.append(f"- **{fdesc(feats[j])}**: " + " · ".join(cells))
    L.append("")
    # Exposition x Klarheit
    fi = {f: i for i, f in enumerate(feats)}
    if "clear72" in fi:
        sl, sn, cs, cl = X[:, fi["slope"]], X[:, fi["asp_sin"]], X[:, fi["asp_cos"]], X[:, fi["clear72"]]
        grp = np.where(sl < 5, "flach", np.where(cs > 0.7, "N", np.where(cs < -0.7, "S", np.where(sn > 0, "O", "W"))))
        okc = cl > -998
        t1, t2 = (np.quantile(cl[okc], [1 / 3, 2 / 3]) if okc.sum() > 30 else (0.4, 0.7))
        cg = np.where(~okc, "?", np.where(cl < t1, "trüb", np.where(cl < t2, "mittel", "klar")))
        L += [f"**Exposition × Klarheit der letzten 72 h** (trüb < {t1:.2f} ≤ mittel < {t2:.2f} ≤ klar)", "",
              "| Exposition | trüb | mittel | klar |", "|---|---|---|---|"]
        for g in ("N", "O", "S", "W", "flach"):
            cells = []
            for c in ("trüb", "mittel", "klar"):
                s = (grp == g) & (cg == c)
                cells.append("–" if s.sum() < 8 else (f"{y[s].mean():.0%}" if is_bin else f"{y[s].mean():+.1f}") + f" ({s.sum()})")
            L.append(f"| {g} | " + " | ".join(cells) + " |")
        L.append("")
    return {"n": int(len(y)), "skill": float(skill), "null": float(null), "mean": float(y.mean()),
            "top": [(feats[j], float(imp[j])) for j in order[:8]]}


def main(a):
    R, feats = load(a)
    old = [r for r in R if r["season"] != NEW]
    n_t = sum(1 for r in old if r.get("tss_err") is not None)
    L = ["# A: Fehler-Diagnose -- wann liegt SNOWPACK daneben?", "",
         f"{len(old)} Profile mit Modelllauf und Wetter-Merkmalen ({', '.join(sorted({r['season'] for r in old}))}); "
         f"davon {n_t} mit gemessener Oberflächentemperatur. Modell: SNOWPACK direkt (ohne ML), Lauf {a.label}.", "",
         "Vorgehen je Fehler: (1) Random Forest sagt den Fehler aus Wetter und Lage vorher, jeder Winter einmal Test -- "
         "gibt es überhaupt ein Muster? (2) Welche Grössen tragen es? (3) Rohe Mittel je Bereich, damit man die "
         "Richtung sieht. Zusammenhänge, keine Ursachen: Ob eine Grösse wirklich schuld ist, zeigt erst ein Lauf mit "
         "geänderter Physik (Teil C).", ""]
    log, out = [], {}
    for t in NAMES:
        out[t] = analyse(R, feats, t, L, log)
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "error_diag.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    json.dump(out, open(o / "error_diag.json", "w"), indent=1)
    # Zeilen für Teil C (gleiche Fälle wiederverwenden)
    with open(o / "error_diag_rows.jsonl", "w") as f:
        for r in R:
            f.write(json.dumps(r) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--profiles", nargs="+", required=True)
    ap.add_argument("--model-out", nargs="+", required=True)
    ap.add_argument("--label", default="ilwr_damped")
    ap.add_argument("--out", default="ml")
    main(ap.parse_args())
