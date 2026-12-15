#!/usr/bin/env python3
"""Kritische Prüfung der Validierung: wo liegt die Grenze -- Modell, Labels, Auswahl, Mass?

Jeder Teil liefert Kennzahlen je Gruppe und eine Zeile «Folgerung», aus der sich ein Änderungsvorschlag
ableiten lässt. Nur Aggregate, keine Profilzeilen. Jeder Winter einmal Test (RF auf den übrigen).

  A  Auswahl: Treffer nach flach / Nord / Ost-West / Süd, Höhe, Monat; Training nur auf Hängen.
  B  Höhenraster: Treffer nach Abstand Profilhöhe - Modellhang; RF mit dem Abstand als Merkmal.
  C  Label-Regel: Varianten (hart erst ab 1F, Pulver+kantig zusammen, weichere Schwellen) --
     Übereinstimmung zweier Beobachter, Zufall, RF-Treffer, Anteil an der Beobachter-Obergrenze.
  D  Stetige Grössen statt Klassen: lockerer Schnee (cm), Härte oben, Kruste in 5 cm, Schneehöhe --
     SNOWPACK direkt, RF, zwei Beobachter.
  E  Mass: Kosten nach Ski-Relevanz statt «Klasse gleich».
  F  Relativ statt absolut: ordnet das Modell zwei Profile desselben Tages richtig (mehr Pulver, härter)?
  G  Tageszeit: Treffer und Nass-Erkennung nach Uhrzeit des Profils.
  H  Heuristik gegen SNOWPACK je Gruppe: RF nur Wetter, App-Regeln, RF auf SNOWPACK.

  python hindcast/kritik_eval.py --model-dir model --profiles "data/profiles_*.jsonl" \
      --exp "dl/out/model_c_kt_p120_*.jsonl" --out ml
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

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kartenklasse as K  # noqa: E402
import mehrwert as MW  # noqa: E402
import surface_rf_train as T  # noqa: E402

CL = K.CL
BANDS = (1600, 2000, 2400, 2800)
# Ski-Relevanz: 0 gleich, 0.25 für Skifahrer fast gleich, 0.5 ähnlich, 1 falsch
COST_PAIRS = {("powder", "faceted"): 0.25, ("crust", "hard"): 0.5, ("wet", "crust"): 0.75,
              ("thin", "none"): 0.25, ("thin", "crust"): 0.5, ("thin", "hard"): 0.5, ("wet", "thin"): 0.75}


def cost(a, b):
    if a == b:
        return 0.0
    return COST_PAIRS.get((a, b), COST_PAIRS.get((b, a), 1.0))


def pct(x):
    return "–" if x is None or x != x else f"{100 * x:.1f}"


def acc(y, p, idx):
    idx = list(idx)
    return float(np.mean([y[i] == p[i] for i in idx])) if idx else float("nan")


def bal(y, p, idx, drop=("none",)):
    idx = list(idx)
    r = [np.mean([p[i] == c for i in idx if y[i] == c]) for c in CL if c not in drop and any(y[i] == c for i in idx)]
    return float(np.mean(r)) if r else float("nan")


def recall(y, p, idx, c):
    s = [p[i] == c for i in idx if y[i] == c]
    return (float(np.mean(s)), len(s)) if s else (float("nan"), 0)


def delta_ci(days, idx, a, b):
    """Gepaarter Unterschied der Treffer a - b (Listen von 0/1), 95 %-Intervall über Tage."""
    idx = list(idx)
    if len(idx) < 30:
        return "–"
    d = [days[i] for i in idx]
    va = np.array([a[i] for i in idx], float)
    vb = np.array([b[i] for i in idx], float)
    m = 100 * (va.mean() - vb.mean())
    lo, hi = MW.boot(d, lambda jj: 100 * (va[jj].mean() - vb[jj].mean()), n=400)
    return f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def aspect_group(p):
    sl = p.get("slope")
    a = MW.aspect_deg(p.get("aspect")) if not isinstance(p.get("aspect"), str) else None
    if isinstance(p.get("aspect"), str):
        a = {"N": 0, "NE": 45, "NO": 45, "E": 90, "O": 90, "SE": 135, "SO": 135, "S": 180, "SW": 225, "W": 270,
             "NW": 315}.get(p["aspect"].upper())
    if sl is None or sl < 10 or a is None:
        return "flach"
    a %= 360
    if a >= 315 or a < 45:
        return "Nord"
    if 135 <= a < 225:
        return "Süd"
    return "Ost/West"


def elev_group(z):
    if z is None:
        return "?"
    return "< 1800 m" if z < 1800 else "1800–2300 m" if z < 2300 else "2300–2800 m" if z < 2800 else ">= 2800 m"


def local_hour(t):
    try:
        return (int(t[11:13]) + int(t[14:16]) / 60 + 1) % 24          # UTC -> MEZ
    except (TypeError, ValueError):
        return None


# ── Label-Varianten (gleiche Logik wie variant_a.slf_profiles.observed, mit Schaltern) ──

def observed_v(sp, layers, hs, powder_min=5.0, crust_top=3.0, hard_min=None, merge_fac=False):
    """(Klasse, lockerer Schnee cm). hard_min: «hart» nur, wenn in den obersten crust_top+2 cm eine Schicht
    mindestens so hart ist (3 = 1F); sonst weich gesetzt -> powder. merge_fac: kantig locker -> powder."""
    if hs is not None and hs < 3:
        return "none", 0.0
    L = list(reversed(layers))
    if not L:
        return ("thin" if hs is not None and hs < sp.THIN_HS_CM else None), None
    top = L[0]
    pw, pf = 0.0, 0.0
    for x in L:
        soft = (x.hardness is None or x.hardness <= 2.0) and not x.crust
        if soft and x.form in sp.SOFT_NEW:
            pw += x.thick
        elif x.form == "RG" and not x.crust and (x.hardness or 5) <= 1.5:
            pw += x.thick
        elif soft and x.form in sp.FACETS:
            pf += x.thick
        else:
            break
    loose_fac = pf > pw and pf >= powder_min
    if loose_fac and not merge_fac:
        pw = 0.0
    else:
        pw += pf
    if top.wet is not None and top.wet >= sp.WET_INDEX:
        cat = "wet"
    elif pw >= powder_min:
        under = L[next((i for i, x in enumerate(L) if not (x.form in sp.SOFT_NEW | sp.FACETS and (x.hardness or 0) <= 2.0
                                                              and not x.crust)), len(L) - 1)]
        hard_under = under.crust or under.form == "IF" or (under.form == "MF" and (under.hardness or 0) >= 3)
        cat = "crust" if (pw < 10 and hard_under) else "powder"
    else:
        d, cat = 0.0, None
        for x in L:
            if x.crust or x.form == "IF" or (x.form == "MF" and (x.hardness or 0) >= 3):
                cat = "crust"
                break
            d += x.thick
            if d >= crust_top:
                break
        if cat is None:
            if top.form == "MF" and (top.hardness or 5) <= 2:
                cat = "wet"
            elif loose_fac or (top.form in sp.FACETS and (top.hardness or 5) <= 2 and top.thick >= 2):
                cat = "powder" if merge_fac else "faceted"
            else:
                cat = "hard"
                if hard_min is not None:
                    d, hmax = 0.0, 0.0
                    for x in L:
                        hmax = max(hmax, x.hardness or 0.0)
                        d += x.thick
                        if d >= crust_top + 2:
                            break
                    if hmax < hard_min:
                        cat = "powder"
    if hs is not None and hs < sp.THIN_HS_CM and cat != "powder":
        cat = "thin"
    return cat, round(pw, 1)


def to_layers(sp, Ls):
    return [sp.Layer(L["bottom"], L["top"], L.get("form"), L.get("form2"), bool(L.get("crust")), L.get("hardness"),
                     L.get("wet")) for L in (Ls or []) if L.get("top") is not None and L.get("bottom") is not None]


def crust5(layers):
    d = 0.0
    for x in reversed(layers):
        if x.crust or x.form == "IF" or (x.form == "MF" and (x.hardness or 0) >= 3):
            return 1
        d += x.thick
        if d >= 5:
            break
    return 0


VARIANTS = [("heute", {}),
            ("hart erst ab 1F (sonst weich gesetzt = Pulver)", {"hard_min": 3.0}),
            ("Pulver und locker-kantig zusammen", {"merge_fac": True}),
            ("weichere Schwellen (Pulver ab 3 cm, Kruste in 2 cm)", {"powder_min": 3.0, "crust_top": 2.0}),
            ("alles zusammen", {"hard_min": 3.0, "merge_fac": True, "powder_min": 3.0, "crust_top": 2.0})]


# ── Beobachter-Paare ──

def pairs(prof_ids, prof, max_km=5, max_dz=200, similar=True, lag=0):
    by = defaultdict(list)
    for i in prof_ids:
        by[prof[i]["t"][:10]].append(i)
    out = []
    for d, A in by.items():
        B = A if lag == 0 else by.get(date.fromordinal(date.fromisoformat(d).toordinal() + lag).isoformat(), [])
        for k, i in enumerate(A):
            for j in (A[k + 1:] if lag == 0 else B):
                a, b = prof[i], prof[j]
                km = 111.2 * math.hypot(a["lat"] - b["lat"], (a["lon"] - b["lon"]) * math.cos(math.radians(a["lat"])))
                if km > max_km:
                    continue
                za, zb = a.get("elev"), b.get("elev")
                if za is not None and zb is not None and abs(za - zb) > max_dz:
                    continue
                if similar:
                    ga, gb = aspect_group(a), aspect_group(b)
                    if ga != gb:
                        continue
                out.append((i, j))
    return out


def loo_reg(Xa, t, seas, ok):
    """RF-Regression je Testwinter (nur Profile mit Zielwert)."""
    from sklearn.ensemble import RandomForestRegressor
    pred = np.full(len(t), np.nan)
    idx = [i for i in range(len(t)) if ok[i]]
    for w in sorted(set(seas)):
        tr = [i for i in idx if seas[i] != w]
        te = [i for i in idx if seas[i] == w]
        if len(tr) < 50 or not te:
            continue
        rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=10, n_jobs=-1, random_state=0)
        rf.fit(Xa[tr], np.array([t[i] for i in tr], float))
        pred[te] = rf.predict(Xa[te])
    return pred


def main(a):
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from variant_a import classify as cl
    from variant_a import slf_profiles as sp
    import compare as C
    prof = K.load_profiles(a.profiles)
    B, _ = K.load_exp(a.exp, prof, cl)
    # rohe Modellschichten je Profil (SNOWPACK direkt)
    raw = {}
    for f in sorted(glob.glob(a.exp)):
        for line in open(f, encoding="utf-8"):
            m = json.loads(line)
            pid = m["profile_id"]
            if pid in raw or pid not in B:
                continue
            ml = to_layers(sp, C.model_layers(m["model"])) if m.get("model") and m["model"].get("layers") else []
            hs = (m.get("model") or {}).get("hs")
            mp = sp.Profile(pid="m", t=None, lat=0, lon=0, hs=hs)
            mp.layers = ml
            try:
                mc, mpw = sp.observed(mp)
            except Exception:
                mc, mpw = None, None
            raw[pid] = {"cls": mc, "pw": mpw, "hard": (ml[-1].hardness if ml else None), "crust5": crust5(ml) if ml else None,
                        "hs": hs, "run_elev": m.get("run_elev")}
    ids = sorted(i for i in B if B[i]["ski6"])
    n = len(ids)
    P = [prof[i] for i in ids]
    y = [B[i]["y"] for i in ids]
    seas = [B[i]["seas"] for i in ids]
    days = [B[i]["day"] for i in ids]
    S = K.X(B, ids, "S")
    W = K.X(B, ids, "W")
    L = ["# Kritische Prüfung: Modell, Labels, Auswahl, Mass", "",
         f"{n} SLF-Profile, Winter " + ", ".join(f"{w}: {c}" for w, c in sorted(Counter(seas).items()))
         + ". Jeder Winter einmal Test. Basis: RF auf SNOWPACK mit Entscheidungsgewichten wie die App.", ""]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def save():
        (out / "kritik.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    rf, rfw, Pr, _ = K.loo(S, y, seas, weights=True)
    rfW, _, _, _ = K.loo(W, y, seas)
    app = [B[i]["app"] for i in ids]
    hit = {"rfw": [int(rfw[k] == y[k]) for k in range(n)], "rf": [int(rf[k] == y[k]) for k in range(n)]}
    L += [f"Basis über alles: Treffer {pct(acc(y, rfw, range(n)))} %, balanciert ohne none {pct(bal(y, rfw, range(n)))} % "
          f"(RF ohne Gewichte {pct(acc(y, rf, range(n)))} %).", ""]
    grp = {"Exposition": [aspect_group(p) for p in P], "Höhe (Profil)": [elev_group(p.get("elev")) for p in P],
           "Monat": [{12: "Dez", 1: "Jan", 2: "Feb", 3: "Mär", 4: "Apr"}.get(int(p["t"][5:7]), "andere") for p in P]}

    def section(name, fn):
        try:
            fn()
        except Exception:
            L.extend([f"**{name}: Fehler**", "", "```", traceback.format_exc()[-1500:], "```", ""])
            print(traceback.format_exc(), file=sys.stderr)
        save()

    # ── A + H ──
    def part_a():
        L.extend(["## A + H. Auswahl der Profile, Heuristik gegen SNOWPACK je Gruppe", "",
                  "Spalten: Treffer % je Verfahren; Kruste/Nass: Erkennung beobachteter Krusten / nasser Oberflächen "
                  "durch RF+Gewichte.", ""])
        for gname, g in grp.items():
            L.extend([f"**{gname}**", "", "| Gruppe | n | Anteil | RF+Gewichte | RF ohne | RF nur Wetter | App-Regeln | balanc. RF+G | Kruste | Nass |",
                      "|---|---|---|---|---|---|---|---|---|---|"])
            for v in sorted(set(g), key=lambda v: (v == "?", v)):
                idx = [k for k in range(n) if g[k] == v]
                if len(idx) < 20:
                    continue
                rc, nc = recall(y, rfw, idx, "crust")
                rw, nw = recall(y, rfw, idx, "wet")
                L.append(f"| {v} | {len(idx)} | {100 * len(idx) / n:.0f} % | {pct(acc(y, rfw, idx))} | {pct(acc(y, rf, idx))} | "
                         f"{pct(acc(y, rfW, idx))} | {pct(acc(y, app, idx))} | {pct(bal(y, rfw, idx))} | {pct(rc)} (n {nc}) | {pct(rw)} (n {nw}) |")
            L.append("")
        # Training nur auf Hängen (>= 10°), Test auf Hängen
        slope = [k for k in range(n) if grp["Exposition"][k] != "flach"]
        ys = [y[k] for k in slope]
        ss = [seas[k] for k in slope]
        pr_s, _, _, _ = K.loo(S[slope], ys, ss)
        hs_ = [int(pr_s[j] == ys[j]) for j in range(len(slope))]
        base_s = [hit["rf"][k] for k in slope]
        ds = [days[k] for k in slope]
        lo, hi = MW.boot(ds, lambda jj: 100 * (np.mean([hs_[j] for j in jj]) - np.mean([base_s[j] for j in jj])), n=400)
        sud = [j for j, k in enumerate(slope) if grp["Exposition"][k] == "Süd"]
        L.extend([f"**Training nur auf Hängen** ({len(slope)} Profile, Test auf Hängen): Treffer {pct(np.mean(hs_))} % gegen "
                  f"{pct(np.mean(base_s))} % mit allen Profilen im Training, Δ {100 * (np.mean(hs_) - np.mean(base_s)):+.1f} "
                  f"[{lo:+.1f}, {hi:+.1f}]; davon Süd ({len(sud)}): {pct(np.mean([hs_[j] for j in sud]))} % gegen "
                  f"{pct(np.mean([base_s[j] for j in sud]))} %.", ""])
        fl = [k for k in range(n) if grp["Exposition"][k] == "flach"]
        L.append(f"_Folgerung: liegt die Trefferquote an Hängen (Süd) deutlich unter der Gesamtzahl, misst die heutige Zahl "
                 f"vor allem Versuchsfelder ({100 * len(fl) / n:.0f} % flach). Hilft Training nur auf Hängen, sollte die App "
                 f"so trainiert werden. Ist «nur Wetter» in einer Gruppe besser als SNOWPACK, dort Regeln/Wetter stärker gewichten._")
        L.append("")

    # ── B ──
    def part_b():
        dz = []
        for k, i in enumerate(ids):
            ze, re_ = P[k].get("elev"), raw.get(i, {}).get("run_elev") or B[i].get("elev")
            dz.append(None if ze is None or re_ is None else float(ze) - float(re_))
        L.extend(["## B. Höhenraster: Abstand Profilhöhe − Modellhang", "",
                  "| |Δz| | n | Treffer RF+G | balanc. | Kruste | Nass | HS-Fehler Mittel cm |", "|---|---|---|---|---|---|---|"])
        bins = [(0, 100), (100, 200), (200, 300), (300, 9999)]
        for lo_, hi_ in bins:
            idx = [k for k in range(n) if dz[k] is not None and lo_ <= abs(dz[k]) < hi_]
            if len(idx) < 20:
                continue
            rc, nc = recall(y, rfw, idx, "crust")
            rw, nw = recall(y, rfw, idx, "wet")
            e = [B[ids[k]]["hs_mod"] - B[ids[k]]["hs_obs"] for k in idx
                 if B[ids[k]]["hs_mod"] is not None and isinstance(B[ids[k]]["hs_obs"], (int, float))]
            L.append(f"| {lo_}–{hi_ if hi_ < 9999 else '…'} m | {len(idx)} | {pct(acc(y, rfw, idx))} | {pct(bal(y, rfw, idx))} | "
                     f"{pct(rc)} (n {nc}) | {pct(rw)} (n {nw}) | {np.mean(e):+.1f} |" if e else "")
        # vorzeichenbehaftet: Profil höher/tiefer als Modellhang
        for nm, cond in (("Profil > 150 m höher", lambda d: d > 150), ("Profil > 150 m tiefer", lambda d: d < -150)):
            idx = [k for k in range(n) if dz[k] is not None and cond(dz[k])]
            if idx:
                L.append(f"\n{nm}: n {len(idx)}, Treffer {pct(acc(y, rfw, idx))} %, Nass erkannt {pct(recall(y, rfw, idx, 'wet')[0])} %")
        SZ = np.hstack([S, np.array([[d if d is not None else np.nan] for d in dz], float)])
        rz, _, _, _ = K.loo(np.nan_to_num(SZ, nan=-999.0), y, seas)
        hz = [int(rz[k] == y[k]) for k in range(n)]
        far = [k for k in range(n) if dz[k] is not None and abs(dz[k]) >= 150]
        L.extend(["", f"RF mit Δz als Merkmal gegen RF ohne: alle {delta_ci(days, range(n), hz, hit['rf'])}; "
                      f"|Δz| >= 150 m ({len(far)}): {delta_ci(days, far, hz, hit['rf'])}", "",
                  "_Folgerung: fällt die Trefferquote mit |Δz| oder hilft Δz als Merkmal, lohnen feinere Höhenstufen bzw. "
                  "Interpolation zwischen zwei Stufen (in der Karte fast gratis)._", ""])

    # ── C ──
    def part_c():
        L.extend(["## C. Label-Regel: Varianten", "",
                  "Beobachter: zwei Profile am selben Tag, <= 5 km, <= 200 m, gleiche Expositionsgruppe. Zufall: zufällige "
                  "Profile desselben Tages. Anteil: RF-Treffer / Beobachter-Übereinstimmung.", "",
                  "| Variante | Klassen (Anteile) | Beobachter | Zufall | RF-Treffer | RF balanc. | Anteil an Obergrenze |",
                  "|---|---|---|---|---|---|---|"])
        allp = [i for i in prof if prof[i].get("t") and prof[i].get("lat") is not None and prof[i].get("lon") is not None]
        pp = pairs(allp, prof)
        rng = np.random.default_rng(0)
        byday = defaultdict(list)
        for i in allp:
            byday[prof[i]["t"][:10]].append(i)
        rnd = []
        for d, A in byday.items():
            if len(A) >= 2:
                for _ in range(min(20, len(A))):
                    i, j = rng.choice(len(A), 2, replace=False)
                    rnd.append((A[i], A[j]))
        for name, kw in VARIANTS:
            lab = {}
            for i in allp:
                lay = to_layers(sp, prof[i].get("layers"))
                try:
                    lab[i] = observed_v(sp, lay, prof[i].get("hs"), **kw)[0] if (lay or prof[i].get("hs") is not None) else None
                except Exception:
                    lab[i] = None
            ag = [lab[i] == lab[j] for i, j in pp if lab.get(i) and lab.get(j)]
            ch = [lab[i] == lab[j] for i, j in rnd if lab.get(i) and lab.get(j)]
            yv = [lab.get(i) for i in ids]
            ok = [k for k in range(n) if yv[k] in CL]
            pv, _, _, _ = K.loo(S[ok], [yv[k] for k in ok], [seas[k] for k in ok])
            yo = [yv[k] for k in ok]
            ac = np.mean([pv[j] == yo[j] for j in range(len(ok))])
            ba = bal(yo, pv, range(len(ok)))
            dist = Counter(yo)
            ds = ", ".join(f"{c} {100 * dist[c] / len(ok):.0f}" for c in CL if dist[c])
            L.append(f"| {name} | {ds} | {pct(np.mean(ag)) if ag else '–'} (n {len(ag)}) | {pct(np.mean(ch)) if ch else '–'} | "
                     f"{pct(ac)} | {pct(ba)} | {ac / np.mean(ag):.2f} |" if ag else f"| {name} | {ds} | – | – | {pct(ac)} | {pct(ba)} | – |")
            save()
        L.extend(["", "_Folgerung: steigt die Beobachter-Übereinstimmung mit einer Variante deutlich (und deutlicher als der "
                      "Zufall), ist die heutige Regel eine Rauschquelle -- dann diese Variante für App und Training übernehmen. "
                      "Bleibt der Anteil an der Obergrenze gleich, ist das Modell nicht der Engpass._", ""])

    # ── D + F ──
    def part_d():
        obs = {"pw": [], "hard": [], "crust5": [], "hs": []}
        for p in P:
            lay = to_layers(sp, p.get("layers"))
            o = observed_v(sp, lay, p.get("hs")) if lay else (None, None)
            obs["pw"].append(o[1] if lay else None)
            obs["hard"].append(lay[-1].hardness if lay else None)
            obs["crust5"].append(crust5(lay) if lay else None)
            obs["hs"].append(p.get("hs"))
        rawv = {k: [raw.get(i, {}).get(k) for i in ids] for k in ("pw", "hard", "crust5", "hs")}
        L.extend(["## D. Stetige Grössen statt Klassen", "",
                  "| Grösse | n | SNOWPACK direkt | RF | zwei Beobachter | Mass |", "|---|---|---|---|---|---|"])
        pp = pairs(ids, {i: prof[i] for i in ids})
        pos = {i: k for k, i in enumerate(ids)}
        res = {}
        for key, nm, metric in (("pw", "lockerer Schnee oben (cm)", "mae5"), ("hard", "Härte oberste Schicht (1–6)", "mae1"),
                                ("crust5", "Kruste in den obersten 5 cm", "acc"), ("hs", "Schneehöhe (cm)", "mae")):
            t = obs[key]
            ok = [t[k] is not None for k in range(n)]
            pr = loo_reg(S, [v if v is not None else 0.0 for v in t], seas, ok)
            res[key] = pr
            idx = [k for k in range(n) if ok[k] and pr[k] == pr[k] and rawv[key][k] is not None]
            if not idx:
                continue
            tt = np.array([t[k] for k in idx], float)
            rv = np.array([rawv[key][k] for k in idx], float)
            pv = np.array([pr[k] for k in idx], float)
            op = [(t[pos[i]], t[pos[j]]) for i, j in pp if t[pos[i]] is not None and t[pos[j]] is not None]
            oa, ob = np.array([x for x, _ in op], float), np.array([x for _, x in op], float)
            if metric == "acc":
                f = lambda u, v: f"{100 * np.mean((u >= 0.5) == (v >= 0.5)):.0f} % gleich"
                mtxt = "Anteil gleich (ja/nein)"
            elif metric == "mae1":
                f = lambda u, v: f"MAE {np.mean(np.abs(u - v)):.2f}, ±1: {100 * np.mean(np.abs(u - v) <= 1):.0f} %"
                mtxt = "mittlerer Fehler, Anteil ±1 Stufe"
            elif metric == "mae5":
                f = lambda u, v: f"MAE {np.mean(np.abs(u - v)):.1f}, ±5 cm: {100 * np.mean(np.abs(u - v) <= 5):.0f} %"
                mtxt = "mittlerer Fehler, Anteil ±5 cm"
            else:
                f = lambda u, v: f"MAE {np.mean(np.abs(u - v)):.1f}"
                mtxt = "mittlerer Fehler"
            L.append(f"| {nm} | {len(idx)} | {f(rv, tt)} | {f(pv, tt)} | {f(oa, ob) if len(op) else '–'} (n {len(op)}) | {mtxt} |")
            save()
        L.extend(["", "_Folgerung: liegt das Modell bei einer stetigen Grösse nahe an zwei Beobachtern (anders als bei der "
                      "Klasse: Treffer vs. 56 %), sollte die App diese Grösse zeigen und die Klasse nur daraus ableiten._", ""])
        # ── F ──
        L.extend(["## F. Relativ statt absolut", "",
                  "Paare am selben Tag, <= 30 km, beliebige Lage, deren Beobachtung sich klar unterscheidet. Ordnet das Modell "
                  "die beiden richtig?", "", "| Frage | Paare | SNOWPACK direkt | RF |", "|---|---|---|---|"])
        pr30 = pairs(ids, {i: prof[i] for i in ids}, max_km=30, max_dz=9999, similar=False)
        for key, nm, thr in (("pw", "mehr lockerer Schnee (Unterschied >= 5 cm)", 5.0),
                             ("hard", "härtere Oberfläche (Unterschied >= 1 Stufe)", 1.0),
                             ("hs", "mehr Schnee (Unterschied >= 30 cm)", 30.0)):
            t, pr, rv = obs[key], res.get(key), rawv[key]
            q = []
            for i, j in pr30:
                a_, b_ = pos[i], pos[j]
                if t[a_] is None or t[b_] is None or abs(t[a_] - t[b_]) < thr:
                    continue
                s_obs = np.sign(t[a_] - t[b_])
                q.append((s_obs, None if rv[a_] is None or rv[b_] is None else np.sign(rv[a_] - rv[b_]),
                          None if pr is None or pr[a_] != pr[a_] else np.sign(pr[a_] - pr[b_])))
            if not q:
                continue
            sc = lambda m, o: 0.5 if m == 0 else float(m == o)       # Gleichstand zählt halb
            r1 = [sc(x[1], x[0]) for x in q if x[1] is not None]
            r2 = [sc(x[2], x[0]) for x in q if x[2] is not None]
            L.append(f"| {nm} | {len(q)} | {pct(np.mean(r1)) if r1 else '–'} % | {pct(np.mean(r2)) if r2 else '–'} % |")
        # Klassen-Ebene: welches von zwei Profilen hat Pulver
        q = []
        for i, j in pr30:
            a_, b_ = pos[i], pos[j]
            if (y[a_] == "powder") != (y[b_] == "powder"):
                pa, pb = Pr[a_, CL.index("powder")], Pr[b_, CL.index("powder")]
                q.append(0.5 if pa == pb else float((y[a_] == "powder") == (pa > pb)))
        if q:
            L.append(f"| welches von zwei hat Pulver (Klasse) | {len(q)} | – | {pct(np.mean(q))} % |")
        L.extend(["", "_Gleichstand im Modell zählt halb; Zufall wäre 50 %. Folgerung: ist die Rangfolge deutlich besser als die absolute Klasse, kann die App "
                      "«besser/schlechter als dort» oder eine Rangliste der Hänge zeigen, mit mehr Verlass als die Klasse._", ""])

    # ── E ──
    def part_e():
        L.extend(["## E. Mass nach Ski-Relevanz", "",
                  "Kosten: gleich 0; Pulver↔kantig 0.25; Kruste↔hart 0.5; nass↔Kruste 0.75; dünn↔kein 0.25; dünn↔Kruste/hart 0.5; "
                  "sonst 1. «Ski-richtig»: Kosten <= 0.25.", "",
                  "| Verfahren | Treffer | Ski-richtig | mittlere Kosten |", "|---|---|---|---|"])
        for nm, p in (("RF + Gewichte (App)", rfw), ("RF ohne Gewichte", rf), ("RF nur Wetter", rfW), ("App-Regeln", app)):
            c = [cost(y[k], p[k]) for k in range(n)]
            L.append(f"| {nm} | {pct(acc(y, p, range(n)))} % | {pct(np.mean([x <= 0.25 for x in c]))} % | {np.mean(c):.3f} |")
        cm = Counter((y[k], rfw[k]) for k in range(n) if y[k] != rfw[k])
        L.extend(["", "Häufigste Fehler (beobachtet → Karte): " + ", ".join(f"{a_}→{b_} {v}" for (a_, b_), v in cm.most_common(6)),
                  "", "_Folgerung: ist «Ski-richtig» deutlich höher als «Treffer», sind viele Fehler für Skifahrer harmlos; "
                      "die App sollte dieses Mass berichten und die harmlosen Klassen zusammenlegen oder als «ähnlich» zeigen._", ""])

    # ── G ──
    def part_g():
        hr = [local_hour(p.get("t")) for p in P]
        L.extend(["## G. Tageszeit des Profils (MEZ)", "", "| Uhrzeit | n | Treffer RF+G | Nass beob. | Nass erkannt | Kruste beob. | Kruste erkannt |",
                  "|---|---|---|---|---|---|---|"])
        for lo_, hi_ in ((0, 9), (9, 11), (11, 13), (13, 24)):
            idx = [k for k in range(n) if hr[k] is not None and lo_ <= hr[k] < hi_]
            if len(idx) < 20:
                continue
            rw, nw = recall(y, rfw, idx, "wet")
            rc, nc = recall(y, rfw, idx, "crust")
            L.append(f"| {lo_}–{hi_} h | {len(idx)} | {pct(acc(y, rfw, idx))} | {100 * nw / len(idx):.0f} % | {pct(rw)} | "
                     f"{100 * nc / len(idx):.0f} % | {pct(rc)} |")
        L.extend(["", "_Folgerung: steigt der Anteil nass/Sulz zum Nachmittag stark und erkennt das Modell ihn schlechter, "
                      "braucht die Karte eine Tageszeit (Vormittag/Nachmittag) statt eines Bildes pro Tag._", ""])

    for nm, fn in (("A", part_a), ("B", part_b), ("E", part_e), ("G", part_g), ("C", part_c), ("D", part_d)):
        print(f"Teil {nm} ...", flush=True)
        section(nm, fn)
    save()
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--profiles", nargs="+", required=True)
    ap.add_argument("--exp", required=True, help="Glob der Modell-Ausgaben des Basis-Experiments")
    ap.add_argument("--out", default="ml")
    main(ap.parse_args())
