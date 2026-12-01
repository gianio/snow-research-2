#!/usr/bin/env python3
"""Vergleich SLF-Profil <-> Modellprofil (Variant A), Schicht für Schicht.

Pro Profil:
  - HS: Fehler Modell - Beobachtung
  - Kornform: Ähnlichkeit auf relativer Höhe (0 = Boden, 1 = Oberfläche), 40 Stützstellen,
    Ähnlichkeit nach Klassengruppen (angelehnt an Lehning et al. 2001)
  - Handhärte: mittlerer Fehler in Stufen (1 F, 2 4F, 3 1F, 4 P, 5 K)
  - Dichte: wo gemessen (Schicht-rho), sonst mittlere Dichte
  - Korngrösse E: mittlerer Fehler (mm)
  - persistente Schwachschicht (FC/DH/SH) und Kruste (MF-cr/IF/harte MF): getroffen / verpasst / Fehlalarm
  - Oberflächenklasse: dieselbe Regel (slf_profiles.observed) auf Beobachtung UND Modell angewendet

Ausgabe: rows.csv (pro Profil, nur abgeleitete Zahlen) und report.md (Aggregate).

  python hindcast/compare.py --model-dir model --profiles data/profiles_2025.jsonl \
      --model data/model_2025_*.jsonl --out-dir data/report_2025
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

F1 = {1: "PP", 2: "DF", 3: "RG", 4: "FC", 5: "DH", 6: "SH", 7: "MF", 8: "IF", 9: "FCxr"}
PWL = {"FC", "DH", "SH"}
_SIM = {("PP", "DF"): .8, ("DF", "RG"): .5, ("RG", "FCxr"): .5, ("FC", "FCxr"): .8, ("FC", "DH"): .8,
        ("FCxr", "DH"): .5, ("FC", "RG"): .2, ("MF", "IF"): .5, ("MF", "RG"): .2, ("SH", "FC"): .5,
        ("SH", "DH"): .5, ("PP", "SH"): .2}
NZ = 40
TOP_CM = 50          # oberste Schicht, absolut ab Oberfläche (Oberfläche = 0)
TOP_DZ = 2
CODE = {"PP": "a", "DF": "b", "RG": "c", "FC": "d", "DH": "e", "SH": "f", "MF": "g", "IF": "h", "FCxr": "i"}
DECODE = {v: k for k, v in CODE.items()}
FORMS = ["PP", "DF", "RG", "FC", "FCxr", "DH", "SH", "MF", "IF"]


def sim(a, b):
    if a is None or b is None:
        return None
    if a == b:
        return 1.0
    return _SIM.get((a, b), _SIM.get((b, a), 0.0))


def model_layers(m):
    """Modell-Schichten in dieselbe Form wie die beobachteten (unten -> oben)."""
    out = []
    for L in m["layers"]:
        g = L.get("grain")
        f1 = F1.get(g // 100) if g else None
        f2 = F1.get((g // 10) % 10) if g else None
        crust = bool(g) and g // 100 == 7 and g % 10 == 2          # 772 = MFcr
        hd = abs(L["hardness"]) if L.get("hardness") is not None else None
        lw = L.get("lw")
        wet = None if lw is None else (1 if lw < 0.5 else 2 if lw < 3 else 3 if lw < 8 else 4)
        out.append({"bottom": L["bottom"], "top": L["top"], "form": f1, "form2": f2 if f2 != f1 else None,
                    "crust": crust, "hardness": hd, "wet": wet, "e_mm": L.get("rg_mm") and 2 * L["rg_mm"],
                    "rho": L.get("density")})
    return out


def at(layers, hs, z):
    """Schicht auf relativer Höhe z (0..1)."""
    if not layers or not hs:
        return None
    h = z * hs
    for L in layers:
        if L["bottom"] <= h <= L["top"]:
            return L
    return layers[-1] if h > layers[-1]["top"] else layers[0]


def at_depth(layers, hs, d):
    """Schicht d cm unter der Oberfläche (None, wenn tiefer als HS)."""
    if not layers or not hs or d > hs:
        return None
    return at(layers, hs, (hs - d) / hs)


def _c(L):
    return CODE.get(L["form"], "-") if L else "-"


DTW_DZ = 3.0         # cm zwischen Stützstellen für die Schicht-Ausrichtung


def _seq(layers, hs, dz=DTW_DZ):
    """Stützstellen von der Oberfläche zum Boden: (Kornform, Härte)."""
    out, d = [], dz / 2
    while d < hs:
        L = at_depth(layers, hs, d)
        out.append((L["form"], L.get("hardness")) if L else (None, None))
        d += dz
    return out


def dtw_align(obs, mod):
    """Dynamic Time Warping zwischen zwei Schichtfolgen (Oberfläche -> Boden).

    Kosten je Paar: 1 - Kornform-Ähnlichkeit + 0.1 x Härteunterschied (Stufen); ein
    Korridor (Sakoe-Chiba) verhindert, dass eine Schicht über das halbe Profil gezogen wird.
    Oberfläche und Boden werden immer einander zugeordnet. Rückgabe: Pfad [(i, j), ...]."""
    import numpy as np
    n, m = len(obs), len(mod)
    if not n or not m:
        return []
    c = np.empty((n, m))
    for i, (fo, ho) in enumerate(obs):
        for j, (fm, hm) in enumerate(mod):
            s_ = sim(fo, fm)
            c[i, j] = (1.0 - (s_ if s_ is not None else 0.0)) + \
                (0.1 * abs(ho - hm) if ho is not None and hm is not None else 0.0)
    w = max(4, int(0.3 * max(n, m)) + abs(n - m))
    ii, jj = np.indices((n, m))
    c[np.abs(ii * (m - 1) / max(1, n - 1) - jj) > w] += 10.0
    D = np.empty((n, m))
    D[0] = np.cumsum(c[0])
    for i in range(1, n):
        t = np.minimum(D[i - 1], np.concatenate(([np.inf], D[i - 1][:-1])))
        C = np.cumsum(c[i])
        D[i] = C + np.minimum.accumulate(t - (C - c[i]))
    i, j, path = n - 1, m - 1, [(n - 1, m - 1)]
    while i or j:
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            k = int(np.argmin((D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])))
            i, j = (i - 1, j - 1) if k == 0 else (i - 1, j) if k == 1 else (i, j - 1)
        path.append((i, j))
    return path[::-1]


def has(layers, hs, pred):
    """relative Höhen (Mitte) der Schichten, die pred erfüllen."""
    return [((L["bottom"] + L["top"]) / 2) / hs for L in layers if hs and pred(L)]


is_pwl = lambda L: L["form"] in PWL and not L.get("crust")
is_crust = lambda L: L.get("crust") or L["form"] == "IF" or (L["form"] == "MF" and (L.get("hardness") or 0) >= 3)


def detect(obs_z, mod_z, tol=0.15):
    if obs_z:
        return "hit" if any(abs(o - m) <= tol for o in obs_z for m in mod_z) else "miss"
    return "false_alarm" if mod_z else "correct_neg"


def compare_one(sp, p, m):
    ol = sorted(p["layers"], key=lambda L: L["bottom"])
    ml = model_layers(m["model"])
    ohs, mhs = p.get("hs") or (ol[-1]["top"] if ol else None), m["model"]["hs"]
    y, mo = int(p["t"][:4]), int(p["t"][5:7])
    sy = y if mo >= 9 else y - 1
    row = {"profile_id": p["id"], "experiment": m.get("experiment") or "baseline", "season": f"{sy}/{(sy + 1) % 100:02d}", "t": p["t"], "month": p["t"][:7], "elev": p.get("elev"),
           "aspect": p.get("aspect"), "slope": p.get("slope"), "kind": p.get("kind"),
           "scaled": p.get("scaled"), "run": m["run"], "wp": m["wp"], "tile": m["tile"],
           "forcing": m.get("forcing"), "obs_hs": ohs, "mod_hs": mhs,
           "hs_err": None if ohs is None else round(mhs - ohs, 1)}
    sims, hds, es, rhos = [], [], [], []
    gp, tp, tsims, thds = [], [], [], []
    if ol and ml and ohs and mhs:
        for d in range(1, TOP_CM, TOP_DZ):                 # oberste 30 cm, absolute Tiefe
            o, q = at_depth(ol, ohs, d), at_depth(ml, mhs, d)
            tp.append(_c(o) + _c(q))
            if o and q:
                s_ = sim(o["form"], q["form"])
                if s_ is not None:
                    tsims.append(s_)
                if o.get("hardness") is not None and q.get("hardness") is not None:
                    thds.append(q["hardness"] - o["hardness"])
        for k in range(NZ):
            z = (k + 0.5) / NZ
            o, q = at(ol, ohs, z), at(ml, mhs, z)
            gp.append(_c(o) + _c(q))
            s = sim(o["form"], q["form"])
            if s is not None and o.get("form2"):
                s = max(s, 0.75 * (sim(o["form2"], q["form"]) or 0))
            if s is not None:
                sims.append(s)
            if o.get("hardness") is not None and q.get("hardness") is not None:
                hds.append(q["hardness"] - o["hardness"])
            if o.get("e_mm") is not None and q.get("e_mm") is not None:
                es.append(q["e_mm"] - o["e_mm"])
        for L in ol:                                     # gemessene Schichtdichten
            if L.get("rho"):
                q = at(ml, mhs, ((L["bottom"] + L["top"]) / 2) / ohs)
                if q and q.get("rho"):
                    rhos.append(q["rho"] - L["rho"])
    # ganzes Profil mit Schicht-Ausrichtung (DTW), Oberfläche und Boden fest
    dp, dsims, dhds = [], [], []
    if ol and ml and ohs and mhs:
        so, sm = _seq(ol, ohs), _seq(ml, mhs)
        path = dtw_align(so, sm)
        for i, j in path:
            (fo, ho), (fm, hm) = so[i], sm[j]
            s_ = sim(fo, fm)
            if s_ is not None:
                dsims.append(s_)
            if ho is not None and hm is not None:
                dhds.append(hm - ho)
        for k in range(NZ):                                  # 40 Paare gleichmässig über den Pfad
            if path:
                i, j = path[int((k + 0.5) * len(path) / NZ)]
                dp.append(CODE.get(so[i][0], "-") + CODE.get(sm[j][0], "-"))
    row["dtw_grain_sim"] = round(sum(dsims) / len(dsims), 3) if dsims else None
    row["dtw_hard_mae"] = round(sum(map(abs, dhds)) / len(dhds), 2) if dhds else None
    row["dpairs"] = "".join(dp)
    row["grain_sim"] = round(sum(sims) / len(sims), 3) if sims else None
    row["top_grain_sim"] = round(sum(tsims) / len(tsims), 3) if tsims else None
    row["top_hard_bias"] = round(sum(thds) / len(thds), 2) if thds else None
    row["gpairs"] = "".join(gp)          # 40 x (beob, Modell) auf relativer Höhe, unten -> oben
    row["tpairs"] = "".join(tp)          # 15 x (beob, Modell) ab Oberfläche 1, 3, ... 29 cm
    row["hard_bias"] = round(sum(hds) / len(hds), 2) if hds else None
    row["hard_mae"] = round(sum(map(abs, hds)) / len(hds), 2) if hds else None
    row["e_bias_mm"] = round(sum(es) / len(es), 2) if es else None
    row["rho_layer_bias"] = round(sum(rhos) / len(rhos), 1) if rhos else None
    if p.get("mean_density") and mhs:
        mrho = sum((L["top"] - L["bottom"]) * (L["rho"] or 0) for L in ml) / mhs
        row["rho_mean_bias"] = round(mrho - p["mean_density"], 1)
    else:
        row["rho_mean_bias"] = None
    row["pwl"] = detect(has(ol, ohs, is_pwl), has(ml, mhs, is_pwl)) if ol and ohs and mhs else None
    row["crust"] = detect(has(ol, ohs, is_crust), has(ml, mhs, is_crust)) if ol and ohs and mhs else None
    # Oberfläche: dieselbe Regel auf beiden Seiten
    row["obs_surface"] = p.get("surface")
    mp = sp.Profile(pid="m", t=None, lat=0, lon=0, hs=mhs)
    mp.layers = [sp.Layer(L["bottom"], L["top"], L["form"], L["form2"], L["crust"], L["hardness"], L["wet"])
                 for L in ml]
    row["mod_surface"] = sp.observed(mp)[0] if mhs is not None else None
    return row


def _band(e):
    return int((e or 0) // 500 * 500)


def add_baseline(rows):
    """Klimatologie als Messlatte: häufigste beobachtete Kornform je (Monat, 500-m-Band,
    Stützstelle), aus allen Profilen (je Profil einmal). Ein Modell, das nicht besser ist
    als diese Tabelle, weiss über die Kornform nichts, was man nicht schon im Voraus wüsste."""
    seen, clim_g, clim_t = set(), defaultdict(Counter), defaultdict(Counter)
    for r in rows:
        if r["profile_id"] in seen:
            continue
        seen.add(r["profile_id"])
        key = (r["month"][5:7], _band(r["elev"]))
        for k in range(0, len(r["gpairs"]), 2):
            if r["gpairs"][k] != "-":
                clim_g[key + (k // 2,)][r["gpairs"][k]] += 1
        for k in range(0, len(r["tpairs"]), 2):
            if r["tpairs"][k] != "-":
                clim_t[key + (k // 2,)][r["tpairs"][k]] += 1

    def score(pairs, clim, key):
        v = []
        for k in range(0, len(pairs), 2):
            o = pairs[k]
            c = clim.get(key + (k // 2,))
            if o != "-" and c:
                v.append(sim(DECODE[o], DECODE[c.most_common(1)[0][0]]) or 0.0)
        return round(sum(v) / len(v), 3) if v else None

    for r in rows:
        key = (r["month"][5:7], _band(r["elev"]))
        r["grain_sim_base"] = score(r["gpairs"], clim_g, key)
        r["top_grain_sim_base"] = score(r["tpairs"], clim_t, key)


def confusion(rows, field="gpairs"):
    """{beob: {Modell: Anzahl}} über alle Stützstellen."""
    c = defaultdict(Counter)
    for r in rows:
        x = r.get(field) or ""
        for k in range(0, len(x), 2):
            if x[k] != "-" and x[k + 1] != "-":
                c[DECODE[x[k]]][DECODE[x[k + 1]]] += 1
    return c


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return (sum(xs) / len(xs)) if xs else None


def _fmt(v, d=1):
    return "–" if v is None else f"{v:.{d}f}"


def report(rows, out: Path, title):
    L = [f"# {title}", "",
         f"{len(rows)} Profile verglichen. Quelle der Beobachtungen: SLF-Beobachterprofile (WSL-SLF).", ""]

    def block(name, key):
        g = defaultdict(list)
        for r in rows:
            g[key(r)].append(r)
        L.append(f"## nach {name}")
        L.append("")
        L.append("| Gruppe | n | HS-Bias cm | HS-MAE cm | Kornform (Schicht-Ausrichtung) | Kornform rel. Höhe | Klimatologie | oberste 50 cm | Klimatol. 50 cm | "
                 "Härte-Bias Stufen | Härte-MAE | Härte-Bias 50 cm | E-Bias mm | ρ Schicht-Bias | ρ mittel-Bias | Oberfläche Treffer |")
        L.append("|---" * 16 + "|")
        for k in sorted(g, key=lambda x: str(x)):
            rs = g[k]
            hs = [r["hs_err"] for r in rs if r["hs_err"] is not None]
            surf = [r for r in rs if r["obs_surface"] and r["mod_surface"]]
            L.append(f"| {k} | {len(rs)} | {_fmt(_mean(hs))} | {_fmt(_mean([abs(x) for x in hs]))} | "
                     f"{_fmt(_mean([r['dtw_grain_sim'] for r in rs]), 2)} | "
                     f"{_fmt(_mean([r['grain_sim'] for r in rs]), 2)} | {_fmt(_mean([r['grain_sim_base'] for r in rs]), 2)} | "
                     f"{_fmt(_mean([r['top_grain_sim'] for r in rs]), 2)} | {_fmt(_mean([r['top_grain_sim_base'] for r in rs]), 2)} | "
                     f"{_fmt(_mean([r['hard_bias'] for r in rs]), 2)} | "
                     f"{_fmt(_mean([r['hard_mae'] for r in rs]), 2)} | {_fmt(_mean([r['top_hard_bias'] for r in rs]), 2)} | "
                     f"{_fmt(_mean([r['e_bias_mm'] for r in rs]), 2)} | "
                     f"{_fmt(_mean([r['rho_layer_bias'] for r in rs]), 0)} | {_fmt(_mean([r['rho_mean_bias'] for r in rs]), 0)} | "
                     f"{_fmt(100 * sum(r['obs_surface'] == r['mod_surface'] for r in surf) / len(surf), 0) + ' %' if surf else '–'} |")
        L.append("")

    exps = sorted({r["experiment"] for r in rows})
    by_exp = defaultdict(set)
    for r in rows:
        by_exp[r["experiment"]].add(r["profile_id"])
    common = set.intersection(*by_exp.values()) if by_exp else set()
    rows_all = rows
    rows = [r for r in rows_all if r["profile_id"] in common]
    L += [f"Fairer Vergleich: {len(common)} Profile, die in allen {len(exps)} Experimenten gerechnet wurden "
          f"(je Experiment insgesamt: " + ", ".join(f"{e} {len(by_exp[e])}" for e in exps) + ").", ""]
    block("Experiment (nur gemeinsame Profile)", lambda r: r["experiment"])
    block("Experiment und Winter (nur gemeinsame Profile)", lambda r: f"{r['experiment']} · {r['season']}")
    rows = rows_all
    L += ["Alle Profile je Experiment (Anzahl unterschiedlich, weil unterschiedlich viele SNOWPACK-Läufe gelingen):", ""]
    block("Experiment", lambda r: r["experiment"])
    for e in exps:
        for field, what in (("dpairs", "ganzes Profil, Schicht-Ausrichtung"), ("tpairs", "oberste 50 cm ab Oberfläche"),
                            ("gpairs", "ganzes Profil, relative Höhe (alt)")):
            c = confusion([r for r in rows if r["experiment"] == e and r["profile_id"] in common], field)
            L += [f"## Kornformen {e}: {what} (Zeilen beobachtet, Spalten Modell, % je Zeile; gemeinsame Profile)", "",
                  "| beob. \\ Modell | " + " | ".join(FORMS) + " | n |", "|---" * (len(FORMS) + 2) + "|"]
            for o in FORMS:
                n = sum(c[o].values())
                if n:
                    L.append(f"| {o} | " + " | ".join(f"{100 * c[o][m] / n:.0f}" for m in FORMS) + f" | {n} |")
            L.append("")
    rows = [r for r in rows_all if r["experiment"] == ("baseline" if "baseline" in exps else exps[0])]
    L += [f"_Die folgenden Abschnitte: Experiment {rows[0]['experiment'] if rows else '–'}._", ""]
    block("Winter", lambda r: r["season"])
    block("Monat", lambda r: r["month"])
    block("Höhe", lambda r: f"{int((r['elev'] or 0) // 500 * 500)}–{int((r['elev'] or 0) // 500 * 500 + 500)} m")
    block("Exposition", lambda r: "flach" if not r["slope"] or r["slope"] < 10 or r["aspect"] is None
          else ["N", "NO", "O", "SO", "S", "SW", "W", "NW"][int(((r["aspect"] + 22.5) % 360) // 45)])
    block("Subregion", lambda r: r["tile"])
    block("Antrieb", lambda r: r["forcing"])

    for name in ("pwl", "crust"):
        c = Counter(r[name] for r in rows if r[name])
        hit, miss, fa, cn = c["hit"], c["miss"], c["false_alarm"], c["correct_neg"]
        pod = hit / (hit + miss) if hit + miss else None
        far = fa / (fa + cn) if fa + cn else None
        L += [f"## {'Persistente Schwachschicht (FC/DH/SH)' if name == 'pwl' else 'Kruste (MF-cr/IF/harte MF)'}", "",
              f"getroffen {hit}, verpasst {miss}, Fehlalarm {fa}, korrekt keine {cn} — "
              f"Trefferquote {_fmt(pod and 100 * pod, 0)} %, Fehlalarmquote {_fmt(far and 100 * far, 0)} %", ""]

    cats = ["powder", "crust", "wet", "hard", "faceted", "thin", "none"]
    cm = Counter((r["obs_surface"], r["mod_surface"]) for r in rows if r["obs_surface"] and r["mod_surface"])
    L += ["## Oberflächenklasse (Zeilen: beobachtet, Spalten: Modell)", "",
          "| beob. \\ Modell | " + " | ".join(cats) + " |", "|---" * (len(cats) + 1) + "|"]
    for o in cats:
        L.append(f"| {o} | " + " | ".join(str(cm[(o, m)]) for m in cats) + " |")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")


def main(a):
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from variant_a import slf_profiles as sp
    profs = {}
    for f in sorted({x for pat in a.profiles for x in glob.glob(pat)}):
        for line in open(f, encoding="utf-8"):
            p = json.loads(line)
            profs[p["id"]] = p
    rows, seen = [], set()
    for f in sorted({x for pat in a.model for x in glob.glob(pat)}):
        for line in open(f, encoding="utf-8"):
            m = json.loads(line)
            p = profs.get(m["profile_id"])
            key = (m.get("experiment") or "baseline", m["profile_id"])
            if p and key not in seen:            # ältere Läufe: Profil an Subregionsgrenze doppelt
                seen.add(key)
                rows.append(compare_one(sp, p, m))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    add_baseline(rows)
    if rows:
        with open(out / "rows.csv", "w", newline="", encoding="utf-8") as fo:
            w = csv.DictWriter(fo, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    report(rows, out / "report.md", a.title)
    print(f"{len(rows)} Profile verglichen -> {out}/report.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--profiles", nargs="+", required=True, help="Profil-JSONL (Glob erlaubt)")
    ap.add_argument("--model", nargs="+", required=True, help="Ausgaben von run_model.py (Glob erlaubt)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--title", default="Variant A gegen SLF-Profile")
    main(ap.parse_args())
