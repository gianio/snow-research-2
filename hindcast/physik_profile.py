#!/usr/bin/env python3
"""Physik-Messbogen, Teil Profile und beobachtete Oberflächen: SNOWPACK direkt (ohne ML, ohne Klassen).

SLF-Profile (je Experiment, gleiche Profile):
  * nach Tiefe unter der Oberfläche (0–5, 5–10, 10–20, 20–50 cm): Härte, Dichte, Kornform-Gruppe, Temperatur
  * Temperaturgradient 0–20 cm, Nässe oben (nur Profile mit eingetragener Nässe)
  * Masse: Wasserwert (SWE), mittlere Dichte, Schneehöhe
  * Unterlage: Tiefe bis zur ersten harten Schicht (>= 1F) und deren Dicke
Beobachtete Oberflächen (Secrets SF1.., Kennungen sf_…): je Kategorie als Ja/Nein, mit einer festen
Physik-Übersetzung des Modellzustands (keine Klassen, kein ML):
  feucht = Wassergehalt oben > 0.3 %; Oberflächenreif = oberste Schicht SH; Neuschnee = oben PP/DF, <= 3 Tage,
  weich; kantig = oben FC/DH, weich; brüchig = harte Schicht (>= 1F oder Schmelzkruste) < 3 cm dick in den
  obersten 3 cm über weichem Schnee; tragfähig = oberste 3 cm >= 1F und nicht brüchig.
Bewertung der Verzerrung im Verhältnis zur Messunsicherheit. Nur Aggregate.

  python hindcast/physik_profile.py --model-dir model --profiles "data/profiles_*.jsonl" \
      --exp c_kt_p120="dl/out/model_c_kt_p120_*.jsonl" [--exp …] --out ml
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

F1 = {1: "PP", 2: "DF", 3: "RG", 4: "FC", 5: "DH", 6: "SH", 7: "MF", 8: "IF", 9: "FCxr"}
GROUP = {"PP": "neu", "PPgp": "neu", "DF": "neu", "RG": "rund", "FC": "kantig", "FCxr": "kantig", "DH": "kantig",
         "SH": "kantig", "MF": "schmelz", "MFcr": "schmelz", "IF": "schmelz"}
BINS = [(0, 5), (5, 10), (10, 20), (20, 50)]
UNC = {"hard": 1.0, "rho": 30.0, "temp": 0.5, "swe": 0.1, "hs": 3.0, "depth": 3.0}
SF_CATS = ["LOOSE_NEW_SNOW", "LOOSE_FACETS", "SURFACE_HOAR_SMALL", "SURFACE_HOAR_LARGE", "MOIST", "HARD", "BREAKABLE", "UNEVEN"]


def asp_group(p):
    sl, a = p.get("slope"), p.get("aspect")
    if isinstance(a, str):
        a = {"N": 0, "NE": 45, "NO": 45, "E": 90, "O": 90, "SE": 135, "SO": 135, "S": 180, "SW": 225, "W": 270, "NW": 315}.get(a.upper())
    if sl is None or sl < 10 or a is None:
        return "flach"
    a %= 360
    return "Nord" if (a >= 315 or a < 45) else "Süd" if 135 <= a < 225 else "Ost/West"


# ── Schichten vereinheitlichen: Liste (bottom, top, form, crust, hard, rho, temp, wet/lw, age) ──
def obs_layers(p):
    out = []
    for L in p.get("layers") or []:
        if L.get("top") is None or L.get("bottom") is None:
            continue
        out.append({"b": L["bottom"], "t": L["top"], "form": ("MFcr" if L.get("crust") else L.get("form")),
                    "hard": L.get("hardness"), "rho": L.get("rho"), "wet": L.get("wet"), "temp": None})
    return out


LCOLS = ("bottom", "top", "grain", "hardness", "density", "lw", "temp", "age_d")


def compact(m):
    """Modellzustand speicherschonend: Schichten als float32-Tabelle (NaN = fehlt)."""
    Ls = m.get("layers") or []
    a = np.array([[np.nan if L.get(k) is None else L[k] for k in LCOLS] for L in Ls], dtype=np.float32)
    return {"hs": m.get("hs"), "sh_mark": m.get("sh_mark"), "layers": a.reshape(-1, len(LCOLS))}


def _layer_dicts(a):
    if not isinstance(a, np.ndarray):
        return a or []
    out = []
    for r in a:
        d = {}
        for k, v in zip(LCOLS, r):
            if not np.isnan(v):
                d[k] = int(v) if k == "grain" else float(v)
        out.append(d)
    return out


def mod_layers(m):
    out = []
    for L in _layer_dicts(m.get("layers")):
        g = L.get("grain")
        f = F1.get(g // 100) if g else None
        if g and g // 100 == 7 and g % 10 == 2:
            f = "MFcr"
        hd = abs(L["hardness"]) if L.get("hardness") is not None else None
        out.append({"b": L["bottom"], "t": L["top"], "form": f, "hard": hd, "rho": L.get("density"),
                    "lw": L.get("lw"), "temp": L.get("temp"), "age": L.get("age_d")})
    return out


def at_depth(layers, hs, d):
    """Schicht in Tiefe d (cm) unter der Oberfläche."""
    z = hs - d
    for L in layers:
        if L["b"] <= z <= L["t"]:
            return L
    return None


def bin_vals(layers, hs, d0, d1, key):
    vals = []
    for d in np.arange(d0 + 0.5, d1, 1.0):
        L = at_depth(layers, hs, d)
        if L is not None and L.get(key) is not None:
            vals.append(L[key])
    return vals


def first_hard(layers, hs, maxd=50.0):
    """(Tiefe bis zur ersten Schicht >= 1F oder Kruste/Eis, deren Dicke) innerhalb maxd; None, None wenn keine."""
    for L in sorted(layers, key=lambda x: -x["t"]):
        depth = hs - L["t"]
        if depth > maxd:
            break
        if (L.get("hard") or 0) >= 3 or L.get("form") in ("MFcr", "IF"):
            return max(0.0, depth), L["t"] - L["b"]
    return None, None


def mod_surface_flags(m):
    """Feste Physik-Übersetzung des Modellzustands an der Oberfläche (Ja/Nein je SF-Kategorie)."""
    if "_flags" in m:
        return m["_flags"]
    hs = m.get("hs") or 0.0
    Ls = sorted(mod_layers(m), key=lambda x: -x["t"])
    if not Ls or hs <= 0:
        return {}
    top = Ls[0]
    f = {}
    f["MOIST"] = (top.get("lw") or 0) > 0.3
    # Reif auf der Oberfläche steht in SNOWPACK nicht als Schicht, sondern als Zusatzwert in 0513 (sh_mark)
    f["SURFACE_HOAR"] = top.get("form") == "SH" or (m.get("sh_mark") or 0) > 0
    soft = lambda L: (L.get("hard") or 0) < 3 and L.get("form") not in ("MFcr", "IF")
    top2 = [L for L in Ls if hs - L["t"] < 2]
    f["LOOSE_NEW_SNOW"] = bool(top2) and all(L.get("form") in ("PP", "DF") and soft(L) and (L.get("age") or 99) <= 3 for L in top2)
    # Dicken-gewichtet, unabhängig von der Element-Auflösung: ≥ 50 % der obersten 2 cm sind frischer lockerer Neuschnee
    ov = lambda L: max(0.0, min(L["t"], hs) - max(L["b"], hs - 2))
    tot = sum(ov(L) for L in top2)
    fresh = sum(ov(L) for L in top2 if L.get("form") in ("PP", "DF") and soft(L) and (L.get("age") or 99) <= 3)
    f["LOOSE_NEW_SNOW_T"] = tot > 0 and fresh / tot >= 0.5
    f["LOOSE_FACETS"] = top.get("form") in ("FC", "DH", "FCxr") and soft(top)
    hard3 = [L for L in Ls if hs - L["t"] < 3 and not soft(L)]
    br = False
    if hard3:
        hb = min(L["b"] for L in hard3)
        thick = max(L["t"] for L in hard3) - hb
        below = [L for L in Ls if L["t"] <= hb and hb - L["t"] < 10]
        br = thick < 3 and any(soft(L) for L in below)
    f["BREAKABLE"] = br
    f["HARD"] = bool(hard3) and not br
    return f


TEST_FROM, TEST_TO = "2025-08", "2026-07"   # Prüfwinter 2025/26


def mae_bias(pairs):
    d = np.array([m - o for o, m in pairs], float)
    if len(d) < 30:
        return None
    return {"n": len(d), "bias": float(d.mean()), "mae": float(np.abs(d).mean())}


def fmt(s, dec=1):
    return "–" if not s else f"{s['bias']:+.{dec}f} / {s['mae']:.{dec}f} (n {s['n']})"


def grade(s, unc):
    if not s:
        return "–"
    r = abs(s["bias"]) / unc
    return "**gross**" if r >= 2 else ("mittel" if r >= 1 else "klein")


def load_model(pat):
    """Je Ziel nur, was die Auswertung braucht: beobachtete Oberflächen (sf_/fp_) nur die Ja/Nein-Werte,
    SLF-Profile die Schichten als kompakte Tabelle. So passen viele Varianten in den Speicher."""
    out = {}
    for f in sorted(glob.glob(pat)):
        for line in open(f, encoding="utf-8"):
            m = json.loads(line)
            pid = m["profile_id"]
            if pid in out or not m.get("model"):
                continue
            mm = m["model"]
            out[pid] = {"_flags": mod_surface_flags(mm)} if pid.startswith(("sf_", "fp_")) else compact(mm)
    return out


def slf_part(prof, M, L, exps):
    ids = sorted(set.intersection(*[{i for i in M[e] if not i.startswith(("sf_", "fp_")) and i in prof} for e in exps]))
    L += ["## A. SLF-Profile (SNOWPACK direkt)", "", f"{len(ids)} Profile mit Modellwerten in allen Experimenten.", ""]
    res = defaultdict(dict)
    groups = {i: asp_group(prof[i]) for i in ids}
    for e in exps:
        P = defaultdict(list)
        for i in ids:
            p, m = prof[i], M[e][i]
            ho, hm = p.get("hs"), m.get("hs")
            if not ho or not hm:
                continue
            ol, ml = obs_layers(p), mod_layers(m)
            P["hs"].append((ho, hm))
            for d0, d1 in BINS:
                for key, kk in (("hard", "hard"), ("rho", "rho")):
                    vo, vm = bin_vals(ol, ho, d0, d1, kk), bin_vals(ml, hm, d0, d1, kk)
                    if vo and vm:
                        P[f"{key}_{d0}_{d1}"].append((float(np.mean(vo)), float(np.mean(vm))))
                fo = [GROUP.get(x) for x in bin_vals(ol, ho, d0, d1, "form") if GROUP.get(x)]
                fm = [GROUP.get(x) for x in bin_vals(ml, hm, d0, d1, "form") if GROUP.get(x)]
                if fo and fm:
                    P[f"grain_{d0}_{d1}"].append(Counter(fo).most_common(1)[0][0] == Counter(fm).most_common(1)[0][0])
            # Temperaturen: gemessen (Höhe über Boden cm, °C)
            temps = p.get("temps") or []
            if temps:
                def tm(depth):
                    Lm = at_depth(ml, hm, depth)
                    return Lm.get("temp") if Lm else None
                for dep, key in ((0, "temp_0"), (10, "temp_10"), (20, "temp_20"), (50, "temp_50")):
                    z = ho - dep
                    obs_t = [t for h, t in temps if abs(h - z) <= 2.5]
                    mt = tm(dep + 0.5 if dep == 0 else dep)
                    if obs_t and mt is not None:
                        P[key].append((float(np.mean(obs_t)), float(mt)))
                o0 = [t for h, t in temps if abs(h - ho) <= 2.5]
                o20 = [t for h, t in temps if abs(h - (ho - 20)) <= 2.5]
                m0, m20 = tm(0.5), tm(20)
                if o0 and o20 and m0 is not None and m20 is not None:
                    P["grad_0_20"].append(((np.mean(o0) - np.mean(o20)) / 0.2, (m0 - m20) / 0.2))
            # Nässe oben (nur wenn der Beobachter Nässe eingetragen hat)
            if any(x.get("wet") is not None for x in ol):
                wo = [x.get("wet") or 1 for x in ol if ho - x["t"] < 5]
                lw = [x.get("lw") or 0 for x in ml if hm - x["t"] < 5]
                if wo and lw:
                    P["wet_top"].append((max(wo) >= 2, max(lw) > 0.3))
            # Masse
            swe_m = sum((x.get("rho") or 0) * (x["t"] - x["b"]) / 100.0 for x in ml)
            if p.get("swe"):
                P["swe_rel"].append((1.0, swe_m / p["swe"] if p["swe"] > 0 else np.nan))
            if p.get("mean_density") and hm > 0:
                P["rho_mean"].append((p["mean_density"], swe_m / (hm / 100.0)))
            # Unterlage
            do, to = first_hard(ol, ho)
            dm, tm_ = first_hard(ml, hm)
            P["hard_found"].append((do is not None, dm is not None))
            if do is not None and dm is not None:
                P["hard_depth"].append((do, dm))
                P["hard_thick"].append((to, tm_))
            P["_grp"].append(groups[i])
        res[e] = P
    rows = [("H2 Masse", "Schneehöhe (cm)", "hs", UNC["hs"], 1),
            ("H2 Masse", "Wasserwert Modell / Profil (1 = gleich)", "swe_rel", UNC["swe"], 2),
            ("H3 Setzung", "mittlere Dichte (kg/m³)", "rho_mean", UNC["rho"], 0)]
    for d0, d1 in BINS:
        rows.append(("H3/H5 Mechanik", f"Härte {d0}–{d1} cm (Stufen)", f"hard_{d0}_{d1}", UNC["hard"], 2))
    for d0, d1 in BINS:
        rows.append(("H3 Dichte", f"Dichte {d0}–{d1} cm (kg/m³)", f"rho_{d0}_{d1}", UNC["rho"], 0))
    for dep in (0, 10, 20, 50):
        rows.append(("H1 Energie", f"Temperatur {dep} cm unter Oberfläche (°C)", f"temp_{dep}", UNC["temp"], 1))
    rows.append(("H1 Energie", "Gradient 0–20 cm (K/m)", "grad_0_20", 5.0, 1))
    rows += [("H4 Kruste", "Tiefe bis erste harte Schicht (cm)", "hard_depth", UNC["depth"], 1),
             ("H4 Kruste", "Dicke dieser Schicht (cm)", "hard_thick", UNC["depth"], 1)]
    L += ["| Kette | Kennzahl (Modell − Profil) | " + " | ".join(exps) + " | Bewertung (Basis) |",
          "|---|---|" + "---|" * len(exps) + "---|"]
    for ch, nm, key, unc, dec in rows:
        cells, base = [], None
        for e in exps:
            pr = res[e].get(key) or []
            s = mae_bias([(o, m) for o, m in pr if o is not None and m is not None and np.isfinite(m)])
            if key == "swe_rel" and s:
                s = {"n": s["n"], "bias": float(np.nanmedian([m for _, m in pr])) - 1.0,
                     "mae": float(np.nanmedian([abs(m - 1) for _, m in pr]))}
            base = s if e == exps[0] else base
            cells.append(fmt(s, dec))
        L.append(f"| {ch} | {nm} | " + " | ".join(cells) + f" | {grade(base, unc)} |")
    # Ja/Nein-Grössen und Kornform
    L += ["", "| Kette | Kennzahl | " + " | ".join(exps) + " |", "|---|---|" + "---|" * len(exps)]
    for d0, d1 in BINS:
        L.append(f"| Aufbau | Kornform-Gruppe gleich {d0}–{d1} cm | " + " | ".join(
            f"{100 * np.mean(res[e][f'grain_{d0}_{d1}']):.0f} %" if res[e].get(f"grain_{d0}_{d1}") else "–" for e in exps) + " |")
    for key, nm in (("wet_top", "nass oben (0–5 cm)"), ("hard_found", "harte Schicht in 50 cm vorhanden")):
        cells = []
        for e in exps:
            pr = res[e].get(key) or []
            if not pr:
                cells.append("–")
                continue
            o = np.array([a for a, _ in pr]); m = np.array([b for _, b in pr])
            cells.append(f"Treffer {100 * np.mean(o == m):.0f} %, Modell erkennt {100 * m[o].mean():.0f} % (n beob. ja {o.sum()}), "
                         f"Fehlalarm {100 * m[~o].mean():.0f} %")
        L.append(f"| H4 | {nm} | " + " | ".join(cells) + " |")
    # Aufteilung nach Lage (nur Basis)
    e = exps[0]
    L += ["", f"**Nach Lage ({e})**", "", "| Lage | n | Schneehöhe (cm) |", "|---|---|---|"]
    for g in ("flach", "Nord", "Ost/West", "Süd"):
        P = res[e]
        sel = lambda key: [v for v, gg in zip(P.get(key) or [], P["_grp"]) if gg == g] if len(P.get(key) or []) == len(P["_grp"]) else []
        hs = sel("hs")
        L.append(f"| {g} | {len(hs)} | {fmt(mae_bias(hs))} |")
    L.append("")


def sf_part(M, L, exps, sf):
    import surf_obs as SO
    lab = {}
    for r in sf:
        for side in ("north", "south", "flat"):
            if r[side]:
                lab[SO.point_id(r, side)] = (r[side], side, int(r["t"][5:7]), int(r["t"][11:13]))
    L += ["## B. Beobachtete Oberflächen (SNOWPACK direkt, feste Physik-Übersetzung)", ""]
    common = sorted(set.intersection(*[{i for i in M[e] if i in lab} for e in exps]))
    if len(exps) > 1:
        keys = ["LOOSE_NEW_SNOW", "LOOSE_NEW_SNOW_T", "LOOSE_FACETS", "SURFACE_HOAR", "MOIST", "HARD", "BREAKABLE"]
        fl = {e: {i: mod_surface_flags(M[e][i]) for i in common} for e in exps}
        L += [f"Vergleich aller Varianten auf denselben {len(common)} Zielen. Zellen: Treffer / Fehlalarm.", "",
              "| Kategorie | n beob. | " + " | ".join(exps) + " |", "|---|---|" + "---|" * len(exps)]
        for key in keys:
            ok = key[:-2] if key.endswith("_T") else key
            yes = [i for i in common if lab[i][0].startswith(ok)]
            no = [i for i in common if not lab[i][0].startswith(ok)]
            if not yes:
                continue
            L.append(f"| {key} | {len(yes)} | " + " | ".join(
                f"{100 * np.mean([fl[e][i].get(key, False) for i in yes]):.0f} % / "
                f"{100 * np.mean([fl[e][i].get(key, False) for i in no]) if no else float('nan'):.0f} %" for e in exps) + " |")
        for side in ("south", "north"):
            yes = [i for i in common if lab[i][0] == "MOIST" and lab[i][1] == side]
            if len(yes) >= 20:
                L.append(f"| MOIST {side} | {len(yes)} | " + " | ".join(
                    f"{100 * np.mean([fl[e][i].get('MOIST', False) for i in yes]):.0f} %" for e in exps) + " |")
        L += ["", "_LOOSE_NEW_SNOW_T: gleiche Regel, aber dicken-gewichtet (≥ 50 % der obersten 2 cm), damit feinere Elemente das Ergebnis nicht verschieben._"]
        L.append("")
    for e in exps[:1] if len(exps) > 1 else exps:
        ids = common
        L += [f"**{e}**: {len(ids)} Ziele mit Modellwerten.", ""]
        if not ids:
            continue
        flags = {i: mod_surface_flags(M[e][i]) for i in ids}
        L += ["| beobachtet | n | Modell zeigt es (Treffer) | Modell zeigt es, obwohl anderes beobachtet (Fehlalarm) | Nord | Süd | flach |",
              "|---|---|---|---|---|---|---|"]
        for c in SF_CATS:
            key = "SURFACE_HOAR" if c.startswith("SURFACE_HOAR") else c
            yes = [i for i in ids if lab[i][0] == c]
            no = [i for i in ids if lab[i][0] != c]
            if not yes:
                continue
            if key not in ("MOIST", "SURFACE_HOAR", "LOOSE_NEW_SNOW", "LOOSE_FACETS", "BREAKABLE", "HARD"):
                L.append(f"| {c} | {len(yes)} | (im Modell nicht abgebildet) | – | – | – | – |")
                continue
            hit = np.mean([flags[i].get(key, False) for i in yes])
            fa = np.mean([flags[i].get(key, False) for i in no]) if no else float("nan")
            side = {s: [flags[i].get(key, False) for i in yes if lab[i][1] == s] for s in ("north", "south", "flat")}
            L.append(f"| {c} | {len(yes)} | {100 * hit:.0f} % | {100 * fa:.0f} % | " +
                     " | ".join(f"{100 * np.mean(v):.0f} % (n {len(v)})" if v else "–" for v in side.values()) + " |")
        # Tageszeit für feucht / tragfähig
        L += ["", "| Kategorie | Stunde UTC | n beob. | Treffer |", "|---|---|---|---|"]
        for c in ("MOIST", "HARD", "BREAKABLE"):
            for h0, h1 in ((0, 9), (9, 12), (12, 24)):
                yes = [i for i in ids if lab[i][0] == c and h0 <= lab[i][3] < h1]
                if len(yes) >= 20:
                    L.append(f"| {c} | {h0}–{h1} | {len(yes)} | {100 * np.mean([flags[i].get(c, False) for i in yes]):.0f} % |")
        L.append("")


def main(a):
    prof = {}
    for f in sorted({x for p in a.profiles for x in glob.glob(p)}):
        for line in open(f, encoding="utf-8"):
            p = json.loads(line)
            prof[p["id"]] = p
    exps = [e.split("=", 1) for e in a.exp]
    M = {nm: load_model(pat) for nm, pat in exps}
    names = [nm for nm, _ in exps]
    L = ["# Physik-Messbogen: Profile und beobachtete Oberflächen", "",
         "Zellen: Verzerrung (Modell − Beobachtung) / mittlerer Fehler. Bewertung: Verzerrung ≥ 2× Messunsicherheit "
         "= gross, ≥ 1× = mittel (Härte ±1 Stufe, Dichte ±30 kg/m³, Temperatur ±0.5 °C, Wasserwert ±10 %, Tiefe ±3 cm).", ""]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        slf_part(prof, M, L, names)
    except Exception as ex:
        import traceback
        L += ["**Teil A Fehler**", "```", traceback.format_exc()[-1500:], "```"]
    (out / "physik_profile.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    sf = []
    try:
        import surf_obs as SO
        sf = SO.load()
        sf_part(M, L, names, sf)
    except SystemExit as ex:
        L += [f"_Teil B übersprungen: {ex}_", ""]
    except Exception:
        import traceback
        L += ["**Teil B Fehler**", "```", traceback.format_exc()[-1500:], "```"]
    # Prüfwinter allein (Übernahmeregel: Verbesserung muss im Prüfwinter halten)
    in_test = lambda t: bool(t) and TEST_FROM <= t[:7] <= TEST_TO
    Lt = ["", f"# Nur Prüfwinter {TEST_FROM[:4]}/{TEST_TO[2:4]}", ""]
    try:
        slf_part({i: p for i, p in prof.items() if in_test(p.get("t"))}, M, Lt, names)
    except Exception:
        import traceback
        Lt += ["**Prüfwinter Teil A Fehler**", "```", traceback.format_exc()[-1500:], "```"]
    try:
        sft = [r for r in sf if in_test(r.get("t"))]
        if sft:
            sf_part(M, Lt, names, sft)
    except Exception:
        import traceback
        Lt += ["**Prüfwinter Teil B Fehler**", "```", traceback.format_exc()[-1500:], "```"]
    L += Lt
    (out / "physik_profile.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--profiles", nargs="+", required=True)
    ap.add_argument("--exp", action="append", required=True)
    ap.add_argument("--out", default="ml")
    main(ap.parse_args())
