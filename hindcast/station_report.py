#!/usr/bin/env python3
"""Auswertung des Stations-Hindcasts (station_run.py), Vorschläge 6 und 9.

6. Oberflächentemperatur: SNOWPACK gegen IMIS-Infrarot (TSS), Stunde für Stunde, nur bei Schnee
   (Messung HS >= 20 cm, Modell HS >= 10 cm, gemessene TSS <= 0.5 °C). Je Physik-Variante auf
   denselben Stationsstunden: Fehler insgesamt, nachts / mittags, klar / bewölkt (ICON), Windstille.
9. Schneehöhe: SNOWPACK und ICON-Schneehöhe (Open-Meteo snow_depth, ein Nachbau ohne SNOWPACK)
   gegen die IMIS-Messung, täglich 12 UTC, nach Höhe. Dazu: Schnee ja/nein (> 5 cm) richtig?

  python hindcast/station_report.py --rows "dl/st_*.jsonl" --out report
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from stload import has, iter_rows


def load(pat):
    return list(iter_rows(pat, drop=("mod", "obs")))


def arr(x):
    if x is None:
        return np.array([], float)
    if isinstance(x, np.ndarray):
        return x.astype(float)
    return np.array([np.nan if v is None else v for v in x], float)


def fmt(d):
    d = d[np.isfinite(d)]
    if not len(d):
        return "–"
    return f"{np.mean(d):+.2f} / {np.median(d):+.2f} / {np.mean(np.abs(d)):.2f} / {np.sqrt(np.mean(d ** 2)):.2f} (n {len(d)})"


def main(a):
    rows = load(a.rows)
    if not rows:
        raise SystemExit(f"keine Stationszeilen unter {a.rows} (alle Läufe fehlgeschlagen?)")
    exps = sorted({r["experiment"] for r in rows})
    by = {(r["experiment"], r["station"], r["season"]): r for r in rows}
    keys = sorted({(r["station"], r["season"]) for r in rows})
    L = ["# Stations-Hindcast: SNOWPACK an IMIS-Stationen gegen die Messung", "",
         f"{len(keys)} Station-Winter, Varianten: " + ", ".join(exps) + ". Alle Zahlen aus echten Läufen.", ""]
    # ── 6. TSS ──
    L += ["## Oberflächentemperatur (Modell − IMIS-TSS, °C)", "",
          "Gleiche Stationsstunden für alle Varianten (nur wo jede Variante einen Wert hat). "
          "Spalten: Mittel / Median / mittlerer Betrag / RMSE.", ""]
    groups = {"alle": None, "Nacht (20–05 UTC)": "night", "Mittag (10–13 UTC)": "noon",
              "klar (ICON < 30 %)": "clear", "bedeckt (ICON > 70 %)": "cloudy",
              "Wind < 2 m/s (gemessen)": "calm", "klar + Nacht + Wind < 2": "clear_calm_night",
              "Luft < −10 °C": "cold"}
    acc = {e: defaultdict(list) for e in exps}
    for st, se in keys:
        rs = [by.get((e, st, se)) for e in exps]
        if any(r is None for r in rs):
            continue
        r0 = rs[0]
        ot, oh = arr(r0["obs_tss"]), arr(r0["obs_hs"])
        ta, vw = arr(r0["obs_ta"]), (arr(r0["obs_vw"]) if has(r0.get("obs_vw")) else np.full(len(ot), np.nan))
        cc = arr(r0["cloud"]) if has(r0.get("cloud")) else np.full(len(ot), np.nan)
        hr = np.array([int(t[11:13]) for t in _hours(r0["t0"], len(ot))])
        ok = (oh >= 20) & (ot <= 0.5) & np.isfinite(ot)
        mods = []
        for r in rs:
            mt, mh = arr(r["mod_tss"]), arr(r["mod_hs"])
            ok &= np.isfinite(mt) & (mh >= 10)
            mods.append(mt)
        sel = {None: ok, "night": ok & ((hr >= 20) | (hr <= 5)), "noon": ok & (hr >= 10) & (hr <= 13),
               "clear": ok & (cc < 30), "cloudy": ok & (cc > 70), "calm": ok & (vw < 2),
               "clear_calm_night": ok & (cc < 30) & (vw < 2) & ((hr >= 20) | (hr <= 5)), "cold": ok & (ta < -10)}
        for e, mt in zip(exps, mods):
            for g, m in sel.items():
                acc[e][g].append(mt[m] - ot[m])
    L += ["| Gruppe | " + " | ".join(exps) + " |", "|---|" + "---|" * len(exps)]
    for nm, g in groups.items():
        L.append(f"| {nm} | " + " | ".join(fmt(np.concatenate(acc[e][g])) if acc[e][g] else "–" for e in exps) + " |")
    L.append("")
    # Messung selbst: TSS − TA (Grössenordnung, Plausibilität)
    d_obs = []
    for st, se in keys:
        r = by.get((exps[0], st, se))
        if r:
            ot, oh, ta = arr(r["obs_tss"]), arr(r["obs_hs"]), arr(r["obs_ta"])
            m = (oh >= 20) & (ot <= 0.5) & np.isfinite(ot) & np.isfinite(ta)
            d_obs.append(ot[m] - ta[m])
    if d_obs:
        L += [f"Gemessen TSS − Luft (Kontrolle): {fmt(np.concatenate(d_obs))}", ""]
    # ── 9. HS ──
    L += ["## Schneehöhe: SNOWPACK und ICON-Schneehöhe gegen IMIS (täglich 12 UTC, cm)", "",
          "ICON-Schneehöhe = Open-Meteo snow_depth an der Stationskoordinate, ohne SNOWPACK (das hätte ein Nachbau). "
          "Spalten: Mittel / Median / mittlerer Betrag / RMSE der Differenz Modell − Messung.", ""]
    base = "c_kt_p120" if "c_kt_p120" in exps else exps[0]
    hs_acc = defaultdict(lambda: defaultdict(list))
    snow_ok = defaultdict(lambda: [0, 0])
    for st, se in keys:
        r = by.get((base, st, se))
        if not r:
            continue
        oh = arr(r["obs_hs"])
        hrs = _hours(r["t0"], len(oh))
        noon = np.array([t[11:13] == "12" for t in hrs])
        src = {"SNOWPACK (" + base + ")": arr(r["mod_hs"])}
        for m, v in (r.get("icon_hs") or {}).items():
            if has(v) and np.isfinite(v).any():
                src[f"ICON snow_depth ({m})"] = arr(v)
        ok = noon & np.isfinite(oh)
        for v in src.values():
            ok &= np.isfinite(v)
        band = "unter 2000 m" if r["elev"] < 2000 else ("2000–2500 m" if r["elev"] < 2500 else "über 2500 m")
        for nm, v in src.items():
            d = v[ok] - oh[ok]
            hs_acc[nm]["alle"].append(d)
            hs_acc[nm][band].append(d)
            wint = ok & (oh >= 20)
            hs_acc[nm]["bei Schnee (gemessen ≥ 20 cm)"].append(v[wint] - oh[wint])
            yes = (v[ok] > 5) == (oh[ok] > 5)
            snow_ok[nm][0] += int(yes.sum())
            snow_ok[nm][1] += int(len(yes))
    names = list(hs_acc)
    if names:
        L += ["| Gruppe | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for g in ("alle", "bei Schnee (gemessen ≥ 20 cm)", "unter 2000 m", "2000–2500 m", "über 2500 m"):
            L.append(f"| {g} | " + " | ".join(fmt(np.concatenate(hs_acc[n][g])) if hs_acc[n][g] else "–" for n in names) + " |")
        L.append("| Schnee ja/nein (> 5 cm) richtig | " + " | ".join(
            f"{snow_ok[n][0] / max(1, snow_ok[n][1]):.1%}" for n in names) + " |")
        L.append("")
        # Varianten auch für HS
        L += ["### Schneehöhe je Physik-Variante (gleiche Tage, 12 UTC, Messung ≥ 20 cm)", "",
              "| Variante | Modell − Messung |", "|---|---|"]
        for e in exps:
            ds = []
            for st, se in keys:
                rs = [by.get((x, st, se)) for x in exps]
                if any(x is None for x in rs):
                    continue
                r = by[(e, st, se)]
                oh = arr(r["obs_hs"])
                noon = np.array([t[11:13] == "12" for t in _hours(r["t0"], len(oh))])
                ok = noon & (oh >= 20)
                for x in rs:
                    ok &= np.isfinite(arr(x["mod_hs"]))
                ds.append(arr(r["mod_hs"])[ok] - oh[ok])
            L.append(f"| {e} | {fmt(np.concatenate(ds)) if ds else '–'} |")
        L.append("")
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "station_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def _hours(t0, n):
    from datetime import datetime, timedelta
    s = datetime.fromisoformat(t0)
    return [(s + timedelta(hours=k)).strftime("%Y-%m-%dT%H:%M") for k in range(n)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", default="report")
    main(ap.parse_args())
