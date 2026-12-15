#!/usr/bin/env python3
"""Physik-Messbogen, Teil Stationen: SNOWPACK an IMIS- und SwissMetNet-Stationen, Stunde für Stunde.

Je Experiment (z. B. ICON-Antrieb gegen gemessenen Antrieb) und je Hypothesen-Kette:
  H7  Antrieb: Lufttemperatur (IMIS), einfallende Langwelle (SwissMetNet) – ICON wie im Modell gegen Messung
  H1  Energie: Oberflächentemperatur gegen Infrarot (Nacht / Tag / klar + windstill), Schneetemperatur
      25/50/100 cm über Boden gegen IMIS TS25/50/100
  H2  Masse: Schneehöhe, Neuschnee 24 h (Ereignisse), Ausaperung
  H3  Setzung: Abnahme der Schneehöhe in den 72 h nach einem Schneefall
  H4  Schmelzen: Stunden mit schmelzender Oberfläche (TSS >= -0.3 °C), Frühling, nach Tageszeit
  H6  Albedo: gemessen (reflektierte Kurzwelle / einfallende Kurzwelle des Modells) gegen Modell
Bewertung je Kennzahl: Verzerrung im Verhältnis zur Messunsicherheit (gross / mittel / klein).
Nur offene Messdaten (IMIS, SwissMetNet), nur Aggregate.

  python hindcast/physik_stationen.py --rows "dl/st_*.jsonl" --out report
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from stload import has, iter_rows

# Messunsicherheit (grob, Literatur/Herstellerangaben) für die Schwere-Einstufung
UNC = {"ta": 0.5, "ilwr": 15.0, "tss": 1.0, "ts": 0.5, "hs": 3.0, "hn24": 3.0, "albedo": 0.05}


def arr(x):
    if x is None:
        return np.array([], float)
    if isinstance(x, np.ndarray):
        return x.astype(float)
    return np.array([np.nan if v is None else v for v in x], float)


def keep(d):
    """Nur endliche Werte, float32 (Speicher)."""
    d = np.asarray(d, float)
    return d[np.isfinite(d)].astype(np.float32)


def stat(d):
    d = d[np.isfinite(d)]
    if len(d) < 30:
        return None
    return {"n": int(len(d)), "bias": float(d.mean()), "mae": float(np.abs(d).mean()), "rmse": float(np.sqrt((d ** 2).mean()))}


def fmt(s, unit="", dec=1):
    if not s:
        return "–"
    return f"{s['bias']:+.{dec}f} / {s['mae']:.{dec}f}{unit} (n {s['n']:,})".replace(",", "'")


def grade(s, unc):
    if not s:
        return "–"
    r = abs(s["bias"]) / unc
    return "**gross**" if r >= 2 else ("mittel" if r >= 1 else "klein")


def hours(t0, n):
    t = datetime.fromisoformat(t0)
    return [t + timedelta(hours=k) for k in range(n)]


TEST_WINTER = 2025          # Prüfwinter 2025/26 (Kalibrieren 2022/23–2024/25)
TEST_SUFFIX = "#pruef"


def merge(E, targets, T):
    for t in targets:
        for k, v in T.items():
            E[t][k].extend(v)


def collect(rows, cnt):
    """Je Experiment: Listen von Differenzen je Kennzahl und Lage (rows darf ein Generator sein)."""
    E = defaultdict(lambda: defaultdict(list))
    for r in rows:
        cnt[0] += 1
        cnt[1] += r.get("net") == "SMN"
        e = r["experiment"]
        T = defaultdict(list)
        t0 = hours(r["t0"], 1)[0]
        winter = t0.year if t0.month >= 8 else t0.year - 1
        targets = [e] + ([e + TEST_SUFFIX] if winter == TEST_WINTER else [])
        n = len(r["obs_hs"])
        tt = hours(r["t0"], n)
        hr = np.array([t.hour for t in tt])
        mon = np.array([t.month for t in tt])
        mod = r.get("mod") or {}
        obs = r.get("obs") or {}
        ohs, mhs = arr(r["obs_hs"]), arr(r["mod_hs"])
        ots, mts = arr(r["obs_tss"]), arr(r["mod_tss"])
        cc = arr(r.get("cloud")) if has(r.get("cloud")) else np.full(n, np.nan)
        vw = arr(r["obs_vw"])
        snow = (ohs >= 20) & (mhs >= 10)
        night = (hr >= 18) | (hr <= 4)
        # H7 Antrieb
        if has(mod.get("ta")):
            d = arr(mod["ta"]) - arr(r["obs_ta"])
            T["ta"].append(keep(d))
        if has(obs.get("ilwr")) and has(mod.get("ilwr")):
            d = arr(mod["ilwr"]) - arr(obs["ilwr"])
            T["ilwr"].append(keep(d))
            T["ilwr_klar"].append(keep(np.where(cc < 30, d, np.nan)))
            T["ilwr_bedeckt"].append(keep(np.where(cc > 80, d, np.nan)))
        if r.get("net") == "SMN":
            merge(E, targets, T)
            continue
        # H1 Energie
        okt = snow & (ots <= 0.5)
        d = np.where(okt, mts - ots, np.nan)
        T["tss"].append(keep(d))
        T["tss_nacht"].append(keep(np.where(night, d, np.nan)))
        T["tss_tag"].append(keep(np.where(~night, d, np.nan)))
        T["tss_klar_still"].append(keep(np.where(night & (cc < 30) & (vw < 2), d, np.nan)))
        for q, m, pos in (("ts25", "t1", 25), ("ts50", "t2", 50), ("ts100", "t3", 100)):
            if has(obs.get(q)) and has(mod.get(m)):
                ok = (ohs >= pos + 15) & (mhs >= pos + 15)
                T["ts"].append(keep(np.where(ok, arr(mod[m]) - arr(obs[q]), np.nan)))
        # H2 Masse
        T["hs"].append(keep(np.where(snow, mhs - ohs, np.nan)))
        # Neuschnee 24 h (Ereignisse aus der gemessenen Schneehöhe, 1x pro Tag um 06 UTC)
        if has(mod.get("hn24")):
            hn = arr(mod["hn24"])
            for k in range(24, n):
                if hr[k] != 6:
                    continue
                dobs = ohs[k] - ohs[k - 24]
                if np.isfinite(dobs) and dobs >= 10 and np.isfinite(hn[k]):
                    T["hn24"].append(np.array([hn[k] - dobs]))
        # H3 Setzung: 72 h nach einem Schneefall (gemessen +>= 15 cm in 24 h)
        for k in range(24, n - 72):
            if hr[k] != 6:
                continue
            if np.isfinite(ohs[k]) and np.isfinite(ohs[k - 24]) and ohs[k] - ohs[k - 24] >= 15:
                so, sm = ohs[k + 72] - ohs[k], mhs[k + 72] - mhs[k]
                if np.isfinite(so) and np.isfinite(sm):
                    T["setzung72"].append(np.array([sm - so]))
        # Ausaperung: erster Tag ab März mit HS < 5 cm (gemessen / Modell)
        def melt_out(h):
            for k in range(n):
                if mon[k] in (3, 4, 5, 6) and np.isfinite(h[k]) and h[k] < 5 and np.nanmax(h[max(0, k - 720):k + 1]) >= 30:
                    return k
            return None
        ko, km = melt_out(ohs), melt_out(mhs)
        if ko is not None and km is not None:
            T["ausaperung_tage"].append(np.array([(km - ko) / 24.0]))
        # H4 Schmelzen (März–Mai, Oberfläche >= -0.3 °C)
        spring = np.isin(mon, (3, 4, 5)) & snow & np.isfinite(ots) & np.isfinite(mts)
        T["melt_obs"].append(ots[spring].astype(np.float32))
        T["melt_mod"].append(mts[spring].astype(np.float32))
        T["melt_hour"].append(hr[spring].astype(np.float32))
        # H6 Albedo (10–14 UTC, Modell-Einstrahlung > 300 W/m², tiefer Schnee)
        if has(obs.get("rswr")) and has(mod.get("iswr")) and has(mod.get("albedo")):
            isw = arr(mod["iswr"])
            ok = (hr >= 10) & (hr <= 13) & (isw > 300) & (ohs >= 30) & (mhs >= 30)
            a_obs = arr(obs["rswr"]) / np.where(isw > 0, isw, np.nan)
            d = np.where(ok & (a_obs > 0.2) & (a_obs < 1.0), arr(mod["albedo"]) - a_obs, np.nan)
            T["albedo"].append(keep(d))
        merge(E, targets, T)
    return E


def main(a):
    cnt = [0, 0]
    E = collect(iter_rows(a.rows), cnt)
    exps = sorted([e for e in E if not e.endswith(TEST_SUFFIX)], key=lambda e: (e != "c_kt_p120", e))
    L = ["# Physik-Messbogen: Stationen", "",
         f"{cnt[0]} Station-Winter-Läufe ({cnt[1]} SwissMetNet, Rest IMIS), "
         f"Experimente: {', '.join(exps)}. Zellen: Verzerrung (Modell − Messung) / mittlerer Fehler. "
         "Bewertung: Verzerrung ≥ 2× Messunsicherheit = gross, ≥ 1× = mittel.", ""]
    rows_def = [("H7 Antrieb", "Lufttemperatur (°C)", "ta", UNC["ta"]),
                ("H7/H1 Antrieb", "einfallende Langwelle (W/m²)", "ilwr", UNC["ilwr"]),
                ("H7/H1 Antrieb", "Langwelle, klar (ICON-Bewölkung < 30 %)", "ilwr_klar", UNC["ilwr"]),
                ("H7/H1 Antrieb", "Langwelle, bedeckt (> 80 %)", "ilwr_bedeckt", UNC["ilwr"]),
                ("H1 Energie", "Oberflächentemperatur alle (°C)", "tss", UNC["tss"]),
                ("H1 Energie", "Oberflächentemperatur Nacht", "tss_nacht", UNC["tss"]),
                ("H1 Energie", "Oberflächentemperatur Tag", "tss_tag", UNC["tss"]),
                ("H1 Energie", "Oberflächentemperatur Nacht klar + windstill", "tss_klar_still", UNC["tss"]),
                ("H1 Energie", "Schneetemperatur 25/50/100 cm über Boden", "ts", UNC["ts"]),
                ("H2 Masse", "Schneehöhe (cm)", "hs", UNC["hs"]),
                ("H2 Masse", "Neuschnee 24 h bei Ereignissen ≥ 10 cm (cm)", "hn24", UNC["hn24"]),
                ("H3 Setzung", "Änderung der Schneehöhe 72 h nach Schneefall ≥ 15 cm (cm)", "setzung72", UNC["hs"]),
                ("H2 Masse", "Ausaperung (Tage, + = Modell später)", "ausaperung_tage", 3.0),
                ("H6 Albedo", "Albedo mittags (Modell − Messung)", "albedo", UNC["albedo"])]
    L += ["| Kette | Kennzahl | " + " | ".join(exps) + " | Bewertung (Basis) |", "|---|---|" + "---|" * len(exps) + "---|"]
    for ch, nm, key, unc in rows_def:
        cells, base = [], None
        for e in exps:
            ds = E[e].get(key)
            s = stat(np.concatenate(ds)) if ds else None
            if e == exps[0]:
                base = s
            cells.append(fmt(s, dec=2 if key == "albedo" else 1))
        L.append(f"| {ch} | {nm} | " + " | ".join(cells) + f" | {grade(base, unc)} |")
    # Prüfwinter allein (Übernahmeregel: Verbesserung muss im Prüfwinter halten)
    if any(E.get(e + TEST_SUFFIX) for e in exps):
        L += ["", f"### Nur Prüfwinter {TEST_WINTER}/{(TEST_WINTER + 1) % 100:02d}", "",
              "| Kette | Kennzahl | " + " | ".join(exps) + " |", "|---|---|" + "---|" * len(exps)]
        for ch, nm, key, unc in rows_def:
            if key in ("ta", "ilwr", "ilwr_klar", "ilwr_bedeckt"):
                continue
            cells = []
            for e in exps:
                ds = (E.get(e + TEST_SUFFIX) or {}).get(key)
                cells.append(fmt(stat(np.concatenate(ds)) if ds else None, dec=2 if key == "albedo" else 1))
            L.append(f"| {ch} | {nm} | " + " | ".join(cells) + " |")
        for h0 in (15, 18):
            cells, o_ = [], None
            for e in exps:
                T = E.get(e + TEST_SUFFIX) or {}
                if not T.get("melt_obs"):
                    cells.append("–"); continue
                mo, mm, hh = (np.concatenate(T[k]) for k in ("melt_obs", "melt_mod", "melt_hour"))
                sel = (hh >= h0) & (hh < h0 + 2)
                if o_ is None and sel.any():
                    o_ = np.nanmean(mo[sel] >= -0.3)
                cells.append(f"{100 * np.nanmean(mm[sel] >= -0.3):.0f} %" if sel.any() else "–")
            L.append(f"| H4 | Schmelzen {h0}–{h0 + 2} UTC (gemessen {'–' if o_ is None else f'{100 * o_:.0f} %'}) | " + " | ".join(cells) + " |")
    # H4 Schmelzen: Anteil Stunden mit schmelzender Oberfläche nach Tageszeit
    L += ["", "## H4 Schmelzen (März–Mai): Anteil Stunden mit Oberfläche ≥ −0.3 °C", "",
          "| Stunde UTC | gemessen | " + " | ".join(exps) + " |", "|---|---|" + "---|" * len(exps)]
    melt_grade = []
    for h0 in (6, 9, 11, 13, 15, 18):
        vals = []
        o_ = None
        for e in exps:
            mo = np.concatenate(E[e]["melt_obs"]) if E[e]["melt_obs"] else np.array([])
            mm = np.concatenate(E[e]["melt_mod"]) if E[e]["melt_mod"] else np.array([])
            hh = np.concatenate(E[e]["melt_hour"]) if E[e]["melt_hour"] else np.array([])
            sel = (hh >= h0) & (hh < h0 + 2)
            if o_ is None and sel.any():
                o_ = np.nanmean(mo[sel] >= -0.3)
            vals.append(f"{100 * np.nanmean(mm[sel] >= -0.3):.0f} %" if sel.any() else "–")
        L.append(f"| {h0}–{h0 + 2} | {'–' if o_ is None else f'{100 * o_:.0f} %'} | " + " | ".join(vals) + " |")
        if h0 >= 15 and o_ is not None and vals[0] != "–":
            gap = float(vals[0].rstrip(" %")) - 100 * o_
            melt_grade.append((h0, gap))
    if melt_grade:
        worst = max(melt_grade, key=lambda x: abs(x[1]))
        g = "**gross**" if abs(worst[1]) >= 10 else ("mittel" if abs(worst[1]) >= 5 else "klein")
        L += ["", f"Bewertung (Basis, Nachmittag/Abend): grösste Abweichung {worst[1]:+.0f} Prozentpunkte um {worst[0]}–{worst[0] + 2} UTC → {g} "
                  "(≥ 10 Punkte = gross, ≥ 5 = mittel)."]
    # Messung oder Physik? Schwellen-Empfindlichkeit und Obergrenze der gemessenen TSS
    e0 = exps[0]
    if E[e0]["melt_obs"]:
        mo = np.concatenate(E[e0]["melt_obs"]); mm = np.concatenate(E[e0]["melt_mod"]); hh = np.concatenate(E[e0]["melt_hour"])
        L += ["", f"### Schmelzen: Messung oder Physik? (Basis {e0}, März–Mai)", "",
              "Infrarot-Sensoren zeigen nassen Schnee oft einige Zehntel unter 0 °C. Wenn die gemessene Schmelze mit "
              "lockererer Schwelle zum Modell aufschliesst, liegt der Abend-Fehler eher in der Messung.", "",
              "| Stunde UTC | gem. ≥ −0.3 | gem. ≥ −0.5 | gem. ≥ −1.0 | Modell ≥ −0.3 | Modell ≥ −1.0 |", "|---|---|---|---|---|---|"]
        for h0 in (11, 13, 15, 18):
            sel = (hh >= h0) & (hh < h0 + 2)
            if sel.any():
                L.append(f"| {h0}–{h0 + 2} | " + " | ".join(f"{100 * np.mean(x[sel] >= t):.0f} %" for x, t in
                         ((mo, -0.3), (mo, -0.5), (mo, -1.0), (mm, -0.3), (mm, -1.0))) + " |")
        mid = (hh >= 11) & (hh < 15)
        if mid.any():
            q = np.nanpercentile(mo[mid], [90, 95, 99])
            L += ["", f"Gemessene TSS mittags (11–15 UTC), oberes Ende: 90 % {q[0]:+.2f} / 95 % {q[1]:+.2f} / 99 % {q[2]:+.2f} °C "
                      "(bei schmelzender Oberfläche erwartet ≈ 0)."]
        ev = (hh >= 18) & (hh < 20) & (mm >= -0.3)
        if ev.sum() >= 50:
            q = np.nanpercentile(mo[ev], [25, 50, 75])
            L += [f"Abends 18–20 UTC, wenn das Modell schmilzt (n {int(ev.sum())}): gemessene TSS 25/50/75 % = "
                  f"{q[0]:+.1f} / {q[1]:+.1f} / {q[2]:+.1f} °C."]
    L += ["", "_Lesehilfe: Ist eine Kette beim ICON-Antrieb gross und beim gemessenen Antrieb (c_kt_obs) klein, "
              "liegt der Fehler im Antrieb; ist sie in beiden gross, in der Physik._", ""]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "physik_stationen.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", default="report")
    main(ap.parse_args())
