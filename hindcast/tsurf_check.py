#!/usr/bin/env python3
"""Ist die Oberfläche im Modell zu kalt, oder messen die Beobachter zu warm?

Direkter Vergleich ohne Modellannahmen über die Luft: Bezug ist die vom Beobachter selbst
gemessene Lufttemperatur (Profilkopf "Lufttemp."). Für dieselben Profile:
  Beobachter:  T Oberfläche (oberster Messpunkt, höchstens 2 cm unter der Oberfläche) − Luft
  Modell:      T oberste Modellschicht − Luft (derselbe Beobachterwert)
Physik zum Vergleich: eine Schneeoberfläche strahlt fast wie ein schwarzer Körper und ist bei
klarem Himmel meist mehrere Grad kälter als die Luft in 2 m (IMIS-Infrarot TSS − TA, ausgegeben,
wenn --imis gegeben ist). Ein Beobachter-Wert nahe der Lufttemperatur spricht für einen
Messfehler (Thermometer in der Sonne / in der Luft statt im Schnee).

  python hindcast/tsurf_check.py --model-dir model --profiles "data/profiles_*.jsonl" \
      --model-out "dl/out/model_c_kt_p120_*.jsonl" --out ml [--imis imis7/]
"""
from __future__ import annotations

import argparse
import glob
import json
from datetime import datetime
from pathlib import Path

import numpy as np


def _f(x):
    try:
        return None if x is None else float(x)
    except (TypeError, ValueError):
        return None


def load(a):
    prof = {}
    for f in sorted({x for p in a.profiles for x in glob.glob(p)}):
        for line in open(f, encoding="utf-8"):
            p = json.loads(line)
            prof[p["id"]] = p
    rows, seen = [], set()
    for f in sorted(glob.glob(a.model_out)):
        for line in open(f, encoding="utf-8"):
            m = json.loads(line)
            pid = m["profile_id"]
            if pid in seen or pid not in prof:
                continue
            seen.add(pid)
            p = prof[pid]
            air, hs = _f(p.get("air_t")), _f(p.get("hs"))
            ot = [(float(h), float(v)) for h, v in (p.get("temps") or [])]
            if air is None or not hs or not ot or not p.get("t"):
                continue
            top = max(ot)
            if top[0] < hs - 2:
                continue
            mt = [(L["top"], L["temp"]) for L in (m["model"].get("layers") or []) if L.get("temp") is not None]
            t = datetime.fromisoformat(p["t"].replace("Z", ""))
            sl = _f(m.get("run_slope") if m.get("run_slope") is not None else p.get("slope")) or 0.0
            rows.append({"obs": top[1] - air, "mod": (mt[-1][1] - air) if mt else None, "air": air,
                         "tobs": top[1], "depth": hs - top[0], "hour": t.hour + 1, "month": t.month,
                         "cloud": (p.get("cloud_obs") or "").strip(), "slope": sl,
                         "vw": _f((m.get("wx") or {}).get("vw_mean24"))})
    return rows


def stats(v):
    v = np.array([x for x in v if x is not None], float)
    if not len(v):
        return "–"
    return f"{np.median(v):+.1f} / {np.mean(v):+.1f} (n {len(v)})"


def cloud_class(c):
    c = c.lower()
    if not c:
        return "nicht angegeben"
    if any(k in c for k in ("klar", "wolkenlos", "heiter", "sonnig", "clear", "1/8", "0/8", "2/8")):
        return "klar / heiter"
    if any(k in c for k in ("bedeckt", "8/8", "7/8", "nebel", "overcast", "schnee")):
        return "bedeckt / Nebel"
    return "teilweise bewölkt"


def imis_ref(d):
    out = {}
    for f in glob.glob(str(Path(d) / "*.json")):
        try:
            data = json.load(open(f))
        except Exception:
            continue
        if not isinstance(data, list):
            continue
        for r in data:
            hs, ta, tss = r.get("HS"), r.get("TA_30MIN_MEAN"), r.get("TSS_30MIN_MEAN")
            if None in (hs, ta, tss) or hs < 20 or tss > 0.5:
                continue
            h = (int(r["measure_date"][11:13]) + 1) % 24
            if 8 <= h <= 13:
                out.setdefault("8–13 Uhr", []).append(tss - ta)
            out.setdefault("ganzer Tag", []).append(tss - ta)
            out.setdefault("_days", []).append(r["measure_date"][:10])
    return out


def main(a):
    R = load(a)
    L = ["# Oberflächentemperatur: Modell zu kalt oder Beobachter zu warm?", "",
         f"{len(R)} Profile mit Lufttemperatur im Kopf und einem Messpunkt höchstens 2 cm unter der Oberfläche. "
         "Werte: Oberfläche − Luft (Luft = Beobachterwert), Median / Mittel in °C.", ""]
    L += ["| Gruppe | Beobachter | Modell | Modell − Beobachter (Median) |", "|---|---|---|---|"]

    def line(name, sel):
        rs = [r for r in R if sel(r)]
        d = [r["mod"] - r["obs"] for r in rs if r["mod"] is not None]
        L.append(f"| {name} | {stats([r['obs'] for r in rs])} | {stats([r['mod'] for r in rs])} | "
                 f"{np.median(d):+.1f} |" if d else f"| {name} | – | – | – |")
    line("alle", lambda r: True)
    for c in ("klar / heiter", "teilweise bewölkt", "bedeckt / Nebel", "nicht angegeben"):
        line(f"Himmel: {c}", lambda r, c=c: cloud_class(r["cloud"]) == c)
    line("Hang < 20°", lambda r: r["slope"] < 20)
    line("Hang ≥ 20°", lambda r: r["slope"] >= 20)
    line("vor 11 Uhr", lambda r: r["hour"] < 11)
    line("11–14 Uhr", lambda r: 11 <= r["hour"] < 14)
    line("ab 14 Uhr", lambda r: r["hour"] >= 14)
    line("Luft < −10 °C", lambda r: r["air"] < -10)
    line("Luft −10…0 °C", lambda r: -10 <= r["air"] < 0)
    line("Luft ≥ 0 °C", lambda r: r["air"] >= 0)
    line("Messpunkt an der Oberfläche (0 cm)", lambda r: r["depth"] <= 0.5)
    line("Messpunkt 1–2 cm tief", lambda r: r["depth"] > 0.5)
    L.append("")
    obs = np.array([r["obs"] for r in R])
    L += ["## Wie oft ist die beobachtete Oberfläche (fast) so warm wie die Luft?", "",
          "| Oberfläche − Luft | Beobachter | Modell |", "|---|---|---|"]
    mod = np.array([r["mod"] for r in R if r["mod"] is not None])
    for lo, hi, nm in ((-99, -6, "< −6 °C"), (-6, -3, "−6…−3"), (-3, -1, "−3…−1"), (-1, 1, "−1…+1 (≈ Luft)"), (1, 99, "> +1 (wärmer als Luft)")):
        L.append(f"| {nm} | {np.mean((obs >= lo) & (obs < hi)):.0%} | {np.mean((mod >= lo) & (mod < hi)):.0%} |")
    L.append("")
    tobs = np.array([r["tobs"] for r in R])
    L.append(f"Beobachtete Oberflächentemperatur genau ganzzahlig: {np.mean(np.isclose(tobs, np.round(tobs))):.0%}; "
             f"genau 0 °C: {np.mean(np.isclose(tobs, 0)):.0%}.")
    L.append("")
    if a.imis:
        ref = imis_ref(a.imis)
        days = sorted(set(ref.pop("_days", [])))
        L += ["## Messung zum Vergleich: IMIS-Stationen (Infrarot TSS − Luft TA, Flachfeld)", ""]
        if days:
            L.append(f"Nur die letzten Tage verfügbar ({days[0]} bis {days[-1]}, eine Wetterlage) -- Grössenordnung, kein Mittel.")
        for k, v in ref.items():
            L.append(f"- {k}: {stats(v)}")
        L.append("")
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "tsurf_check.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir")
    ap.add_argument("--profiles", nargs="+", required=True)
    ap.add_argument("--model-out", required=True)
    ap.add_argument("--imis")
    ap.add_argument("--out", default="ml")
    main(ap.parse_args())
