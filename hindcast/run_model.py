#!/usr/bin/env python3
"""Hindcast von snow-mapper-v17 / Variant A nur an den Hängen, an denen ein SLF-Profil liegt.

Pro Winter und (optional) Subregion:
  1. Wetterpunkte und virtuelle Hänge genau wie das Modell (matrix.weather_points / matrix_runs)
  2. jedes Profil -> (Wetterpunkt, Band, Neigung, Exposition) mit community.match des Modells
  3. Antrieb für die betroffenen Wetterpunkte vom 1.9. bis Saisonende (forcing.build_forcing_matrix,
     also dieselbe Modellkette ICON-CH1 -> CH2 -> D2 über die Historical-Forecast-API)
  4. SNOWPACK pro Hang EIN Lauf ab blankem Boden am 1.9.; Profil alle --step-h Stunden.
     Nach jedem Lauf werden nur die Zeitpunkte der zugehörigen Profile gelesen, das .pro gelöscht.
  5. Ausgabe JSONL: pro Profil das Modellprofil (Schichten mit Höhe, Dichte, Kornform, Korngrösse,
     Handhärte, Temperatur, Wassergehalt) + die Oberflächenklasse des Modells.

  SNOWPACK_BIN=... SNOWPACK_LIBS=... python hindcast/run_model.py --model-dir model \
      --profiles data/profiles_2025.jsonl --season 2025 --tile 6 --out data/model_2025_t6.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

# .pro-Codes, die der Vergleich braucht
PRO_CODES = {"0501": "heights", "0502": "density", "0503": "temp", "0505": "age", "0506": "lw",
             "0508": "dd", "0509": "sp", "0512": "rg", "0513": "grain", "0514": "sh_surf", "0534": "hardness"}


def read_pro_at(path, times, diag=None):
    """{gewünschte Zeit: Schichten} -- nimmt pro gewünschter Zeit den nächstgelegenen Profilzeitpunkt.
    Liest die Datei einmal und behält nur die Zeitpunkte, die einem Wunsch am nächsten liegen."""
    if not times:
        return {}
    best = {t: (None, None) for t in times}          # t -> (abstand_s, record)
    cur, in_data = None, False

    n_rec, n_0500, span, bad = [0], [0], [None, None], []

    def offer(rec):
        if not rec or "heights" not in rec:
            return
        n_rec[0] += 1
        span[0] = span[0] or rec["dt"]
        span[1] = rec["dt"]
        for t in times:
            d = abs((rec["dt"] - t).total_seconds())
            if best[t][0] is None or d < best[t][0]:
                best[t] = (d, rec)

    with open(path) as f:
        for line in f:
            if not in_data:
                in_data = line.strip() == "[DATA]"
                continue
            parts = line.rstrip("\n").split(",")
            code = parts[0].strip()
            if code == "0500":
                n_0500[0] += 1
                offer(cur)
                try:
                    cur = {"dt": datetime.strptime(parts[1].strip(), "%d.%m.%Y %H:%M:%S")}
                except (ValueError, IndexError):
                    cur = None
            elif cur is not None and code in PRO_CODES:
                try:
                    n = int(parts[1])
                    cur[PRO_CODES[code]] = [float(x) for x in parts[2:2 + n]]
                except (ValueError, IndexError) as e:
                    if len(bad) < 3:
                        bad.append(f"{code} @ {cur.get('dt')}: {type(e).__name__} {str(e)[:80]}")
    offer(cur)
    if diag is not None:
        diag["n_rec"] = n_rec[0]
        diag["first"], diag["last"] = (span[0].isoformat() if span[0] else None), (span[1].isoformat() if span[1] else None)
        diag["n_0500"] = n_0500[0]
        diag["miss"] = [(t.isoformat(), None if d is None else round(d / 3600, 1)) for t, (d, _) in best.items()
                        if d is None or d > 18 * 3600][:5]
        diag["bad_lines"] = bad[:3]
    out = {}
    for t, (d, rec) in best.items():
        if rec is None or d > 18 * 3600:              # nichts in der Nähe: keine Aussage
            continue
        h = rec.get("heights", [])
        n = len(h)
        # 0501 enthält bei Bodenschichten auch negative Höhen; nur Schnee (> 0)
        snow = [i for i in range(n) if h[i] > 0]
        def g(k, i):
            # Arrays von oben her ausrichten (manche Codes führen nur Schneeelemente)
            arr = (rec.get(k) or [])[:n]      # 0513 hat einen Wert mehr (Oberflächenreif-Marker)
            j = i - (n - len(arr))
            v = arr[j] if 0 <= j < len(arr) else None
            return None if v is None or v <= -999 else v

        layers = []
        prev = 0.0
        for i in snow:
            g_ = lambda k: g(k, i)
            layers.append({"bottom": round(prev, 1), "top": round(h[i], 1),
                           "density": g_("density"), "temp": g_("temp"), "lw": g_("lw"),
                           "rg_mm": g_("rg"), "grain": int(g_("grain")) if g_("grain") is not None else None,
                           "hardness": g_("hardness"), "age_d": g_("age"), "dd": g_("dd"), "sp": g_("sp")})
            prev = h[i]
        out[t] = {"dt": rec["dt"].isoformat(), "hs": round(h[-1], 1) if snow else 0.0, "layers": layers}
        # 0513 führt einen Wert mehr: Oberflächenreif-Marker (Reif auf der Oberfläche, noch nicht eingeschneit)
        gr, ref = rec.get("grain") or [], rec.get("density") or h
        if snow and len(gr) > len(ref):
            out[t]["sh_mark"] = gr[-1]
        sh = rec.get("sh_surf") or []
        if snow and len(sh) >= 2:
            out[t]["sh_mm"] = sh[1]
    return out


def _smet_info(rid):
    """Zeitraum und grösste Lücke der .smet eines Laufs (Diagnose)."""
    from variant_a import config
    f = config.WORK_DIR / "meteo" / f"{rid}.smet"
    if not f.exists():
        return f"smet fehlt ({f.name})"
    ts, in_data, nod = [], False, 0
    for line in open(f):
        if not in_data:
            in_data = line.strip() == "[DATA]"
            continue
        parts = line.split()
        if not parts:
            continue
        try:
            ts.append(datetime.fromisoformat(parts[0]))
        except ValueError:
            continue
        nod += "-999" in parts[1:]
    if not ts:
        return "smet leer"
    gaps = sorted(((b - a).total_seconds() / 3600, a) for a, b in zip(ts, ts[1:]))[-1:]
    g = f", grösste Lücke {gaps[0][0]:.0f} h ab {gaps[0][1]:%Y-%m-%d %H:%M}" if gaps else ""
    return f"smet {ts[0]:%Y-%m-%d} .. {ts[-1]:%Y-%m-%d %H:%M}, {len(ts)} Zeilen, {nod} mit -999{g}"


_RERUN_DONE = []


def _rerun_tail(ini, end):
    """Einmal pro Prozess: SNOWPACK erneut starten und das Ende der Ausgabe behalten."""
    if _RERUN_DONE:
        return ""
    _RERUN_DONE.append(1)
    import subprocess
    from variant_a import config
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = config.SNOWPACK_LIBS + ":" + env.get("LD_LIBRARY_PATH", "")
    p = subprocess.run([config.SNOWPACK_BIN, "-c", ini, "-e", end], capture_output=True, text=True,
                       env=env, cwd=os.path.dirname(ini))
    return f"rc={p.returncode} stderr: {(p.stderr or '')[-700:]} stdout: {(p.stdout or '')[-700:]}"


def _read_smet(path):
    """(Zeiten, {Feld: Werte}) einer SMET; -999 -> None."""
    fields, ts, cols, in_data = None, [], None, False
    for line in open(path):
        if not in_data:
            if line.strip().startswith("fields"):
                fields = line.split("=", 1)[1].split()
            in_data = line.strip() == "[DATA]"
            if in_data:
                cols = {f: [] for f in fields[1:]}
            continue
        parts = line.split()
        if len(parts) != len(fields):
            continue
        ts.append(datetime.fromisoformat(parts[0]))
        for f, v in zip(fields[1:], parts[1:]):
            x = float(v)
            cols[f].append(None if x <= -998 else x)
    return ts, cols


def _wind_on_slope(vw, dw, aspect, slope):
    """>0: Wind weht über den Grat in den Hang (Lee, Ablagerung); <0: Luv (Abtrag); 0: flach."""
    if not slope or aspect is None or dw is None or vw is None:
        return 0.0
    return vw * math.cos(math.radians(dw - (aspect + 180.0)))


def _sx_at(sx36, dw):
    """Sx (Grad) für eine Anströmrichtung dw (woher, Grad), linear zwischen den 36 Richtungen."""
    if sx36 is None or dw is None:
        return None
    x = (dw % 360) / 10.0
    k = int(x) % 36
    f = x - int(x)
    return sx36[k] * (1 - f) + sx36[(k + 1) % 36] * f


def terrain_features(smet, ter, times):
    """Gelände am Profilort (terrain_points.py) mit dem Wind des Laufs: Winstral-Sx unter dem
    Transportwind, Lee-/Luv-Stunden, Sx beim Schneefall (Saison), Hangneigung im Wind (Liston).
    smet = _read_smet(...). {Zeit-ISO: {Merkmal: Wert}}"""
    import bisect
    ts, c = smet
    if not ts or not ter:
        return {}
    VW, DW, P, PH = c.get("VW"), c.get("DW"), c.get("PSUM"), c.get("PSUM_PH")
    sl, asp = math.radians(ter.get("slope") or 0.0), ter.get("aspect") or 0.0
    out = {}
    for t in times:
        k = bisect.bisect_right(ts, t)
        f = {"svf": ter.get("svf"), "curv": ter.get("curv"), "dem_slope": ter.get("slope"),
             "dem_aspect_n": round(math.cos(math.radians(asp)), 3), "dem_aspect_e": round(math.sin(math.radians(asp)), 3),
             "sun_blocked": (ter.get("sun") or {}).get("blocked"), "sun_am_h": (ter.get("sun") or {}).get("am_h"),
             "sun_pm_h": (ter.get("sun") or {}).get("pm_h")}
        if k == 0 or not VW or not DW:
            out[t.isoformat()] = f
            continue
        snow = [(P[i] or 0) * (1 - (PH[i] or 0)) if P and PH else 0 for i in range(k)]
        hs = next((j for j, x in enumerate(reversed(snow[-720:])) if x >= 0.5), 720)
        for name, i0 in (("72", max(0, k - 72)), ("ss", max(0, k - min(hs, 336)))):
            wsum = sxw100 = sxw300 = oms = 0.0
            lee = luv = 0
            for i in range(i0, k):
                v, d = VW[i], DW[i]
                if v is None or d is None:
                    continue
                s300, s100 = _sx_at(ter["sx300"], d), _sx_at(ter["sx100"], d)
                if v >= 7:
                    lee += s300 > 5
                    luv += s300 < -2
                w = max(v - 5.0, 0.0) ** 3
                if w > 0:
                    wsum += w
                    sxw300 += w * s300
                    sxw100 += w * s100
                    # Liston: Neigung in Windrichtung (Wind weht nach d+180)
                    oms += w * sl * math.cos(math.radians(d - asp))
            f[f"sx300_tr{name}"] = round(sxw300 / wsum, 2) if wsum else None
            f[f"sx100_tr{name}"] = round(sxw100 / wsum, 2) if wsum else None
            f[f"oms_tr{name}"] = round(oms / wsum, 3) if wsum else None
            f[f"lee_h{name}"] = lee
            f[f"luv_h{name}"] = luv
        # Sx beim Schneefall seit Saisonbeginn (gewichtet mit Schnee): Lee- oder Luvlage für Niederschlag
        num = den = 0.0
        for i in range(k):
            if snow[i] > 0 and DW[i] is not None:
                num += snow[i] * _sx_at(ter["sx300"], DW[i])
                den += snow[i]
        f["sx300_snow"] = round(num / den, 2) if den else None
        out[t.isoformat()] = f
    return out


def _lv_to_wgs(e, n):
    """Schweizer Koordinaten (LV95 oder LV03) -> (lat, lon), Näherung swisstopo."""
    y = (e - (2600000 if e > 1e6 else 600000)) / 1e6
    x = (n - (1200000 if n > 1e6 else 200000)) / 1e6
    lat = 16.9023892 + 3.238272 * x - 0.270978 * y * y - 0.002528 * x * x - 0.0447 * y * y * x - 0.0140 * x ** 3
    lon = 2.6779094 + 4.728982 * y + 0.791484 * y * x + 0.1306 * y * x * x - 0.0436 * y ** 3
    return lat * 100 / 36, lon * 100 / 36


def _sun(lat, lon, t):
    """(cos Zenit, Sonnenazimut in Grad ab Nord) für die Stundenmitte vor t (UTC), grob."""
    doy = t.timetuple().tm_yday
    d = math.radians(23.44) * math.sin(2 * math.pi * (284 + doy) / 365)
    hr = t.hour + t.minute / 60 - 0.5 + lon / 15
    h = math.radians(15 * (hr - 12))
    la = math.radians(lat)
    cz = math.sin(la) * math.sin(d) + math.cos(la) * math.cos(d) * math.cos(h)
    sz = math.sqrt(max(1e-9, 1 - cz * cz))
    ca = (math.sin(d) - math.sin(la) * cz) / (math.cos(la) * sz)
    az = math.degrees(math.acos(max(-1.0, min(1.0, ca))))
    return cz, (az if h <= 0 else 360 - az)


def crust_features(ts, TA, VW, RH, P, PH, IS, IL, cc_of, aspect, slope, lat, lon, k, ns):
    """Krusten-Geschichte am Hang (cr_*), nur aus dem Antrieb, für den Krusten-Test (Phase 2):
    Einstrahlung auf die Hangfläche (Direkt/diffus nach Bewölkung), grobe Energiebilanz einer 0-°C-Oberfläche
    (Albedo 0.75, Emission 309 W/m², fühlbare Wärme 5·(1+u)·T), Schmelzstunden und -energie, Schmelz-Gefrier-
    Zyklen, Regen und Stunden seit dem letzten Schmelzen, je seit dem letzten Schneefall (höchstens 14 Tage)."""
    sl = math.radians(slope or 0.0)
    asp = aspect if aspect is not None else 180.0
    E, SWs = [], []
    for i in range(max(0, k - max(ns, 72)), k):
        t = ts[i]
        isw = IS[i] if IS and IS[i] is not None else 0.0
        if isw > 0 and sl > 0:
            cz, az = _sun(lat, lon, t)
            cv = cc_of(t)
            kd = 0.2 + 0.7 * (cv / 100.0) if cv is not None else 0.4
            ci = cz * math.cos(sl) + math.sqrt(max(0.0, 1 - cz * cz)) * math.sin(sl) * math.cos(math.radians(az - asp))
            fac = kd * (1 + math.cos(sl)) / 2 + (1 - kd) * (max(0.0, ci) / max(cz, 0.1) if cz > 0.02 else 0.0)
            sws = isw * min(fac, 5.0)
        else:
            sws = isw
        ta = (TA[i] - 273.15) if TA and TA[i] is not None else None
        il = IL[i] if IL and IL[i] is not None else 250.0
        u = VW[i] if VW and VW[i] is not None else 2.0
        e = 0.25 * sws + il - 309.0 + (5.0 * (1 + u) * ta if ta is not None else 0.0)
        E.append((t, e, ta))
        SWs.append(sws)
    f = {}
    f["cr_sw_slope24"] = round(sum(SWs[-24:]) * 3600 / 1e6, 2)
    f["cr_sw_slope72"] = round(sum(SWs[-72:]) * 3600 / 1e6, 2)
    since = E[-ns:] if ns > 0 else []
    f["cr_sw_slope_since_snow"] = round(sum(SWs[-ns:]) * 3600 / 1e6, 2) if ns > 0 else 0.0
    f["cr_melt_h24"] = sum(1 for _, e, _ in E[-24:] if e > 0)
    f["cr_melt_h72"] = sum(1 for _, e, _ in E[-72:] if e > 0)
    f["cr_melt_h_since_snow"] = sum(1 for _, e, _ in since if e > 0)
    f["cr_melt_mj_since_snow"] = round(sum(max(e, 0.0) for _, e, _ in since) * 3600 / 1e6, 2)
    f["cr_melt_mj72"] = round(sum(max(e, 0.0) for _, e, _ in E[-72:]) * 3600 / 1e6, 2)
    last = next((j for j, (_, e, _) in enumerate(reversed(E)) if e > 0), None)
    f["cr_h_since_melt"] = last if last is not None else 720
    # Schmelz-Gefrier-Zyklen: Schmelzphase (≥ 1 h E > 0), danach ≥ 6 h mit E < 0 und Luft < -1 °C
    cyc, melted, cold = 0, False, 0
    for _, e, ta in since:
        if e > 0:
            melted, cold = True, 0
        elif melted and ta is not None and ta < -1:
            cold += 1
            if cold >= 6:
                cyc, melted, cold = cyc + 1, False, 0
    f["cr_refreeze_cycles_since_snow"] = cyc
    f["cr_refrozen_now"] = int(last is not None and last >= 6 and E and E[-1][2] is not None and E[-1][2] < -1)
    rain = [(P[i] or 0) * (PH[i] or 0) for i in range(max(0, k - ns), k)] if P and PH and ns > 0 else []
    f["cr_rain_since_snow"] = round(sum(rain), 1)
    return f


def weather_features(smet_path, wp_hourly, times, aspect, slope, latlon=None):
    """Wetter der letzten Stunden/Tage vor jedem Profilzeitpunkt, aus der Hang-SMET (höhenkorrigiert)
    und den Wetterpunktdaten (Bewölkung, Wind auf 700 hPa). {Zeit-ISO: {Merkmal: Wert}}."""
    import bisect
    ts, c = _read_smet(smet_path)
    if not ts:
        return {}
    TA, RH, VW, DW = c.get("TA"), c.get("RH"), c.get("VW"), c.get("DW")
    P, PH, IS, IL = c.get("PSUM"), c.get("PSUM_PH"), c.get("ISWR"), c.get("ILWR")
    wt = {}
    cc = v7 = d7 = None
    if wp_hourly and wp_hourly.get("time"):
        wt = {datetime.fromisoformat(t): i for i, t in enumerate(wp_hourly["time"])}
        cc, v7, d7 = (wp_hourly.get(k) for k in ("cloud_cover", "wind_speed_700hPa", "wind_direction_700hPa"))

    def wp(arr, t):
        i = wt.get(t)
        return None if arr is None or i is None or i >= len(arr) else arr[i]

    def vals(arr, i0, i1):
        return [x for x in (arr or [])[max(0, i0):i1] if x is not None]

    def mean(xs):
        return round(sum(xs) / len(xs), 2) if xs else None

    out = {}
    for t in times:
        k = bisect.bisect_right(ts, t)              # Stunden bis und mit t
        if k == 0:
            continue
        f = {}
        snow = [(P[i] or 0) * (1 - (PH[i] or 0)) if P and PH else 0 for i in range(len(ts))[max(0, k - 720):k]]
        rain = [(P[i] or 0) * (PH[i] or 0) if P and PH else 0 for i in range(len(ts))[max(0, k - 168):k]]
        for h in (24, 72, 168):
            f[f"hn{h}"] = round(sum(snow[-h:]), 1)
        f["rain72"] = round(sum(rain[-72:]), 1)
        f["h_since_snow"] = next((j for j, x in enumerate(reversed(snow)) if x >= 0.5), 720)
        for h in (24, 72):
            v = vals(VW, k - h, k)
            f[f"vw_max{h}"] = round(max(v), 1) if v else None
        f["vw_mean72"] = mean(vals(VW, k - 72, k))
        f["vw_mean24"] = mean(vals(VW, k - 24, k))
        lee = [_wind_on_slope(VW[i], DW[i], aspect, slope) for i in range(max(0, k - 72), k)] if VW and DW else []
        f["lee72"] = mean(lee)
        f["lee24"] = mean(lee[-24:])
        ta = [x - 273.15 for x in vals(TA, k - 168, k)]
        if ta:
            f["ta_max24"], f["ta_min24"] = round(max(ta[-24:]), 1), round(min(ta[-24:]), 1)
            f["ta_mean72"] = mean(ta[-72:])
            f["ta_max168"] = round(max(ta), 1)
        tall = [None if x is None else x - 273.15 for x in (TA or [])[max(0, k - 720):k]]
        f["h_since_thaw"] = next((j for j, x in enumerate(reversed(tall)) if x is not None and x > 0.5), 720)
        f["rh_mean24"] = mean(vals(RH, k - 24, k))
        sw = vals(IS, k - 72, k)
        f["iswr_sum24"] = round(sum(sw[-24:]) * 3600 / 1e6, 2) if sw else None
        f["iswr_sum72"] = round(sum(sw) * 3600 / 1e6, 2) if sw else None
        f["ilwr_mean24"] = mean(vals(IL, k - 24, k))
        # Wetterpunkt: Bewölkung (Nacht), Wind auf 700 hPa, Reif-Wetter (klar, ruhig, feucht, Nacht)
        hrs = ts[max(0, k - 72):k]
        night_cc, calm_clear, w7, lee7 = [], 0, [], []
        for j, tt in enumerate(hrs):
            i = k - len(hrs) + j
            cv = wp(cc, tt)
            isw = IS[i] if IS else None
            if cv is not None and isw is not None and isw < 5:
                night_cc.append(cv)
                if cv < 30 and (VW[i] or 9) < 3 and (RH[i] or 0) > 0.7:
                    calm_clear += 1
            v, d = wp(v7, tt), wp(d7, tt)
            if v is not None:
                w7.append(v)
                lee7.append(_wind_on_slope(v, d, aspect, slope))
        f["cloud_night72"] = mean(night_cc)
        f["hoar_hours72"] = calm_clear if cc else None
        f["vw700_max72"] = round(max(w7), 1) if w7 else None
        f["lee700_72"] = mean(lee7)
        # Windgeschichte seit dem letzten Schneefall (höchstens 14 Tage): verblasene, gepresste,
        # harte Oberflächen bildet SNOWPACK als 1-D-Säule ohne Verfrachtung nicht
        ns = min(f["h_since_snow"], 336)
        i0 = max(0, k - ns)
        vws = [x for x in (VW or [])[i0:k] if x is not None]
        f["wind7_h_since_snow"] = sum(1 for x in vws if x >= 7)
        f["transport_since_snow"] = round(sum(max(x - 5.0, 0.0) ** 3 for x in vws) / 1000.0, 2)
        f["vw_max_since_snow"] = round(max(vws), 1) if vws else None
        sl = [_wind_on_slope(VW[i], DW[i], aspect, slope) for i in range(i0, k)] if VW and DW else []
        f["luv_h_since_snow"] = sum(1 for x in sl if x <= -5)
        f["lee_h_since_snow"] = sum(1 for x in sl if x >= 5)
        u7 = [(wp(v7, ts[i]), wp(d7, ts[i])) for i in range(i0, k)] if v7 else []
        u7 = [(v, d) for v, d in u7 if v is not None]
        f["vw700_max_since_snow"] = round(max(v for v, _ in u7), 1) if u7 else None
        f["luv700_h_since_snow"] = sum(1 for v, d in u7 if _wind_on_slope(v, d, aspect, slope) <= -10) if u7 else None
        # Kälte und Strahlung der letzten Woche: Schmelzstunden, klare ruhige Nächte (Reif, Abstrahlung)
        f["h_above0_168"] = sum(1 for x in ta if x > 0) if ta else None
        cl7, rad7 = 0, 0
        for i in range(max(0, k - 168), k):
            cv = wp(cc, ts[i])
            isw = IS[i] if IS else None
            if cv is not None and isw is not None and isw < 5 and cv < 30:
                rad7 += 1
                if (VW[i] or 9) < 3 and (RH[i] or 0) > 0.7:
                    cl7 += 1
        f["hoar_hours168"] = cl7 if cc else None
        f["clear_night_h168"] = rad7 if cc else None
        if latlon:
            try:
                f.update(crust_features(ts, TA, VW, RH, P, PH, IS, IL, lambda tt: wp(cc, tt), aspect, slope,
                                        latlon[0], latlon[1], k, min(f["h_since_snow"], 336)))
            except Exception:                              # Zusatz, kein Abbruch
                pass
        out[t.isoformat()] = f
    return out


APP_STEP_H = 2          # Bildschritt der Live-Karte (--step-h 2)
APP_SER_DAYS = 10       # so viele Tage Bilder vor dem Profil (Sonnenharsch-Serie, wie slf_profiles.SER_DAYS)


def _load_app(app_dir):
    """Das aktuelle App-Paket (main) als 'appva' laden; der Name 'variant_a' gehört dem
    Modellstand, mit dem SNOWPACK im Hindcast läuft."""
    import importlib
    import importlib.util
    if "appva" not in sys.modules:
        init = Path(app_dir) / "variant_a" / "__init__.py"
        spec = importlib.util.spec_from_file_location("appva", init, submodule_search_locations=[str(init.parent)])
        m = importlib.util.module_from_spec(spec)
        sys.modules["appva"] = m
        spec.loader.exec_module(m)
    return (importlib.import_module("appva.classify"), importlib.import_module("appva.slf_profiles"),
            importlib.import_module("appva.wind"))


def _app_frames(t):
    """Die Bilder der Live-Karte vor einem Profil: alle 2 h bis zum letzten Bild <= t."""
    t0 = t.replace(minute=0, second=0, microsecond=0)
    t0 -= timedelta(hours=t0.hour % APP_STEP_H)
    n = int(APP_SER_DAYS * 24 / APP_STEP_H)
    return [t0 - timedelta(hours=APP_STEP_H * k) for k in range(n, -1, -1)]


def _filter_pro(src, dst, keep):
    """Nur die .pro-Zeitpunkte in `keep` behalten (die Saison-.pro ist stündlich und gross)."""
    with open(src) as f, open(dst, "w") as o:
        in_data, on = False, True
        for line in f:
            if not in_data:
                o.write(line)
                in_data = line.strip() == "[DATA]"
                continue
            if line.startswith("0500,"):
                try:
                    on = datetime.strptime(line.split(",")[1].strip(), "%d.%m.%Y %H:%M:%S") in keep
                except (ValueError, IndexError):
                    on = False
            if on:
                o.write(line)


def app_digest(app_dir, pro_path, run, wp_json, want):
    """Die Kartenklasse genau wie die App: Digest-Metriken je 2-h-Bild mit dem aktuellen
    classify.assess_ski_quality, dazu Windindex (wind.apply), Nachtfrost (refrozen_series),
    Sonnenharsch (sun_crust_series) und classify_ski6 über slf_profiles.model_class.
    Je Profilzeit: {"m": Metriken, "k6", "mod" (7 Klassen), "label" (18er-Label), "ser"}."""
    C, SP, W = _load_app(app_dir)
    mets = list(dict.fromkeys(list(SP.CAL_METS) + ["drift_load", "wind_scour"] + EV_EXTRA))
    fr_by = {t: _app_frames(datetime.fromisoformat(t)) for t in want}
    keep = {f for fs in fr_by.values() for f in fs}
    tmp = str(pro_path) + ".app.pro"
    _filter_pro(pro_path, tmp, keep)
    try:
        recs = {r["dt"]: r for r in C.parse_pro(tmp)}
    finally:
        os.remove(tmp)
    qs = {}
    for f in keep:
        r = recs.get(f)
        qs[f] = C.assess_ski_quality(r) if r is not None and r.get("n") else {"label": "no_snow"}
    hourly = None
    if wp_json and Path(wp_json).exists():
        hourly = json.loads(Path(wp_json).read_text()).get("hourly")
    out = {}
    for t, frs in fr_by.items():
        met = np.array([[float(qs[f].get(k, 0.0) or 0.0) for k in mets] for f in frs], np.float32)
        met[:, mets.index("drift_load")] = 0.0
        met[:, mets.index("wind_scour")] = 0.0
        if hourly:
            W.apply([run], {run["id"]: (met,)}, frs, {run["wp"]: hourly}, mets)
        met[:, mets.index("refrozen")] = C.refrozen_series(frs, met[:, mets.index("surface_lw")])
        met[:, mets.index("sun_crust")] = C.sun_crust_series(frs, met[:, mets.index("top_lw")],
                                                             met[:, mets.index("total_hs_cm")])
        m = {k: float(met[-1, i]) for i, k in enumerate(mets)}
        k6 = int(SP.model_class(m))
        out[t] = {"m": {k: round(m[k], 3) for k in SP.CAL_METS}, "k6": k6, "mod": SP.SKI6_CAT.get(k6, "hard"),
                  "label": qs[frs[-1]].get("label"), "frame": frs[-1].isoformat(), "wind": bool(hourly),
                  "ser": {"dt_h": float(APP_STEP_H),
                          "top_lw": [round(float(v), 2) for v in met[:, mets.index("top_lw")]],
                          "hs": [round(float(v), 1) for v in met[:, mets.index("total_hs_cm")]]},
                  "ev": _ev_series(met, mets)}
    return out


# Zusatz für die Ereignis-Engine (Skiklassen, ski_engine.py): weitere App-Metriken am letzten Bild und
# 6-h-Reihen über die APP_SER_DAYS Tage vor dem Profil (Höchstwert bzw. letzter Wert je 6 h).
EV_EXTRA = ["surface_hardness", "dens_0_20", "sh_surface", "powder_dd", "weak_layer_depth_cm"]
EV_MAX = ["top_lw", "surface_lw", "wind_scour"]
EV_LAST = ["total_hs_cm", "powder_depth_cm", "surface_density", "crust_thick_cm", "soft_top_cm", "mf_base_cm",
           "refrozen", "powder_facet", "drift_load", "sun_crust", "surface_hardness", "dens_0_20"]
EV_SLOT_H = 6


def _ev_series(met, mets):
    """{"last": {Metrik: Wert am letzten Bild}, Metrik: [6-h-Werte, ältester zuerst]}; das letzte Fenster
    endet am letzten Bild."""
    k = int(EV_SLOT_H / APP_STEP_H)
    n = met.shape[0]
    ends = list(range(n - 1, -1, -k))[::-1]
    ev = {"slot_h": EV_SLOT_H, "last": {m: round(float(met[-1, mets.index(m)]), 3) for m in EV_EXTRA}}
    for m in EV_MAX:
        j = mets.index(m)
        ev[m] = [round(float(met[max(0, e - k + 1):e + 1, j].max()), 2) for e in ends]
    for m in EV_LAST:
        j = mets.index(m)
        ev[m] = [round(float(met[e, j]), 2) for e in ends]
    return ev


def weather_slots(smet_path, times, aspect, slope, days=APP_SER_DAYS, slot_h=EV_SLOT_H):
    """Wetter am Hang in 6-h-Fenstern über `days` Tage vor jedem Zeitpunkt (ältestes zuerst, letztes endet
    bei t): Schnee und Regen (mm Wasser), Luft max/min (°C), Wind max (m/s), Wind in den Hang (Lee > 0),
    Einstrahlung (MJ/m², horizontal), Feuchte im Mittel. {Zeit-ISO: {Grösse: [Werte]}}."""
    import bisect
    ts, c = _read_smet(smet_path)
    if not ts:
        return {}
    TA, RH, VW, DW = c.get("TA"), c.get("RH"), c.get("VW"), c.get("DW")
    P, PH, IS = c.get("PSUM"), c.get("PSUM_PH"), c.get("ISWR")
    n_sl = int(days * 24 / slot_h)
    out = {}
    for t in times:
        k = bisect.bisect_right(ts, t)
        if k == 0:
            continue
        f = {q: [] for q in ("snow", "rain", "ta_max", "ta_min", "vw_max", "lee", "iswr", "rh")}
        for s_ in range(n_sl, 0, -1):
            i1 = k - (s_ - 1) * slot_h
            i0 = max(0, i1 - slot_h)
            rng = range(max(0, i0), max(0, i1))
            p = [(P[i] or 0.0) if P else 0.0 for i in rng]
            ph = [(PH[i] or 0.0) if PH else 0.0 for i in rng]
            ta = [TA[i] - 273.15 for i in rng if TA and TA[i] is not None]
            vw = [VW[i] for i in rng if VW and VW[i] is not None]
            lee = [_wind_on_slope(VW[i], DW[i], aspect, slope) for i in rng if VW and DW and VW[i] is not None and DW[i] is not None]
            sw = [IS[i] for i in rng if IS and IS[i] is not None]
            rh = [RH[i] for i in rng if RH and RH[i] is not None]
            f["snow"].append(round(sum(a * (1 - b) for a, b in zip(p, ph)), 1))
            f["rain"].append(round(sum(a * b for a, b in zip(p, ph)), 1))
            f["ta_max"].append(round(max(ta), 1) if ta else None)
            f["ta_min"].append(round(min(ta), 1) if ta else None)
            f["vw_max"].append(round(max(vw), 1) if vw else None)
            f["lee"].append(round(sum(lee) / len(lee), 1) if lee else None)
            f["iswr"].append(round(sum(sw) * 3600 / 1e6, 2) if sw else None)
            f["rh"].append(round(sum(rh) / len(rh), 2) if rh else None)
        out[t.isoformat()] = f
    return out


def _run(args):
    """Ein SNOWPACK-Lauf + Auslesen; läuft im Worker-Prozess."""
    model_dir, ini, end, run_dir, want = args[:5]
    app_dir, run, wp_json = (args[5:8] + (None, None, None))[:3]
    sys.path.insert(0, model_dir)
    from variant_a import snowpack_runner
    name, rc, err = snowpack_runner._run_one((ini, end))
    res, app = {}, {}
    if rc == 0:
        pros = list(Path(run_dir).glob("*.pro"))
        if pros:
            try:
                diag = {}
                res = read_pro_at(pros[0], [datetime.fromisoformat(t) for t in want], diag)
                if diag.get("miss"):
                    err = (err or "") + f" MISSING {json.dumps(diag)}"
            except Exception as e:
                rc, err = -2, f"read failed: {type(e).__name__}: {e}"
            if app_dir and rc == 0:
                try:
                    app = app_digest(app_dir, pros[0], run, wp_json, want)
                except Exception as e:                   # Zusatz, kein Abbruch
                    import traceback
                    app = {"_error": f"{type(e).__name__}: {e} | " + traceback.format_exc()[-600:]}
            # Diagnose: wo endet die .pro? (früher Abbruch ohne Fehlercode)
            last = None
            with open(pros[0]) as f:
                for line in f:
                    if line.startswith("0500,"):
                        last = line.split(",")[1].strip()
            try:
                last_dt = datetime.strptime(last, "%d.%m.%Y %H:%M:%S") if last else None
            except ValueError:
                last_dt = None
            if last_dt and last_dt < datetime.fromisoformat(end[:10]) - timedelta(days=2):
                err = f"EARLY_END {last_dt:%Y-%m-%d %H:%M} | " + _smet_info(Path(ini).stem) + " | " + _rerun_tail(ini, end)
    shutil.rmtree(run_dir, ignore_errors=True)
    return Path(ini).stem, rc, err, {k.isoformat(): v for k, v in res.items()}, app


def main(a):
    model_dir = str(Path(a.model_dir).resolve())
    sys.path.insert(0, model_dir)
    from variant_a import config, subregions, matrix, forcing, snowpack_runner
    from variant_a.community import Obs, match
    # Rückrechnung: immer das Archiv der Vorhersagen. Endet der Lauf weniger als 5 Tage vor heute,
    # nähme die App den Live-Endpunkt, der nur ~3 Monate zurückreicht (laufender Winter ab 1.9. scheitert).
    forcing._recent = lambda end_iso: False

    s0 = datetime.strptime(a.start, "%Y-%m-%d") if a.start else datetime(a.season, 9, 1)
    s1 = datetime.strptime(a.end, "%Y-%m-%d") if a.end else datetime(a.season + 1, 7, 1)
    t0 = time.time()
    grid = subregions.load_national_grid()
    wps_all = matrix.weather_points(grid)
    runs_all = matrix.matrix_runs(wps_all)
    by_wp = {}
    for r in runs_all:
        by_wp.setdefault(r["wp"], []).append(r)
    # Zuordnung gegen ALLE Wetterpunkte (wie live), danach nur die dieser Subregion behalten:
    # ein Profil an einer Subregionsgrenze landet so genau in einer Subregion
    wps = [w for w in wps_all if not a.tile or w["tile"] == a.tile]
    tile_wp = {w["id"] for w in wps}
    runs = [r for r in runs_all if r["wp"] in tile_wp]

    # Profile -> Hänge
    targets, n_prof, n_unmatched = {}, 0, 0
    for line in open(a.profiles, encoding="utf-8"):
        p = json.loads(line)
        if not p.get("t") or p.get("lat") is None:
            continue
        t = datetime.fromisoformat(p["t"])
        if not (s0 <= t <= s1):
            continue
        n_prof += 1
        o = Obs(rid=p["id"], uid="slf", kind="profile", lat=p["lat"], lon=p["lon"], t=t,
                elev=p.get("elev"), aspect=p.get("aspect"), slope=p.get("slope"))
        m = match(o, wps_all, by_wp)
        if m is None:
            n_unmatched += 1
            continue
        w, run = m
        if w["id"] not in tile_wp:            # gehört zu einer anderen Subregion
            n_prof -= 1
            continue
        targets.setdefault(run["id"], []).append((p["id"], t))
    # Gelände je Profil (terrain_points.py) und Lauf-Modus des Experiments
    ter = json.load(open(a.terrain)) if a.terrain and Path(a.terrain).exists() else {}
    xp = json.load(open(Path(__file__).resolve().parent / "experiments" / "experiments.json")).get(a.experiment, {})
    mode = xp.get("run_mode")
    if mode and not ter:
        raise SystemExit(f"Experiment {a.experiment} (run_mode {mode}) braucht --terrain")
    by_rid = {r["id"]: r for r in runs}
    if mode == "horizon":
        # ein Lauf je Profil: der zugeordnete virtuelle Hang, aber mit dem Horizont des Profilorts
        # (MeteoIO-Filter SHADE, Baustein horizon_shade). Ohne Gelände-Werte fällt das Profil weg.
        nt, extra = {}, []
        for rid, lst in targets.items():
            for pid, t in lst:
                tp = ter.get(pid)
                if not tp:
                    continue
                nid = f"{rid}_h{len(extra)}"
                extra.append({**by_rid[rid], "id": nid, "horizon": tp["hor"]})
                nt[nid] = [(pid, t)]
        runs, targets = runs + extra, nt
        print(f"run_mode horizon: {len(extra)} Läufe je Profil mit eigenem Horizont", flush=True)
    elif mode == "north":
        # Nordhang gleicher Höhe und Neigung (wie die Karte beschattete Zellen mischt), nur für Profile,
        # deren Gelände am Profiltag mindestens north_min der direkten Sonne wegnimmt
        thr = float(xp.get("north_min", 0.2))
        idx = {(r["wp"], r["elev"], r["slope"], r["aspect"]): r["id"] for r in runs}
        nt = {}
        for rid, lst in targets.items():
            r = by_rid[rid]
            for pid, t in lst:
                b = ((ter.get(pid) or {}).get("sun") or {}).get("blocked")
                nid = idx.get((r["wp"], r["elev"], r["slope"], 0.0)) if r["slope"] else rid
                if b is None or b < thr or nid is None:
                    continue
                nt.setdefault(nid, []).append((pid, t))
        targets = nt
        print(f"run_mode north: {sum(map(len, nt.values()))} Profile auf {len(nt)} Nordhängen", flush=True)
    sel = [r for r in runs if r["id"] in targets]
    if a.max_runs:
        sel = sel[:a.max_runs]
    sel_wp = {r["wp"] for r in sel}
    wps_sel = [w for w in wps if w["id"] in sel_wp]
    print(f"{n_prof} Profile im Zeitraum, {n_prof - n_unmatched} einem Hang zugeordnet -> "
          f"{len(sel)} Hänge an {len(wps_sel)} Wetterpunkten (von {len(runs)} Hängen gesamt)", flush=True)
    st = {"experiment": a.experiment, "season": a.season, "tile": a.tile, "profiles_in_period": n_prof,
          "profiles_matched": n_prof - n_unmatched, "slopes": len(sel), "weather_points": len(wps_sel),
          "slopes_total_matrix": len(runs)}
    if not sel:
        Path(a.out).write_text("")
        _stats(a, st)
        return

    # Antrieb: ab Saisonstart (since) bis Saisonende
    tf = time.time()
    used = forcing.build_forcing_matrix(wps_sel, sel, s1.strftime("%Y-%m-%d"), (s1, s1), since=s0)
    t_forcing = time.time() - tf
    if a.forcing_only:
        st.update({"forcing_ok": len(used), "forcing_sources": _count(used.values()),
                   "t_forcing_s": round(t_forcing)})
        print(f"nur Antrieb: {len(used)}/{len(wps_sel)} Wetterpunkte in {t_forcing:.0f}s")
        _stats(a, st)
        return
    sel = [r for r in sel if r["wp"] in used]
    print(f"Antrieb {len(used)}/{len(wps_sel)} Wetterpunkte in {t_forcing:.0f}s: "
          + ", ".join(f"{k}:{v}" for k, v in sorted(_count(used.values()).items())), flush=True)

    gh_day = datetime(a.season, *map(int, a.ground_heat_day.split("-")))
    print(f"Bodenwärme (GEO_HEAT) für den ganzen Lauf: {snowpack_runner.ground_heat(gh_day)} W/m2 "
          f"(Stand {gh_day:%d.%m.%Y})", flush=True)
    base = config.WORK_DIR / "hindcast"
    sno_dir, ini_dir, runs_dir = base / "sno", base / "ini", base / "runs"
    for d in (sno_dir, ini_dir, runs_dir):
        d.mkdir(parents=True, exist_ok=True)
    meteo_dir = config.WORK_DIR / "meteo"
    jobs = []
    for r in sel:
        if r.get("horizon"):
            hf = ini_dir / f"{r['id']}_hor.dat"
            hf.write_text("".join(f"*\t{k * 10}\t{max(0.0, h):.2f}\n" for k, h in enumerate(r["horizon"])))
            r["horizon_file"] = str(hf)
        snowpack_runner.write_sno(r, sno_dir, s0.date().isoformat(), bare=True)
        # Live schreibt jeder Zyklus GEO_HEAT neu (Herbst ~12 W/m2, Winter ~2-3). Ein Hindcast-Lauf
        # über die ganze Saison hat nur EINEN Wert: der vom ground_heat_day (Default 1.12., ~3.3 W/m2),
        # nicht der vom Saisonstart (12 W/m2 den ganzen Winter wäre viel zu viel).
        snowpack_runner.write_ini(r, ini_dir, sno_dir, meteo_dir, runs_dir, 0.0, a.step_h, day=gh_day)
        want = sorted({t.isoformat() for _, t in targets[r["id"]]})
        jobs.append((model_dir, str(ini_dir / f"{r['id']}.ini"), s1.strftime("%Y-%m-%dT%H:%M"),
                     str(runs_dir / r["id"]), want,
                     str(Path(a.app_dir).resolve()) if a.app_dir else None,
                     {k: r.get(k) for k in ("id", "wp", "elev", "slope", "aspect")},
                     str(meteo_dir / f"{r['wp']}.json")))

    ts = time.time()
    n_ok, fails, n_written, early_end = 0, [], 0, []
    wp_cache, n_wx_fail, n_app_fail = {}, 0, 0
    by_id = {r["id"]: r for r in sel}
    wp_by_id = {w["id"]: w for w in wps_all}
    with open(a.out, "w", encoding="utf-8") as fo, \
            ProcessPoolExecutor(max_workers=a.workers or os.cpu_count() or 4) as ex:
        futs = [ex.submit(_run, j) for j in jobs]
        for k, fu in enumerate(as_completed(futs), 1):
            rid, rc, err, res, app = fu.result()
            if app.get("_error"):
                n_app_fail += 1
                if n_app_fail <= 3:
                    print(f"  App-Digest {rid}: {app['_error']}", flush=True)
            if rc != 0:
                fails.append((rid, err))
                continue
            n_ok += 1
            if err and ("EARLY_END" in err or "MISSING" in err):
                early_end.append((rid, err))
            r = by_id[rid]
            try:
                if r["wp"] not in wp_cache:
                    wj = meteo_dir / f"{r['wp']}.json"
                    wp_cache[r["wp"]] = json.loads(wj.read_text()).get("hourly") if wj.exists() else None
                wpr = wp_by_id.get(r["wp"]) or {}
                ll = _lv_to_wgs(wpr["e"], wpr["n"]) if os.environ.get("CRUST_FEATURES") == "1" and \
                    wpr.get("e") is not None and wpr.get("n") is not None else None
                wx = weather_features(meteo_dir / f"{rid}.smet", wp_cache[r["wp"]], [t for _, t in targets[rid]],
                                      r.get("aspect"), r.get("slope"), ll)
            except Exception as e:                       # Wetter-Merkmale sind Zusatz, kein Abbruch
                n_wx_fail += 1
                if n_wx_fail <= 3:
                    print(f"  Wetter-Merkmale {rid}: {type(e).__name__}: {e}", flush=True)
                wx = {}
            wsl = {}
            try:
                wsl = weather_slots(meteo_dir / f"{rid}.smet", [t for _, t in targets[rid]], r.get("aspect"), r.get("slope"))
            except Exception as e:                       # Zusatz, kein Abbruch
                if n_wx_fail <= 3:
                    print(f"  Wetter-Reihen {rid}: {type(e).__name__}: {e}", flush=True)
            tfe = {}
            if ter:
                try:
                    sm = _read_smet(meteo_dir / f"{rid}.smet")
                    for pid, t in targets[rid]:
                        tfe[pid] = terrain_features(sm, ter.get(pid), [t]).get(t.isoformat())
                except Exception as e:                   # Zusatz, kein Abbruch
                    print(f"  Gelände-Merkmale {rid}: {type(e).__name__}: {e}", flush=True)
            for pid, t in targets[rid]:
                prof = res.get(t.isoformat())
                if prof is None:
                    continue
                if pid.startswith("sf_") and prof.get("layers") and prof.get("hs"):
                    # Oberflächen-Ziele: nur die obersten 60 cm (sonst wird die Ausgabe sehr gross)
                    prof = {**prof, "layers": [L for L in prof["layers"] if L.get("top", 0) >= prof["hs"] - 60]}
                n_written += 1
                fo.write(json.dumps({"profile_id": pid, "experiment": a.experiment, "season": a.season, "run": rid, "wp": r["wp"], "tile": r["tile"],
                                     "run_elev": r["elev"], "run_slope": r["slope"], "run_aspect": r["aspect"],
                                     "forcing": used.get(r["wp"]), "model": prof,
                                     "wx": wx.get(t.isoformat()), "app": app.get(t.isoformat()), "wxs": wsl.get(t.isoformat()),
                                     "terrain": tfe.get(pid)}) + "\n")
            if k % 25 == 0 or k == len(jobs):
                el = time.time() - ts
                print(f"  SNOWPACK {k}/{len(jobs)} ({n_ok} ok) {el:.0f}s, ~{el / k * (len(jobs) - k):.0f}s übrig",
                      flush=True)
    t_snow = time.time() - ts
    days = (s1 - s0).days
    print(f"SNOWPACK {n_ok}/{len(jobs)} Hänge in {t_snow:.0f}s "
          f"= {t_snow / max(1, len(jobs)) / max(1, days) * 1000:.1f} ms pro Hang und Tag "
          f"({a.workers or os.cpu_count()} Prozesse)")
    for rid, e in fails[:5]:
        print("  FAIL", rid, (e or "").strip()[:200])
    early = [(rid, e) for rid, e in early_end]
    if early:
        print(f"  DIAGNOSE: {len(early)} Läufe mit frühem Ende oder fehlenden Zeitpunkten; Beispiele:")
        for rid, e in early[:3]:
            print("   ", rid, e.replace("\n", " / ")[:1500])
    st.update({"forcing_ok": len(used), "forcing_sources": _count(used.values()), "runs": len(jobs),
               "runs_ok": n_ok, "runs_failed": len(fails), "app_digest_failed": n_app_fail, "runs_early_end": len(early_end), "fail_examples": [f"{r}: {(e or '')[:160]}" for r, e in fails[:5]],
               "profiles_with_model": n_written, "days": days, "t_forcing_s": round(t_forcing),
               "t_snowpack_s": round(t_snow), "t_total_s": round(time.time() - t0),
               "ms_per_slope_day": round(t_snow / max(1, len(jobs)) / max(1, days) * 1000, 2),
               "workers": a.workers or os.cpu_count()})
    _stats(a, st)
    print(f"[timing] forcing={t_forcing:.0f}s snowpack={t_snow:.0f}s total={time.time() - t0:.0f}s "
          f"runs={len(jobs)} days={days}")


def _stats(a, st):
    if a.stats:
        Path(a.stats).write_text(json.dumps(st, indent=1))


def _count(xs):
    c = {}
    for x in xs:
        c[x] = c.get(x, 0) + 1
    return c


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--profiles", required=True)
    ap.add_argument("--season", type=int, required=True, help="Startjahr, 2025 = Winter 2025/26")
    ap.add_argument("--start", help="Laufbeginn (YYYY-MM-DD), Default 1.9.; später, wenn das Wettermodell erst später im Archiv liegt")
    ap.add_argument("--end", help="Ende (YYYY-MM-DD), Default 1.7. des Folgejahres")
    ap.add_argument("--tile", type=int, help="nur diese Subregion (2-8)")
    ap.add_argument("--step-h", type=float, default=6.0, help="Stunden zwischen Modellprofilen")
    ap.add_argument("--max-runs", type=int, help="höchstens so viele Hänge (Test)")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats", help="Kontrollzahlen als JSON")
    ap.add_argument("--experiment", default="baseline", help="Name des Experiments (nur zur Kennzeichnung)")
    ap.add_argument("--ground-heat-day", default="12-01", help="MM-DD: Datum, dessen GEO_HEAT für den ganzen Lauf gilt")
    ap.add_argument("--forcing-only", action="store_true", help="nur Antrieb holen (Cache füllen), kein SNOWPACK")
    ap.add_argument("--terrain", help="Gelände je Profil (terrain_points.py): Merkmale + run_mode horizon/north")
    ap.add_argument("--app-dir", help="aktueller App-Stand (main): Kartenklasse classify_ski6 je Profil mitschreiben")
    main(ap.parse_args())
