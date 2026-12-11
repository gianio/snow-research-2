#!/usr/bin/env python3
"""SNOWPACK an den IMIS-Schneestationen, Stunde für Stunde gegen die Messung (Vorschläge 6 und 9).

Je IMIS-Station (Typ SNOW_FLAT, misst Schneehöhe HS und Infrarot-Oberflächentemperatur TSS):
  * ein Pseudo-Wetterpunkt an der Station (ICON-Antrieb genau wie die App: forcing.build_forcing_matrix,
    auf die Stationshöhe gerechnet) und ein flacher Lauf ab blankem Boden am Saisonbeginn;
  * SNOWPACK schreibt die Zeitreihe (.met) stündlich: modellierte Oberflächentemperatur und Schneehöhe;
  * dazu die ICON-Schneehöhe (Open-Meteo snow_depth an der Station) als Nachbau ohne SNOWPACK.
Ausgabe JSONL, eine Zeile je Station: Stundenreihen Modell (tss, hs), Messung (tss, hs, ta),
ICON-Bewölkung und -Schneehöhe. Die Auswertung macht station_report.py.

  python hindcast/station_run.py --model-dir model --obs obs/obs_hist.npz --season 2024 \
      --start 2024-09-01 --end 2025-07-01 --chunk 0/4 --experiment c_kt_p120 --out out/st.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import obs_hist as OH  # noqa: E402

ICON_MODELS = ("icon_d2", "icon_seamless")


def stations(D, season_t0, season_t1, chunk):
    """IMIS-Flachfeldstationen mit TSS und HS in mindestens 30 % der Winterstunden."""
    t0 = D["t0"]
    k0 = max(0, int((season_t0 - t0).total_seconds() // 3600))
    k1 = min(D["data"].shape[2], int((season_t1 - t0).total_seconds() // 3600))
    iq_tss, iq_hs = D["qs"].index("tss"), D["qs"].index("hs")
    iq_lw = D["qs"].index("ilwr") if "ilwr" in D["qs"] else None
    out = []
    for i, code in enumerate(D["code"]):
        # SwissMetNet ab 1000 m mit gemessener Langwelle: Antrieb (Langwelle) prüfen
        if D["net"][i] == "SMN" and iq_lw is not None and float(D["elev"][i]) >= 1000 \
                and np.isfinite(D["data"][i, iq_lw, k0:k1]).mean() >= 0.3:
            out.append(i)
            continue
        if D["net"][i] != "IMIS" or D["type"][i] != "SNOW_FLAT":
            continue
        tss = D["data"][i, iq_tss, k0:k1]
        hs = D["data"][i, iq_hs, k0:k1]
        if np.isfinite(tss).mean() < 0.3 or np.isfinite(hs).mean() < 0.3:
            continue
        out.append(i)
    j, n = (int(x) for x in chunk.split("/"))
    return [i for k, i in enumerate(out) if k % n == j]


# Spalten der SNOWPACK-.met (Anfang des Namens, klein geschrieben)
MET_COLS = {"tss": ("modeled surface temperature", "modelled surface temperature"),
            "hs": ("modelled snow depth", "modeled snow depth"), "ta": ("air temperature",),
            "ilwr": ("incoming longwave radiation",), "olwr": ("outgoing longwave radiation",),
            "iswr": ("incoming shortwave radiation",), "rswr": ("reflected shortwave radiation",),
            "albedo": ("modelled surface albedo",), "qs": ("sensible heat",), "ql": ("latent heat",),
            "hn24": ("height of new snow hn",), "hn72": ("3d sum of daily height of new snow",),
            "swe": ("swe (of snowpack)",), "hoar": ("surface hoar size",), "lwc": ("liquid water content (of snowpack)",),
            "crust": ("crust thickness",), "melt": ("melted mass",), "refreeze": ("refrozen mass",),
            "t1": ("temperature 1 (modelled)",), "t2": ("temperature 2 (modelled)",), "t3": ("temperature 3 (modelled)",),
            "t4": ("temperature 4 (modelled)",), "t5": ("temperature 5 (modelled)",)}
# Feste Positionen der Modell-Temperaturen: 25/50/100 cm über Boden (wie IMIS TS25/50/100), 10/20 cm unter der Oberfläche
FIXED_POSITIONS = "0.25 0.5 1.0 -0.1 -0.2"
OBS_Q = ("tss", "hs", "ta", "vw", "ilwr", "ts25", "ts50", "ts100", "rswr")


def read_met(path):
    """{'time': [...], 'tss': [...], 'hs': [...], 'ta': [...]} aus der SNOWPACK-.met."""
    names, rows, in_data = None, [], False
    for line in open(path):
        if not in_data:
            if line.startswith("ID,Date") and names is None:   # die zweite ID,Date-Zeile sind die Einheiten
                names = line.rstrip("\n").split(",")
            in_data = line.strip() == "[DATA]"
            continue
        c = line.rstrip("\n").split(",")
        if len(c) > 2:
            rows.append(c)
    if not names:
        return {}

    def col(*name_parts):
        j = next((k for k, n in enumerate(names) for part in name_parts if n.strip().lower().startswith(part)), None)
        if j is None:
            return [None] * len(rows)
        out = []
        for r in rows:
            try:
                v = float(r[j])
                out.append(None if v <= -998 else v)
            except (ValueError, IndexError):
                out.append(None)
        return out
    def _t(x):
        x = x.strip()
        for f in ("%d.%m.%Y %H:%M:%S", "%d.%m.%Y %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M"):
            try:
                return datetime.strptime(x, f).strftime("%Y-%m-%dT%H:%M")
            except ValueError:
                pass
        return None
    times = [_t(r[1]) for r in rows]
    out = {"time": times, "names": [n.strip() for n in names]}
    for k, parts in MET_COLS.items():
        out[k] = col(*parts)
    return out


def _run(args):
    model_dir, ini, end, run_dir = args
    sys.path.insert(0, model_dir)
    from variant_a import snowpack_runner
    name, rc, err = snowpack_runner._run_one((ini, end))
    # PROF_WRITE ist hier aus (nur die .met zählt); der Runner der App wertet
    # "exited 0 but wrote no .pro" als Fehler -1, für uns ist das ein ganzer Lauf
    if rc == -1 and "no .pro" in (err or ""):
        rc, err = 0, ""
    met = {}
    if rc == 0:
        mets = list(Path(run_dir).glob("*.met"))
        if mets:
            try:
                met = read_met(mets[0])
            except Exception as e:
                rc, err = -2, f"met read failed: {type(e).__name__}: {e}"
        else:
            rc, err = -3, "keine .met"
    shutil.rmtree(run_dir, ignore_errors=True)
    return Path(ini).stem, rc, (err or "")[-300:], met


def icon_snow_depth(sts, D, s0, s1):
    """ICON-Schneehöhe (m -> cm) an den Stationen, Open-Meteo Historical Forecast; je Modell eine Reihe."""
    import requests
    out = {}
    for k in range(0, len(sts), 20):
        part = sts[k:k + 20]
        q = {"latitude": ",".join(f"{D['lat'][i]:.4f}" for i in part),
             "longitude": ",".join(f"{D['lon'][i]:.4f}" for i in part),
             "hourly": "snow_depth", "models": ",".join(ICON_MODELS), "timezone": "UTC",
             "start_date": s0.strftime("%Y-%m-%d"), "end_date": (s1 - timedelta(days=1)).strftime("%Y-%m-%d")}
        js = None
        for attempt in range(5):
            try:
                r = requests.get("https://historical-forecast-api.open-meteo.com/v1/forecast", params=q, timeout=180)
                if r.status_code == 200:
                    js = r.json()
                    break
                print(f"  ICON snow_depth HTTP {r.status_code}: {r.text[:160]}", flush=True)
            except Exception as e:
                print(f"  ICON snow_depth {type(e).__name__}", flush=True)
            time.sleep(20 * (attempt + 1))
        if js is None:
            continue
        js = js if isinstance(js, list) else [js]
        for i, d in zip(part, js):
            h = d.get("hourly") or {}
            out[D["code"][i]] = {"time": h.get("time") or [],
                                 **{m: [None if v is None else round(100 * v, 1) for v in (h.get(f"snow_depth_{m}") or [])]
                                    for m in ICON_MODELS}}
        time.sleep(2)
    return out


def main(a):
    model_dir = str(Path(a.model_dir).resolve())
    sys.path.insert(0, model_dir)
    from variant_a import config, forcing, snowpack_runner
    forcing._recent = lambda end_iso: False
    D = OH.load(a.obs)
    s0 = datetime.strptime(a.start, "%Y-%m-%d")
    s1 = datetime.strptime(a.end, "%Y-%m-%d")
    sel = stations(D, datetime(a.season, 11, 1), datetime(a.season + 1, 5, 1), a.chunk)
    print(f"{len(sel)} IMIS-Stationen in Teil {a.chunk}: " + ", ".join(D["code"][i] for i in sel), flush=True)
    wps, runs = [], []
    for i in sel:
        c = D["code"][i]
        w = {"id": f"st{c}", "lat": float(D["lat"][i]), "lon": float(D["lon"][i]), "ref_elev": float(D["elev"][i]),
             "e": 0.0, "n": 0.0, "terrain": [float(D["elev"][i])] * 2, "bands": [float(D["elev"][i])], "tile": 0}
        wps.append(w)
        runs.append({"id": f"st{c}_F", "wp": w["id"], "lat": w["lat"], "lon": w["lon"], "elev": w["ref_elev"],
                     "band_i": 0, "tile": 0, "slope": 0.0, "aspect": 0.0, "slope_c": "F", "aspect_k": -1})
    t0 = time.time()
    used = forcing.build_forcing_matrix(wps, runs, s1.strftime("%Y-%m-%d"), (s1, s1), since=s0)
    print(f"Antrieb {len(used)}/{len(wps)} in {time.time() - t0:.0f}s", flush=True)
    icon = {} if a.no_icon else icon_snow_depth(sel, D, s0, s1)
    print(f"ICON-Schneehöhe für {len(icon)} Stationen", flush=True)
    gh_day = datetime(a.season, 12, 1)
    base = config.WORK_DIR / "stations"
    sno_dir, ini_dir, runs_dir = base / "sno", base / "ini", base / "runs"
    for d in (sno_dir, ini_dir, runs_dir):
        d.mkdir(parents=True, exist_ok=True)
    meteo_dir = config.WORK_DIR / "meteo"
    jobs = []
    for r in runs:
        if r["wp"] not in used:
            continue
        snowpack_runner.write_sno(r, sno_dir, s0.date().isoformat(), bare=True)
        snowpack_runner.write_ini(r, ini_dir, sno_dir, meteo_dir, runs_dir, 0.0, 24, day=gh_day)
        f = ini_dir / f"{r['id']}.ini"
        txt = f.read_text()
        txt = txt.replace("PROF_WRITE = TRUE", "PROF_WRITE = FALSE")
        txt = txt.replace("TS_WRITE = FALSE", "TS_WRITE = TRUE\nTS_FORMAT = MET\nTS_DAYS_BETWEEN = 0.041666667\nTS_START = 0.0")
        if "[SnowpackAdvanced]" in txt:
            txt = txt.replace("[SnowpackAdvanced]", f"[SnowpackAdvanced]\nFIXED_POSITIONS = {FIXED_POSITIONS}", 1)
        else:
            txt += f"\n[SnowpackAdvanced]\nFIXED_POSITIONS = {FIXED_POSITIONS}\n"
        f.write_text(txt)
        jobs.append((model_dir, str(f), s1.strftime("%Y-%m-%dT%H:%M"), str(runs_dir / r["id"])))
    hours = [(s0 + timedelta(hours=k)).strftime("%Y-%m-%dT%H:%M") for k in range(int((s1 - s0).total_seconds() // 3600))]
    k0 = int((s0 - D["t0"]).total_seconds() // 3600)
    iq = {q: D["qs"].index(q) for q in OBS_Q if q in D["qs"]}
    n_ok, fails = 0, []
    ts = time.time()
    with open(a.out, "w") as fo, ProcessPoolExecutor(max_workers=a.workers or os.cpu_count() or 4) as ex:
        futs = [ex.submit(_run, j) for j in jobs]
        for k, fu in enumerate(as_completed(futs), 1):
            rid, rc, err, met = fu.result()
            if rc != 0 or not met.get("time"):
                fails.append((rid, rc, err))
                continue
            n_ok += 1
            if n_ok == 1:   # Diagnose: Spalten der .met und Füllgrad
                nn = lambda v: sum(x is not None for x in v)
                print(f"  .met-Spalten: {met.get('names')}", flush=True)
                print(f"  .met {rid}: {len(met['time'])} Zeilen, tss {nn(met['tss'])}, hs {nn(met['hs'])}, "
                      f"erste Zeit {met['time'][0] if met['time'] else None}", flush=True)
            code = rid[2:-2]
            i = D["code"].index(code)
            pos = {t: j for j, t in enumerate(met["time"])}
            mod = {k: [met[k][pos[t]] if t in pos else None for t in hours] for k in MET_COLS}
            mod_tss, mod_hs = mod["tss"], mod["hs"]

            def obs(q):
                if q not in iq:
                    return [None] * len(hours)
                v = D["data"][i, iq[q], max(0, k0):max(0, k0) + len(hours)].astype(float)
                return [None if not np.isfinite(x) else round(float(x), 2) for x in v] + [None] * (len(hours) - len(v))
            cc = None
            wj = meteo_dir / f"st{code}.json"
            if wj.exists():
                hh = json.loads(wj.read_text()).get("hourly") or {}
                p = {t: j for j, t in enumerate(hh.get("time") or [])}
                ccs = hh.get("cloud_cover") or []
                cc = [ccs[p[t]] if t in p and p[t] < len(ccs) else None for t in hours]
            ic = icon.get(code) or {}
            ip = {t: j for j, t in enumerate(ic.get("time") or [])}
            icon_hs = {m: [(ic.get(m) or [])[ip[t]] if t in ip and ip[t] < len(ic.get(m) or []) else None for t in hours]
                       for m in ICON_MODELS}
            fo.write(json.dumps({"station": code, "experiment": a.experiment, "season": a.season,
                                 "elev": float(D["elev"][i]), "lat": float(D["lat"][i]), "lon": float(D["lon"][i]),
                                 "t0": hours[0], "mod_tss": mod_tss, "mod_hs": mod_hs,
                                 "obs_tss": obs("tss"), "obs_hs": obs("hs"), "obs_ta": obs("ta"), "obs_vw": obs("vw"),
                                 "net": str(D["net"][i]),
                                 "mod": {k: v for k, v in mod.items() if k not in ("tss", "hs")},
                                 "obs": {q: obs(q) for q in OBS_Q if q not in ("tss", "hs", "ta", "vw")},
                                 "cloud": cc, "icon_hs": icon_hs}) + "\n")
            if k % 10 == 0 or k == len(jobs):
                print(f"  SNOWPACK {k}/{len(jobs)} ({n_ok} ok) {time.time() - ts:.0f}s", flush=True)
    print(f"{n_ok}/{len(jobs)} Stationsläufe ok in {time.time() - ts:.0f}s")
    for f in fails[:5]:
        print("  FAIL", f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--obs", required=True)
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--chunk", default="0/1")
    ap.add_argument("--experiment", default="c_kt_p120")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--no-icon", action="store_true")
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
