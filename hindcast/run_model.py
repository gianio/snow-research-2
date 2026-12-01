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
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

# .pro-Codes, die der Vergleich braucht
PRO_CODES = {"0501": "heights", "0502": "density", "0503": "temp", "0505": "age", "0506": "lw",
             "0508": "dd", "0509": "sp", "0512": "rg", "0513": "grain", "0534": "hardness"}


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


def _run(args):
    """Ein SNOWPACK-Lauf + Auslesen; läuft im Worker-Prozess."""
    model_dir, ini, end, run_dir, want = args
    sys.path.insert(0, model_dir)
    from variant_a import snowpack_runner
    name, rc, err = snowpack_runner._run_one((ini, end))
    res = {}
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
    return Path(ini).stem, rc, err, {k.isoformat(): v for k, v in res.items()}


def main(a):
    model_dir = str(Path(a.model_dir).resolve())
    sys.path.insert(0, model_dir)
    from variant_a import config, subregions, matrix, forcing, snowpack_runner
    from variant_a.community import Obs, match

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
        snowpack_runner.write_sno(r, sno_dir, s0.date().isoformat(), bare=True)
        # Live schreibt jeder Zyklus GEO_HEAT neu (Herbst ~12 W/m2, Winter ~2-3). Ein Hindcast-Lauf
        # über die ganze Saison hat nur EINEN Wert: der vom ground_heat_day (Default 1.12., ~3.3 W/m2),
        # nicht der vom Saisonstart (12 W/m2 den ganzen Winter wäre viel zu viel).
        snowpack_runner.write_ini(r, ini_dir, sno_dir, meteo_dir, runs_dir, 0.0, a.step_h, day=gh_day)
        want = sorted({t.isoformat() for _, t in targets[r["id"]]})
        jobs.append((model_dir, str(ini_dir / f"{r['id']}.ini"), s1.strftime("%Y-%m-%dT%H:%M"),
                     str(runs_dir / r["id"]), want))

    ts = time.time()
    n_ok, fails, n_written, early_end = 0, [], 0, []
    by_id = {r["id"]: r for r in sel}
    with open(a.out, "w", encoding="utf-8") as fo, \
            ProcessPoolExecutor(max_workers=a.workers or os.cpu_count() or 4) as ex:
        futs = [ex.submit(_run, j) for j in jobs]
        for k, fu in enumerate(as_completed(futs), 1):
            rid, rc, err, res = fu.result()
            if rc != 0:
                fails.append((rid, err))
                continue
            n_ok += 1
            if err and ("EARLY_END" in err or "MISSING" in err):
                early_end.append((rid, err))
            r = by_id[rid]
            for pid, t in targets[rid]:
                prof = res.get(t.isoformat())
                if prof is None:
                    continue
                n_written += 1
                fo.write(json.dumps({"profile_id": pid, "experiment": a.experiment, "season": a.season, "run": rid, "wp": r["wp"], "tile": r["tile"],
                                     "run_elev": r["elev"], "run_slope": r["slope"], "run_aspect": r["aspect"],
                                     "forcing": used.get(r["wp"]), "model": prof}) + "\n")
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
               "runs_ok": n_ok, "runs_failed": len(fails), "runs_early_end": len(early_end), "fail_examples": [f"{r}: {(e or '')[:160]}" for r, e in fails[:5]],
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
    main(ap.parse_args())
