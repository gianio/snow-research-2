#!/usr/bin/env python3
"""Kombination Variante A + Regelwerk, trainiert und geprüft an den SF-Oberflächenmeldungen (ganze Schweiz).

Kategorien (SLF Pro «Schneeoberfläche – Beschaffenheit»), nur diese fünf:
    LOOSE_NEW_SNOW  locker (Neuschnee)      LOOSE_FACETS  locker (kantig aufgebaut)
    MOIST           feucht                  HARD          tragfähig          BREAKABLE  brüchig
Oberflächenreif, «unregelmässig (Wind)» und «andere» bleiben weg.

Zwei Stufen:

  run    pro Winter und Region (16 Regionen aus den 135 Wetterpunkten der App, geografisch):
         alle SF-Ziele (Meldung x genannte Exposition) der Region, an der exakten 50-m-Zelle und zur
         Meldestunde. Variante A: SNOWPACK für die 3 nächsten Wetterpunkte jedes Ziels (wie die App,
         ganze Saison ab 1.9., Prognose-Archiv), gewichtet wie die App (build_weights, Schatten pro
         Monat). snowclass: eigene Physik, gemessenes MeteoSwiss-Wetter, Stationen je Ort. Gespeichert
         pro Ziel: Kennwerte von SNOWPACK, Zustand von snowclass, Gelände, Klassen aller Karten.
         -> verschlüsselt (Secret PROFILE_DATA_KEY), nichts davon öffentlich.

  train  beide Winter: 2-Wochen-Blöcke ab 1.9., abwechselnd Training / Test, 3 Tage Lücke am Blockbeginn,
         über Kreuz (A: ungerade Blöcke Test, B: gerade). Nur auf Training angepasst:
           - Zuordnung Klasse -> Kategorie für jede Karte (häufigste Beobachtung je Klasse)
           - «Kombination abgestimmt»: wenige Parameter der Kombination, Gitter, Ziel ausgewogene Trefferquote
           - «Gelerntes Modell»: Gradient Boosting auf allen Merkmalen, Einstellungen vorab fest
         Bericht (nur Kennzahlen): Treffer, Fehlalarm, Treffer − Fehlalarm je Kategorie, Mittel,
         Unterschied zur App mit Bootstrap über Testtage.

Datenschutz: SF nur aus den Secrets SF1.. und nur im Rechenschritt; Ergebnisse pro Ziel nur verschlüsselt;
Log und Bericht nur Anzahlen und Anteile.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
UTC = timezone.utc

CATS = ["LOOSE_NEW_SNOW", "LOOSE_FACETS", "MOIST", "HARD", "BREAKABLE"]
CAT_DE = {"LOOSE_NEW_SNOW": "locker (Neuschnee)", "LOOSE_FACETS": "locker (kantig)", "MOIST": "feucht",
          "HARD": "tragfähig", "BREAKABLE": "brüchig"}
SIDES = {"north": (0.0, 35.0), "south": (180.0, 35.0), "flat": (None, 0.0)}
N_SHARDS = 16
RES = 50.0
PATCH = 3                      # 3 x 3 Zellen um die Meldung; verglichen wird die Zelle der Koordinate


def season_of(t: str) -> int:
    return int(t[:4]) if int(t[5:7]) >= 9 else int(t[:4]) - 1


def _model(model_dir):
    sys.path.insert(0, str(Path(model_dir).resolve()))


def shards_of_wps(wps, n=N_SHARDS):
    """Wetterpunkte -> Region (k-means auf den Koordinaten, fester Startwert: immer dieselbe Aufteilung)."""
    from scipy.cluster.vq import kmeans2
    X = np.array([[w["e"], w["n"]] for w in wps], float)
    rng = np.random.default_rng(7)
    init = X[rng.choice(len(X), n, replace=False)]
    _, lab = kmeans2(X, init, minit="matrix", iter=50)
    return {w["id"]: int(l) for w, l in zip(wps, lab)}


def targets(season, log=print, quelle="sf", pfad=None):
    """Ziele des Winters aus einer Quelle (hindcast/stufen/quellen.py):
    [{loc, E, N, lat, lon, t, side, obs, quelle, grob, grob_menge, fein, w, holdout, zid, extra}].
    SF: nur die fünf Kategorien (obs = SF-Code wie bisher); andere Quellen: obs = Grobklasse."""
    from pyproj import Transformer
    from stufen import quellen as Q
    tr = Transformer.from_crs(4326, 2056, always_xy=True)
    out = []
    for z in Q.lade(quelle, season, pfad):
        E, N = tr.transform(z.lon, z.lat)
        if not (2480000 < E < 2840000 and 1070000 < N < 1300000):
            continue
        out.append({"loc": f"{int(E // RES)}_{int(N // RES)}", "E": E, "N": N, "lat": z.lat, "lon": z.lon,
                    "t": z.t, "side": z.side, "obs": z.extra.get("obs") or z.grob, "quelle": z.quelle,
                    "grob": z.grob, "grob_menge": list(z.grob_menge) if z.grob_menge else None, "fein": z.fein,
                    "w": z.w, "holdout": z.holdout, "zid": z.id,
                    "extra": {k: v for k, v in z.extra.items() if k in ("unter", "warum")}})
    log(f"Winter {season}/{(season + 1) % 100:02d}, Quelle {quelle}: {len(out)} Ziele, "
        f"{len({x['loc'] for x in out})} Orte")
    return out


# ================================================================== run


def _patch_grid(terr):
    """3x3-Ausschnitt als NationalGrid (LV03) für die App-Gewichte."""
    from variant_a import subregions
    e0, n0, e1, n1 = terr.region.bounds
    return subregions.NationalGrid(elevation=terr.elev.astype(np.float64), slope=terr.slope.astype(np.float64),
                                   aspect=terr.aspect.astype(np.float64), tile=np.ones(terr.elev.shape, np.int32),
                                   tile_names={1: "x"}, xll=e0 - 2_000_000, yll=n0 - 1_000_000, cs=RES,
                                   nr=terr.elev.shape[0], nc=terr.elev.shape[1])


def _shades(terr, months, season):
    """Schatten-Anteil (wie die App) der Zelle je Monat (15. des Monats)."""
    from snowclass.terrain import _read_dem
    from variant_a import subregions
    from variant_a import terrain as VT
    big = _read_dem(terr.region, Path(os.environ["SNOWCLASS_CACHE"]))
    b = int(round(terr.region.horizon_buffer_m / RES))
    e0, n0, e1, n1 = terr.region.bounds
    gb = subregions.NationalGrid(elevation=big.astype(np.float64), slope=None, aspect=None,
                                 tile=np.ones(big.shape, np.int32), tile_names={1: "x"},
                                 xll=e0 - terr.region.horizon_buffer_m - 2_000_000,
                                 yll=n0 - terr.region.horizon_buffer_m - 1_000_000, cs=RES,
                                 nr=big.shape[0], nc=big.shape[1])
    gb.slope, gb.aspect = subregions._terrain(gb.elevation, RES)
    htan = VT.horizon_tan(gb)
    ny, nx = terr.shape
    out = {}
    for mo in months:
        y = season if mo >= 9 else season + 1
        s = VT.shade_fraction(gb, datetime(y, mo, 15, 12), htan)
        out[mo] = s[b:b + ny, b:b + nx].astype(np.float32)
    return out


def cmd_run(a):
    _model(a.model_dir)
    if a.snowpack_bin:
        os.environ["SNOWPACK_BIN"] = a.snowpack_bin
    if a.snowpack_libs:
        os.environ["SNOWPACK_LIBS"] = a.snowpack_libs
    cache = Path(a.cache).resolve()
    os.environ["SNOWCLASS_CACHE"] = str(cache / "sites")
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    t_start = time.time()
    from scipy import sparse
    from scipy.spatial import cKDTree
    from snowclass import classes as SC
    from snowclass import rulebook
    from snowclass.config import load_params
    from snowclass.engine import CellForcing, SurfaceState, step
    from snowclass.simulate import terrain_forms
    from snowclass.solar import slope_irradiance, sun_position
    from snowclass.terrain import WIND_DIRS
    from snowclass_ext import sites as S
    from snowclass_ext.stations import StationDownscaler, load_stations, station_meta
    from variant_a import classify as VCL
    from variant_a import config as VC
    from variant_a import forcing, matrix, subregions, wind
    from variant_a.gridding import METS
    import vergleich_gruesch as V

    # wie die letzten Karten: ohne Klasse «wenig / dünne Schneedecke»
    VCL.THIN_COVER_HS = 0.0
    VCL.RF_W_THIN = 0.0
    params = load_params()
    params["rules"].update({"hs_min_base": 3.0, "hs_min_per_m_rough": 0.0, "hs_min_max": 3.0})
    pe, pr, pt = params["engine"], params["rules"], params["terrain"]
    forcing._recent = lambda end_iso: False

    tg = targets(a.season, log, a.quelle, a.quellen_datei)
    ng = subregions.load_national_grid()
    wps = matrix.weather_points(ng)
    runs = matrix.matrix_runs(wps)
    shard_of = shards_of_wps(wps)
    tree = cKDTree(np.array([[w["e"], w["n"]] for w in wps]))
    k_nb = VC.MATRIX_NEIGHBOURS
    locs = {}
    for x in tg:
        locs.setdefault(x["loc"], {"E": x["E"], "N": x["N"], "lat": x["lat"], "lon": x["lon"], "t": []})["t"].append(x)
    mine, need = {}, set()
    for lid, L in locs.items():
        _, idx = tree.query([L["E"] - 2_000_000, L["N"] - 1_000_000], k=k_nb)
        idx = np.atleast_1d(idx)
        if shard_of[wps[int(idx[0])]["id"]] == a.shard:
            mine[lid] = L
            need.update(wps[int(i)]["id"] for i in idx)
    if a.teile > 1:                                 # grosse Region in Teile (unter der Zeitgrenze der Jobs)
        mine = {l: L for l, L in mine.items()
                if int(hashlib.sha1(l.encode()).hexdigest()[:8], 16) % a.teile == a.teil}
        need = set()
        for L in mine.values():
            _, idx = tree.query([L["E"] - 2_000_000, L["N"] - 1_000_000], k=k_nb)
            need.update(wps[int(i)]["id"] for i in np.atleast_1d(idx))
        log(f"Teil {a.teil + 1}/{a.teile}")
    if getattr(a, "max_orte", 0):
        mine = dict(sorted(mine.items())[:a.max_orte])
        need = set()
        for L in mine.values():
            _, idx = tree.query([L["E"] - 2_000_000, L["N"] - 1_000_000], k=k_nb)
            need.update(wps[int(i)]["id"] for i in np.atleast_1d(idx))
        log(f"Probe: nur {len(mine)} Orte")
    my_t = [x for L in mine.values() for x in L["t"]]
    log(f"Region {a.shard}/{N_SHARDS}: {len(mine)} Orte, {len(my_t)} Ziele, {len(need)} Wetterpunkte")
    out_rows = []
    if my_t:
        hours = sorted({x["t"] for x in my_t})
        months = sorted({t.month for t in hours})
        # ---- Gelände je Ort (3x3 um die Zelle) + App-Gewichte je Monat
        t0 = time.time()
        geo = {}
        for k, (lid, L) in enumerate(sorted(mine.items())):
            site = S.Site(id=lid, lat=L["lat"], lon=L["lon"], t=hours[0])
            site.E, site.N = L["E"], L["N"]
            terr = S._patch(site, RES, cache, PATCH)
            c, _ = S._pick_cells(terr, site, RES)
            g = _patch_grid(terr)
            sh = _shades(terr, months, a.season)
            Wm = {}
            for mo in months:
                W, ci = matrix.build_weights(g, wps, runs, shade=sh[mo])
                row = int(np.nonzero(ci == c)[0][0]) if (ci == c).any() else -1
                Wm[mo] = W.tocsr()[row] if row >= 0 else None
            geo[lid] = {"terr": terr, "cell": c, "W": Wm}
            if k % 50 == 0:
                log(f"  Gelände {k + 1}/{len(mine)} ({time.time() - t0:.0f} s)")
        log(f"  Gelände fertig ({time.time() - t0:.0f} s)")

        # ---- Variante A: Saison, Profile nur an Tagen mit Zielen
        va = {}                                             # (lid, t) -> m
        if a.no_va:
            log("  Variante A ausgelassen (--no-va, nur zum Testen)")
        else:
            try:                                    # fehlt SNOWPACK, bleiben die snowclass-Merkmale
                va = _variant_a(a, mine, need, wps, runs, geo, hours, log)
            except Exception as e:                  # noqa: BLE001
                log(f"  Variante A fehlgeschlagen ({type(e).__name__}): Zeilen ohne SNOWPACK")
                va = {}

        # ---- snowclass: Gruppen von Orten (15 km), Stationen je Gruppe
        t0 = time.time()
        meta, inv = station_meta(cache), S._inventory(cache)
        sites = []
        for lid, L in mine.items():
            s = S.Site(id=lid, lat=L["lat"], lon=L["lon"], t=max(x["t"] for x in L["t"]))
            s.E, s.N = L["E"], L["N"]
            sites.append(s)
        rules_state = {}                                     # (lid, t) -> (state fields dict, cls, rid, comb)
        start = datetime(a.season, 9, 1, tzinfo=UTC)
        for gi, grp in enumerate(S._groups(sites)):
            lids = [s.id for s in grp]
            terrs = [geo[l]["terr"] for l in lids]
            cidx = [geo[l]["cell"] for l in lids]
            cells = _CellsAt(terrs, cidx)
            end_g = max(s.t for s in grp) + timedelta(hours=1)
            E = float(np.mean([s.E for s in grp])); N = float(np.mean([s.N for s in grp]))
            roles = S.pick_roles(E, N, float(cells.elev.max()), start, end_g, meta, inv)
            abbrs = sorted({x for v in roles.values() for x in v})
            try:
                sts = load_stations(abbrs, cache, since=start - timedelta(hours=1), until=end_g)
                src = StationDownscaler(sts, cells, roles, pe, start, end_g)
            except Exception as e:                           # noqa: BLE001
                log(f"  Gruppe {gi}: Wetter fehlt ({type(e).__name__})")
                continue
            n = len(lids)
            forms = terrain_forms(cells, pt)
            slope, aspect = cells.slope.ravel(), cells.aspect.ravel()
            horizon = cells.horizon.reshape(cells.horizon.shape[0], -1)
            svf, z = cells.svf.ravel(), cells.elev.ravel()
            sx = 0.5 * cells.sx.reshape(WIND_DIRS, -1) + 0.5 * cells.sx_near.reshape(WIND_DIRS, -1)
            expo_dir = np.clip(np.clip(-sx / pt["sx_scale"], -1, 1) + 0.35 * forms["ridge"] - 0.35 * forms["gully"], -1, 1)
            ii = np.arange(n)
            valid = slope <= pe["max_slope_snow"]
            want = defaultdict(list)
            for j, l in enumerate(lids):
                for x in mine[l]["t"]:
                    want[x["t"]].append((j, l, x))
            state = SurfaceState.empty(n)
            lat0, lon0 = float(cells.lat.mean()), float(cells.lon.mean())
            for h, t in enumerate(src.times):
                w = src.hour(h)
                zen, az = sun_position(t - timedelta(minutes=30), lat0, lon0)
                G = slope_irradiance(w["dir"], w["dif"], zen, az, slope, aspect, horizon, svf)
                kk = np.round(w["wdir"] / (360.0 / WIND_DIRS)).astype(int) % WIND_DIRS
                step(state, CellForcing(T=w["T"], RH=w["RH"], P=w["P"], wind=w["wind"], expo=expo_dir[kk, ii],
                                        dz_wind=w["dz_wind"], G=G, cloud=w["cloud"], svf=svf, z=z,
                                        shelter=forms["gully"]), pe)
                if t not in want:
                    continue
                cls, conf, sec, rid, act = rulebook.evaluate(state, forms, pr, valid)
                for j, l, x in want[t]:
                    sf = {f: float(np.asarray(getattr(state, f))[j]) for f in STATE_FIELDS}
                    rec = {"cls": int(cls[j]), "rid": int(rid[j]), "state": sf,
                           "forms": {kf: float(forms[kf][j]) for kf in ("gully", "ridge", "rough")},
                           "valid": bool(valid[j])}
                    m = va.get((l, x["t"]))
                    if m is not None:
                        sub = state_subset(state, [j])
                        mm = {kf: np.array([v], np.float32) for kf, v in m.items()}
                        mm["_valid"] = np.array([True])
                        fsub = {kf: np.array([forms[kf][j]], np.float32) for kf in ("gully", "ridge", "rough")}
                        cc, rr = V.combine(sub, mm, fsub, params, np.array([valid[j]]))
                        rec["comb"], rec["comb_rid"] = int(cc[0]), int(rr[0])
                    rules_state[(l, x["t"])] = rec
            log(f"  snowclass Gruppe {gi + 1}: {n} Orte, Stationen {','.join(abbrs)}")
        log(f"  snowclass fertig ({time.time() - t0:.0f} s)")

        # ---- Zeilen
        for lid, L in mine.items():
            terr, c = geo[lid]["terr"], geo[lid]["cell"]
            tz = {"elev": float(terr.elev.ravel()[c]), "slope": float(terr.slope.ravel()[c]),
                  "aspect": float(terr.aspect.ravel()[c]), "svf": float(terr.svf.ravel()[c]),
                  "tpi_s": float(terr.tpi_s.ravel()[c]), "tpi_l": float(terr.tpi_l.ravel()[c]),
                  "rough": float(terr.rough.ravel()[c])}
            for x in L["t"]:
                key = (lid, x["t"])
                m = va.get(key)
                row = {"season": a.season, "loc": hashlib.sha1(lid.encode()).hexdigest()[:10],
                       "date": x["t"].strftime("%Y-%m-%d"), "hour": x["t"].hour, "month": x["t"].month,
                       "side": x["side"], "obs": x["obs"], "terrain": tz, "va": m,
                       "quelle": x["quelle"], "grob": x["grob"], "grob_menge": x["grob_menge"], "fein": x["fein"],
                       "w": x["w"], "holdout": x["holdout"], "region": a.shard, "schema": 1,
                       "zid": hashlib.sha1(x["zid"].encode()).hexdigest()[:16],
                       "model_ref": os.environ.get("MODEL_REF", "?"), **({"pr": x["extra"]} if x["extra"] else {}),
                       **({"va_variante": "imis_tss"} if getattr(a, "imis_tss", False) else {})}
                if m is not None:
                    l6 = _ski6(VCL, m)
                    l18 = _ski18(VCL, m)
                    row["ski6"], row["ski18"] = VCL.SKI6_LABELS[l6], VCL.SKI_LABELS[l18]
                rs = rules_state.get(key)
                if rs is not None:
                    row["rules"] = SC.KEYS[rs["cls"]] if rs["cls"] < len(SC.KEYS) else None
                    row["rules_rid"] = rs["rid"]
                    row["state"], row["forms"], row["valid"] = rs["state"], rs["forms"], rs["valid"]
                    if "comb" in rs:
                        row["comb"] = SC.KEYS[rs["comb"]] if rs["comb"] < len(SC.KEYS) else None
                        row["comb_rid"] = rs["comb_rid"]
                out_rows.append(row)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    n_va = sum(1 for r in out_rows if r.get("va") is not None)
    n_ru = sum(1 for r in out_rows if r.get("rules") is not None)
    log(f"Region {a.shard}: {len(out_rows)} Ziele, mit Variante A {n_va}, mit snowclass {n_ru} "
        f"({time.time() - t_start:.0f} s)")


def _variant_a(a, mine, need, wps, runs, geo, hours, log):
    """SNOWPACK für die benötigten Wetterpunkte, Kennwerte an den Zielzellen und -stunden."""
    from variant_a import classify as VCL
    from variant_a import config as VC
    from variant_a import forcing, matrix, wind
    from variant_a.gridding import METS
    # nur die Läufe, die an einer Zielzelle Gewicht bekommen (alle Monate)
    col = {r["id"]: i for i, r in enumerate(runs)}
    used_cols = set()
    for g in geo.values():
        for Wr in g["W"].values():
            if Wr is not None:
                used_cols.update(int(c) for c in Wr.indices)
    sel_runs = [r for r in runs if col[r["id"]] in used_cols]
    need = {r["wp"] for r in sel_runs}
    if getattr(a, "imis_tss", False):                 # gemessene Oberflächentemperatur als Randbedingung
        from stufen import imis_snowpack
        q = imis_snowpack.vorbereiten(Path(a.imis_cache), log)
        imis_snowpack.aktivieren(q, sel_runs, log)
    sel_wps = [w for w in wps if w["id"] in need]
    log(f"  Läufe mit Gewicht an den Zielzellen: {len(sel_runs)} (von {sum(1 for r in runs if r['wp'] in need)} "
        f"der {len(need)} Wetterpunkte)")
    ss = datetime(a.season, 9, 1)
    days = sorted({t.date() for t in hours})
    wins, cur = [], [days[0]]
    for d in days[1:]:
        if (d - cur[-1]).days == 1 and len(cur) < 7:
            cur.append(d)
        else:
            wins.append(cur); cur = [d]
    wins.append(cur)
    wins = [(datetime(c[0].year, c[0].month, c[0].day), datetime(c[-1].year, c[-1].month, c[-1].day, 23)) for c in wins]
    end = wins[-1][1]
    t0 = time.time()
    used = forcing.build_forcing_matrix(sel_wps, sel_runs, end.strftime("%Y-%m-%d"), (ss, end), since=ss)
    log(f"  Antrieb: {len(used)}/{len(need)} Wetterpunkte ({time.time() - t0:.0f} s)")
    sel_runs = [r for r in sel_runs if r["wp"] in used]
    if not sel_runs:
        log("  Variante A: kein Wetterpunkt mit Antrieb")
        return {}
    wp_hourly = {}
    for w in sel_wps:
        try:
            wp_hourly[w["id"]] = json.loads((VC.WORK_DIR / "meteo" / f"{w['id']}.json").read_text())["hourly"]
        except Exception:                               # noqa: BLE001
            pass
    sel_cols = np.array([col[r["id"]] for r in sel_runs])
    ix = {k: i for i, k in enumerate(METS)}
    gated = ("crust_thick_cm", "weak_below_cm", "weak_layer_depth_cm", "sh_surface")
    by_hour = defaultdict(list)
    for lid in mine:
        for x in mine[lid]["t"]:
            by_hour[x["t"].replace(tzinfo=None)].append((lid, x))
    va = {}
    prev_dir, prev_t = None, None
    for k, (w0, w1) in enumerate(wins):
        t1 = time.time()
        sno = VC.WORK_DIR / f"kombi_sno_{k}"
        if prev_dir is None:
            matrix.advance_state(sel_runs, set(), None, None, w0, sno, workers=a.workers, bare=True, cold_from=ss)
        else:
            have = {r["id"] for r in sel_runs if (prev_dir / f"{r['id']}.sno").exists()}
            if len(have) < len(sel_runs):
                log(f"    {len(sel_runs) - len(have)} Läufe ohne Schneedecke: neu ab Saisonbeginn")
            matrix.advance_state(sel_runs, have, prev_dir, prev_t, w0, sno, workers=a.workers,
                                 bare=True, cold_from=ss)
            shutil.rmtree(prev_dir, ignore_errors=True)
        results, layer_ts, _ = matrix.run_matrix(sel_runs, w0.strftime("%Y-%m-%d"), (w0, w1), 1, 24,
                                                 workers=a.workers, sno_src=sno)
        wind.apply(sel_runs, results, layer_ts, wp_hourly, METS)
        prev_dir, prev_t = sno, w0
        okr = np.array([r["id"] in results for r in sel_runs])
        stack = np.zeros((len(sel_runs), len(layer_ts), len(METS)), np.float32)
        for i, r in enumerate(sel_runs):
            if okr[i]:
                stack[i] = results[r["id"]][0]
        n_here = 0
        for f, dt in enumerate(layer_ts):
            for lid, x in by_hour.get(dt, []):
                Wr = geo[lid]["W"].get(dt.month)
                if Wr is None:
                    continue
                wv = np.asarray(Wr[:, sel_cols].todense()).ravel() * okr
                if wv.sum() <= 0.5:                     # Läufe der Nachbarn fehlen
                    continue
                wv = wv / wv.sum()
                T = stack[:, f, :]
                m = {kk: float(wv @ T[:, i]) for kk, i in ix.items()}
                for kk in gated:
                    share = float(wv @ (T[:, ix[kk]] > 0))
                    if share < VCL.CRUST_GATE:
                        m[kk] = 0.0
                va[(lid, x["t"])] = m
                n_here += 1
        log(f"  Fenster {k + 1}/{len(wins)}: {len(results)}/{len(sel_runs)} Läufe, {n_here} Ziele "
            f"({time.time() - t1:.0f} s)")
        if getattr(a, "imis_tss", False):
            from stufen import imis_snowpack
            st_ = imis_snowpack.STAT
            log(f"    IMIS-TSS: {st_['hänge']} Hang-Dateien, Stunden mit Messung "
                f"{100 * st_['mit_tss'] / max(1, st_['stunden']):.0f} %")
    if prev_dir is not None:
        shutil.rmtree(prev_dir, ignore_errors=True)

    return va


STATE_FIELDS = ["hs", "swe", "albedo", "loose_cm", "loose_rho", "facet", "hoar", "new24", "new72", "age_h",
                "storm_new", "crust_cm", "crust_kind", "crust_depth", "soft_below", "lwc", "wet_depth", "wet_phase",
                "rained", "mf_cycles", "cc", "frz12", "melt12", "drift_cm", "erode_cm", "expo_tr", "w_tr", "storm_h",
                "scour_h", "sun_h48", "rain24", "now_T", "now_Q", "now_sw", "now_u", "now_melt"]


def state_subset(state, idx):
    from dataclasses import fields
    from snowclass.engine import SurfaceState
    return SurfaceState(**{f.name: np.array(np.asarray(getattr(state, f.name))[idx]) for f in fields(state)})


def state_from_rows(rows):
    """SurfaceState aus gespeicherten Zeilen (für das Abstimmen der Kombination)."""
    from snowclass.engine import SurfaceState
    kw = {}
    for f in STATE_FIELDS:
        v = np.array([r["state"][f] for r in rows], np.float32)
        if f == "crust_kind":
            v = v.astype(np.int8)
        elif f in ("wet_phase", "rained"):
            v = v.astype(bool)
        kw[f] = v
    return SurfaceState(**kw)


class _CellsAt:
    """Je Ort die eine Zielzelle aus seinem 3x3-Ausschnitt, als flache Liste (Form (1, n))."""

    def __init__(self, terrs, cells):
        f = lambda name: np.array([getattr(t, name).ravel()[c] for t, c in zip(terrs, cells)], np.float32)[None]  # noqa: E731
        g = lambda name: np.stack([getattr(t, name).reshape(getattr(t, name).shape[0], -1)[:, c]  # noqa: E731
                                   for t, c in zip(terrs, cells)], axis=-1)[:, None, :]
        self.elev, self.slope, self.aspect = f("elev"), f("slope"), f("aspect")
        self.svf, self.rough, self.tpi_s, self.tpi_l = f("svf"), f("rough"), f("tpi_s"), f("tpi_l")
        self.lat = np.array([t.lat.ravel()[c] for t, c in zip(terrs, cells)])[None]
        self.lon = np.array([t.lon.ravel()[c] for t, c in zip(terrs, cells)])[None]
        self.horizon, self.sx, self.sx_near = g("horizon"), g("sx"), g("sx_near")

    @property
    def shape(self):
        return self.elev.shape


def _arr(m, k):
    return np.array([m.get(k, 0.0)], float)


def _ski6(VCL, m):
    rf = {k: _arr(m, k) for k in m if k.startswith("rf_")} or None
    l = VCL.classify_ski6(_arr(m, "total_hs_cm"), _arr(m, "powder_depth_cm"), _arr(m, "crust_thick_cm"),
                          _arr(m, "surface_density"), _arr(m, "surface_lw"), _arr(m, "soft_top_cm"),
                          _arr(m, "mf_base_cm"), _arr(m, "refrozen"), _arr(m, "powder_facet"),
                          _arr(m, "wind_scour"), sun=_arr(m, "sun_crust"), rf=rf)
    return int(VCL.old_powder_as_powder(l, _arr(m, "powder_depth_cm"))[0])


def _ski18(VCL, m):
    return int(VCL.classify_grid_metrics(
        _arr(m, "total_hs_cm"), _arr(m, "powder_depth_cm"), _arr(m, "crust_thick_cm"), _arr(m, "powder_dd"),
        _arr(m, "powder_lw"), _arr(m, "surface_density"), _arr(m, "surface_hardness"), _arr(m, "surface_lw"),
        _arr(m, "weak_below_cm"), sh=_arr(m, "sh_surface"), drift=_arr(m, "drift_load"),
        scour=_arr(m, "wind_scour"))[0])


# ================================================================== train


def folds(rows, block_days=14, gap_days=3):
    """2-Wochen-Blöcke ab 1.9. je Winter; erste `gap_days` Tage jedes Blocks fallen weg (Lücke)."""
    out = []
    for r in rows:
        d = datetime.strptime(r["date"], "%Y-%m-%d")
        k = (d - datetime(r["season"], 9, 1)).days
        b, off = divmod(k, block_days)
        r["_block"] = b
        r["_keep"] = off >= gap_days
        out.append(r)
    A = ([r for r in out if r["_keep"] and r["_block"] % 2 == 0], [r for r in out if r["_keep"] and r["_block"] % 2 == 1])
    B = (A[1], A[0])
    return {"A": A, "B": B}


def scores(y, p):
    """Treffer, Fehlalarm, Treffer − Fehlalarm je Kategorie; Mittel; Anteil richtig."""
    y, p = np.asarray(y), np.asarray(p)
    res = {}
    for c in CATS:
        pos = y == c
        neg = ~pos
        hit = float((p[pos] == c).mean()) if pos.any() else float("nan")
        fa = float((p[neg] == c).mean()) if neg.any() else float("nan")
        res[c] = {"n": int(pos.sum()), "hit": hit, "fa": fa, "j": hit - fa}
    js = [v["j"] for v in res.values() if v["n"] >= 10 and not math.isnan(v["j"])]
    res["_mean_j"] = float(np.mean(js)) if js else float("nan")
    res["_acc"] = float((y == p).mean()) if len(y) else float("nan")
    hits = [v["hit"] for k, v in res.items() if not k.startswith("_") and v["n"] >= 10]
    res["_bal"] = float(np.mean(hits)) if hits else float("nan")
    return res


def fit_mapping(train, key):
    """Klasse -> häufigste Beobachtung im Training (bei < 5 Fällen die häufigste insgesamt)."""
    overall = Counter(r["obs"] for r in train).most_common(1)[0][0]
    by = defaultdict(Counter)
    for r in train:
        if r.get(key) is not None:
            by[r[key]][r["obs"]] += 1
    return {k: (c.most_common(1)[0][0] if sum(c.values()) >= 5 else overall) for k, c in by.items()}, overall


def predict_mapped(rows, key, mapping, overall):
    return [mapping.get(r.get(key), overall) for r in rows]


def comb_params_grid():
    """Wenige Parameter der Kombination; alles andere bleibt wie im Regelwerk."""
    for lwc in (0.5, 1.0, 2.0, 4.0):                 # SNOWPACK-Wasser (% Vol) -> mm in der Oberfläche
        for loose in (0.6, 1.0, 1.5):                # Schwellen «genug lockerer Schnee» x Faktor
            for crust in (0.5, 1.0, 2.0):             # Schwellen «Kruste» / «trägt» x Faktor
                for light in (0.85, 1.0, 1.2):        # Dichte-Grenze leicht/schwer x Faktor
                    yield {"lwc": lwc, "loose": loose, "crust": crust, "light": light}


def comb_predict(rows, params0, cp):
    """Kombination mit Parametern cp für eine Liste von Zeilen (vektorisiert)."""
    from snowclass import classes as SC
    from snowclass import rulebook
    from snowclass.engine import SUN_CRUST, WIND_CRUST
    from variant_a import classify as VCL
    rows = [r for r in rows]
    if not rows:
        return []
    s = state_from_rows(rows)
    M = {k: np.array([r["va"].get(k, 0.0) for r in rows], np.float32) for k in rows[0]["va"]}
    crust = M["crust_thick_cm"] > 0
    pw = M["powder_depth_cm"]
    s.hs = M["total_hs_cm"]
    s.loose_cm = np.where(crust, 0.0, pw).astype(np.float32)
    dens = np.where(M["dens_0_20"] > 0, M["dens_0_20"], M["surface_density"])
    s.loose_rho = np.where(pw > 0.5, np.maximum(M["surface_density"], 50.0), dens).astype(np.float32)
    s.facet, s.hoar = M["powder_facet"], M["sh_surface"]
    s.lwc = (cp["lwc"] * M["surface_lw"]).astype(np.float32)
    s.wet_depth = M["soft_top_cm"]
    s.crust_cm = M["crust_thick_cm"]
    s.crust_depth = np.zeros_like(pw)
    s.soft_below = np.where(crust, pw + M["weak_below_cm"], 0.0).astype(np.float32)
    kind = np.where(M["sun_crust"] >= 0.5, SUN_CRUST, np.where(M["wind_scour"] >= VCL.WIND_MIN, WIND_CRUST,
                                                                np.where(s.crust_kind > 0, s.crust_kind, SUN_CRUST)))
    s.crust_kind = np.where(crust, kind, 0).astype(np.int8)
    cyc = np.where(M["mf_base_cm"] >= VCL.SULZ_BASE_MIN, 2.0, np.where(M["mf_base_cm"] > 0, 1.0, 0.0))
    s.mf_cycles = np.maximum(cyc, np.where(crust, s.mf_cycles, 0.0)).astype(np.float32)
    s.frz12 = np.where(M["refrozen"] >= 0.5, 4.0, np.minimum(s.frz12, 1.0)).astype(np.float32)
    r = {k: list(v) if isinstance(v, (list, tuple)) else v for k, v in params0["rules"].items()}
    for k in ("loose", "loose_deep", "dusting"):
        r[k] = [x * cp["loose"] for x in r[k]]
    for k in ("crust", "crust_thick", "crust_glaze"):
        r[k] = [x * cp["crust"] for x in r[k]]
    r["light"] = [x * cp["light"] for x in r["light"]]
    forms = {k: np.array([rr["forms"][k] for rr in rows], np.float32) for k in ("gully", "ridge", "rough")}
    valid = np.array([rr["valid"] for rr in rows])
    cls, conf, sec, rid, act = rulebook.evaluate(s, forms, r, valid)
    return [SC.KEYS[c] if c < len(SC.KEYS) else None for c in cls]


FEATURE_VA = None


def features(rows, va_keys):
    """Matrix aller Merkmale für das gelernte Modell (fehlende Werte = NaN)."""
    from snowclass import classes as SC
    from variant_a import classify as VCL
    X = []
    for r in rows:
        v = []
        m = r.get("va") or {}
        v += [m.get(k, np.nan) for k in va_keys]
        st = r.get("state") or {}
        v += [st.get(k, np.nan) for k in STATE_FIELDS]
        fm = r.get("forms") or {}
        v += [fm.get(k, np.nan) for k in ("gully", "ridge", "rough")]
        tz = r["terrain"]
        asp = math.radians(tz["aspect"])
        v += [tz["elev"], tz["slope"], math.sin(asp) * tz["slope"] / 45, math.cos(asp) * tz["slope"] / 45,
              tz["svf"], tz["tpi_s"], tz["tpi_l"], tz["rough"]]
        v += [1.0 if r["side"] == s else 0.0 for s in SIDES]
        v += [math.sin(2 * math.pi * r["month"] / 12), math.cos(2 * math.pi * r["month"] / 12), r["hour"]]
        v += [VCL.SKI6_LABELS.index(r["ski6"]) if r.get("ski6") else np.nan,
              VCL.SKI_LABELS.index(r["ski18"]) if r.get("ski18") else np.nan,
              SC.KEYS.index(r["rules"]) if r.get("rules") else np.nan,
              r.get("rules_rid", np.nan), SC.KEYS.index(r["comb"]) if r.get("comb") else np.nan,
              r.get("comb_rid", np.nan)]
        X.append(v)
    return np.array(X, np.float64)


def _pct(x):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.0f} %"


def _sgn(x):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.2f}"


def bootstrap_diff(test, pred_a, pred_b, n=1000, seed=3):
    """95 %-Intervall von mittlerem (Treffer − Fehlalarm) B minus A, Ziehung über Testtage."""
    rng = np.random.default_rng(seed)
    days = sorted({r["date"] + str(r["season"]) for r in test})
    idx_by = defaultdict(list)
    for i, r in enumerate(test):
        idx_by[r["date"] + str(r["season"])].append(i)
    y = np.array([r["obs"] for r in test])
    pa, pb = np.array(pred_a, dtype=object), np.array(pred_b, dtype=object)
    d = []
    for _ in range(n):
        pick = rng.choice(len(days), len(days), replace=True)
        ii = np.concatenate([idx_by[days[k]] for k in pick])
        d.append(scores(y[ii], pb[ii])["_mean_j"] - scores(y[ii], pa[ii])["_mean_j"])
    d = np.array([x for x in d if not math.isnan(x)])
    return (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))) if len(d) else (float("nan"), float("nan"))


def cmd_train(a):
    _model(a.model_dir)
    from snowclass.config import load_params
    from sklearn.ensemble import HistGradientBoostingClassifier
    rows = [json.loads(x) for f in sorted(glob.glob(a.rows)) for x in open(f, encoding="utf-8")]
    rows = [r for r in rows if r.get("va") is not None and r.get("rules") is not None and r.get("comb") is not None]
    params0 = load_params()
    params0["rules"].update({"hs_min_base": 3.0, "hs_min_per_m_rough": 0.0, "hs_min_max": 3.0})
    va_keys = sorted({k for r in rows for k in (r.get("va") or {})})
    print(f"{len(rows)} Ziele mit allen Karten; Winter: "
          + ", ".join(f"{s}/{(s + 1) % 100:02d}: {n}" for s, n in sorted(Counter(r['season'] for r in rows).items())),
          flush=True)
    F = folds(rows)
    MODELS = [("app", "Variante A wie in der App (ski6 mit RF)"), ("pure", "Reine SNOWPACK-Klassen (ski18)"),
              ("rules", "Regelbasiert (snowclass)"), ("comb", "Kombination (fest, wie Karte 3)"),
              ("comb_tuned", "Kombination abgestimmt"), ("gbm", "Gelerntes Modell (beide Quellen)"),
              ("major", "Vergleich: immer die häufigste Kategorie")]
    KEY = {"app": "ski6", "pure": "ski18", "rules": "rules", "comb": "comb"}
    res, preds_all, chosen = {}, defaultdict(dict), {}
    for fname, (train, test) in F.items():
        y = [r["obs"] for r in test]
        P = {}
        for mk, key in KEY.items():
            mp, ov = fit_mapping(train, key)
            P[mk] = predict_mapped(test, key, mp, ov)
        # Kombination abgestimmt: Gitter nur auf Training
        best, best_cp = -9, None
        for cp in comb_params_grid():
            cls_tr = comb_predict(train, params0, cp)
            for r, c in zip(train, cls_tr):
                r["_ct"] = c
            mp, ov = fit_mapping(train, "_ct")
            s_ = scores([r["obs"] for r in train], predict_mapped(train, "_ct", mp, ov))["_bal"]
            if s_ > best:
                best, best_cp, best_map = s_, cp, (mp, ov)
        chosen[fname] = best_cp
        for r, c in zip(test, comb_predict(test, params0, best_cp)):
            r["_ct"] = c
        P["comb_tuned"] = predict_mapped(test, "_ct", *best_map)
        # Gelerntes Modell: Einstellungen fest, ausgeglichene Klassengewichte
        Xtr, Xte = features(train, va_keys), features(test, va_keys)
        ytr = np.array([r["obs"] for r in train])
        cw = Counter(ytr)
        sw = np.array([len(ytr) / (len(cw) * cw[v]) for v in ytr])
        gbm = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                             min_samples_leaf=40, l2_regularization=1.0, random_state=0)
        gbm.fit(Xtr, ytr, sample_weight=sw)
        P["gbm"] = list(gbm.predict(Xte))
        maj = Counter(r["obs"] for r in train).most_common(1)[0][0]
        P["major"] = [maj] * len(test)
        res[fname] = {mk: scores(y, P[mk]) for mk, _ in MODELS}
        res[fname]["_n"] = (len(train), len(test))
        res[fname]["_ci"] = {mk: bootstrap_diff(test, P["app"], P[mk]) for mk in ("comb", "comb_tuned", "gbm", "pure", "rules")}
        print(f"Fold {fname}: Training {len(train)}, Test {len(test)}, abgestimmt {best_cp}", flush=True)

    L = ["# Kombination Variante A + Regelwerk, trainiert und geprüft an den SF-Oberflächenmeldungen", "",
         "Ganze Schweiz, Winter 2024/25 und 2025/26. Nur zusammengefasste Zahlen.", "",
         "- Kategorien: " + ", ".join(CAT_DE[c] for c in CATS) + " (Reif, Wind, andere weggelassen)",
         "- Ziel: Meldung x genannte Exposition, an der exakten 50-m-Zelle, zur Meldestunde",
         f"- Ziele mit allen Karten: {len(rows)}",
         "- Aufteilung: 2-Wochen-Blöcke ab 1.9., abwechselnd Training / Test, die ersten 3 Tage jedes Blocks "
         "fallen weg; über Kreuz (A: ungerade Blöcke Test, B: gerade Blöcke Test)",
         "- Nur auf Training angepasst: Zuordnung Klasse -> Kategorie (alle Karten), Parameter der abgestimmten "
         "Kombination, gelerntes Modell (Einstellungen vorab fest)",
         "- Mass: **Treffer − Fehlalarm** je Kategorie (0 = Raten, 1 = perfekt), Mittel über die Kategorien "
         "mit n ≥ 10. Klammer: 95 %-Intervall des Unterschieds zur App (Bootstrap über Testtage).", ""]
    for fname in res:
        ntr, nte = res[fname]["_n"]
        L += [f"## Fold {fname} (Training {ntr}, Test {nte})", "",
              f"Abgestimmte Kombination: {json.dumps(chosen[fname])}", "",
              "| Karte | Treffer − Fehlalarm (Mittel) | Unterschied zur App | ausgewogen richtig | richtig | "
              + " | ".join(CAT_DE[c] for c in CATS) + " |",
              "|---|---:|---:|---:|---:|" + "---:|" * len(CATS)]
        for mk, title in MODELS:
            s = res[fname][mk]
            ci = res[fname]["_ci"].get(mk)
            diff = s["_mean_j"] - res[fname]["app"]["_mean_j"]
            L.append(f"| {title} | **{_sgn(s['_mean_j'])}** | "
                     + ("–" if mk == "app" else f"{_sgn(diff)}" + (f" [{_sgn(ci[0])}, {_sgn(ci[1])}]" if ci else ""))
                     + f" | {_pct(s['_bal'])} | {_pct(s['_acc'])} | "
                     + " | ".join(f"{_sgn(s[c]['j'])} ({_pct(s[c]['hit'])}/{_pct(s[c]['fa'])})" for c in CATS) + " |")
        L.append("")
    L += ["## Mittel beider Folds", "", "| Karte | Treffer − Fehlalarm | ausgewogen richtig | richtig |", "|---|---:|---:|---:|"]
    for mk, title in MODELS:
        js = [res[f][mk]["_mean_j"] for f in res]
        bs = [res[f][mk]["_bal"] for f in res]
        acs = [res[f][mk]["_acc"] for f in res]
        L.append(f"| {title} | **{_sgn(float(np.mean(js)))}** | {_pct(float(np.mean(bs)))} | {_pct(float(np.mean(acs)))} |")
    L += ["", "Zellen je Kategorie: Treffer − Fehlalarm (Treffer / Fehlalarm). Testkategorien: "
          + ", ".join(f"{CAT_DE[c]} {sum(1 for r in rows if r['obs'] == c)}" for c in CATS) + " (alle Folds)."]
    md = "\n".join(L) + "\n"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(md, encoding="utf-8")
    print("----- Bericht (nur Kennzahlen) -----")
    print(md)


# ================================================================== setup


def cmd_setup(a):
    """Anzahlen je Winter (nur Zahlen) und die Liste der Jobs."""
    from stufen import quellen as Q
    c = Counter(season_of(z.t.isoformat()) for z in Q.lade(a.quelle, None, a.quellen_datei))
    seasons = [s for s, n in sorted(c.items()) if n >= 50 and (not a.winter or s in a.winter)]
    cells = [{"season": s, "shard": k} for s in seasons for k in range(N_SHARDS)]
    print(json.dumps({"counts": {str(k): v for k, v in sorted(c.items())}, "cells": cells}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    su = sub.add_parser("setup")
    su.add_argument("--quelle", default="sf", choices=["sf", "profil", "app"])
    su.add_argument("--quellen-datei", help="Profile (JSONL) oder App-Export (JSON)")
    su.add_argument("--winter", type=int, nargs="*", help="nur diese Winter (Startjahr)")
    r = sub.add_parser("run")
    r.add_argument("--quelle", default="sf", choices=["sf", "profil", "app"])
    r.add_argument("--quellen-datei")
    r.add_argument("--imis-tss", action="store_true", help="IMIS-Oberflächentemperatur als Randbedingung in SNOWPACK")
    r.add_argument("--imis-cache", default="data/imis")
    r.add_argument("--max-orte", type=int, default=0, help="Probe: nur so viele Orte")
    r.add_argument("--teil", type=int, default=0)
    r.add_argument("--teile", type=int, default=1)
    r.add_argument("--model-dir", required=True)
    r.add_argument("--season", type=int, required=True)
    r.add_argument("--shard", type=int, required=True)
    r.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    r.add_argument("--snowpack-bin")
    r.add_argument("--snowpack-libs")
    r.add_argument("--cache", default="data/snowclass_cache")
    r.add_argument("--out", required=True)
    r.add_argument("--no-va", action="store_true", help="nur zum Testen: ohne SNOWPACK")
    t = sub.add_parser("train")
    t.add_argument("--model-dir", required=True)
    t.add_argument("--rows", required=True)
    t.add_argument("--out", required=True)
    a = ap.parse_args()
    {"setup": cmd_setup, "run": cmd_run, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
