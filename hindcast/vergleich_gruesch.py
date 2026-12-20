#!/usr/bin/env python3
"""Vergleich: vier Schneeklassen-Karten für denselben Ausschnitt nebeneinander.

Ausschnitt Grüsch / Danusa (12 x 12 km, 50 m), Mitte DATUM, +-TAGE Tage, je 08 / 12 / 16 Uhr.

  1  Variante A wie in der App   SNOWPACK-Matrix (virtuelle Hänge je Wetterpunkt), pro Zelle
                                 gewichtet wie die App (matrix.build_weights + grid_frames, die
                                 Python-Entsprechung des App-Renderers), Klasse ski6 mit der
                                 App-Konfiguration (config/model_params.yaml: RF_MAP = 1, also mit
                                 Oberflächen-Korrektur)
  2  Regelbasiert                snowclass: eigene Oberflächen-Physik pro Zelle, gemessenes
                                 MeteoSwiss-Wetter, Regelwerk (37 Regeln)
  3  Kombination                 Regelwerk von snowclass, aber die Schneedecke kommt aus
                                 Variante A (Schneehöhe, lockere Schicht und Dichte, Wasser oben,
                                 Kruste und was darunter weich ist, Reif, Kantigkeit, Firnbasis,
                                 nachts gefroren); Wind- und Ereignis-Gedächtnis pro 50-m-Zelle
                                 aus snowclass (Sturmstunden, Luv/Lee/Rinne, Neuschnee, Regen)
  4  Reine SNOWPACK-Klassen      ski18: 18+ Klassen direkt aus dem SNOWPACK-Profil der Zelle,
                                 feste Regeln, ohne Zusammenfassung und ohne Korrektur

Ausgabe: eine eigenständige HTML-Seite mit Zeitregler, vier synchronen Karten, Legenden,
Anteilen und der Übereinstimmung der Karten (auf fünf gemeinsame Gruppen gebracht).

  python hindcast/vergleich_gruesch.py --model-dir ../snow-mapper-v17 --out out/vergleich_gruesch
      [--snowpack-bin .../bin/snowpack --snowpack-libs .../lib]

Variante A läuft dafür lokal (SNOWPACK nötig), nur für die Wetterpunkte um den Ausschnitt,
ab Saisonbeginn auf nacktem Boden wie ein Saison-Neustart der App. Abweichungen zur Live-App:
kein mitgeführter Live-Zustand, keine Niederschlags-Korrektur aus IMIS/Kalibrierung.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ZRH = ZoneInfo("Europe/Zurich")
UTC = timezone.utc

# fünf gemeinsame Gruppen, um die Karten miteinander zu vergleichen
GROUPS = ["Pulver", "Gesetzt / Wind", "Kruste / Hart", "Nass / Firn", "Kein Schnee"]


def group_rules(key):
    return {"fresh_powder": 0, "compact": 1, "wind_pressed": 1, "breakable_crust": 2, "hard_ice": 2,
            "firn": 3, "wet_snow": 3, "snow_free": 4}[key]


def group_label(lab):
    """ski6- und ski18-Etiketten nach Stichwort auf die fünf Gruppen."""
    l = lab.lower()
    if l in ("none", "no_snow", "thin_cover"):
        return 4
    if "wet" in l or "corn" in l:
        return 3
    if "crust" in l or l in ("ice", "hard"):
        return 2
    if "powder" in l or "hoar" in l or "faceted" in l or l == "depth_hoar":
        return 0
    return 1                                    # settled, hard_pack, wind ...


# ------------------------------------------------------------------ Zeitpunkte


def frame_times(date, days, hours):
    d0 = datetime.strptime(date, "%Y-%m-%d").date()
    out = []
    for k in range(-days, days + 1):
        d = d0 + timedelta(days=k)
        for h in hours:
            out.append(datetime(d.year, d.month, d.day, h, tzinfo=ZRH).astimezone(UTC))
    return out


# ------------------------------------------------------------------ 2 Regelbasiert


def run_rules(terr, params, start, end, frames, cache, log, region=None):
    """snowclass vom Saisonbeginn bis `end`; Zustand und Klasse zu jedem Zeitpunkt."""
    from snowclass import rulebook
    from snowclass.config import load_region
    from snowclass.engine import CellForcing, SurfaceState, step
    from snowclass.simulate import terrain_forms
    from snowclass.solar import slope_irradiance, sun_position
    from snowclass.stations import StationDownscaler, load_stations
    from snowclass.terrain import WIND_DIRS

    pe, pr, pt = params["engine"], params["rules"], params["terrain"]
    region = region or load_region("gruesch")
    sts = load_stations(sorted({s for v in region.stations.values() for s in v}), cache)
    src = StationDownscaler(sts, terr, region.stations, pe, start)
    log(f"Regelbasiert: Wetter {src.source}, {src.times[0]:%Y-%m-%d} bis {src.times[-1]:%Y-%m-%d %H} UTC")
    ny, nx = terr.shape
    n = ny * nx
    forms = terrain_forms(terr, pt)
    slope, aspect = terr.slope.ravel(), terr.aspect.ravel()
    horizon = terr.horizon.reshape(terr.horizon.shape[0], -1)
    svf, z = terr.svf.ravel(), terr.elev.ravel()
    sx = 0.5 * terr.sx.reshape(WIND_DIRS, -1) + 0.5 * terr.sx_near.reshape(WIND_DIRS, -1)
    expo_dir = np.clip(np.clip(-sx / pt["sx_scale"], -1, 1) + 0.35 * forms["ridge"] - 0.35 * forms["gully"], -1, 1)
    idx = np.arange(n)
    valid = slope <= pe["max_slope_snow"]
    lat0, lon0 = float(terr.lat.mean()), float(terr.lon.mean())
    want = set(frames)
    state = SurfaceState.empty(n)
    states, out = {}, {}
    for h, t in enumerate(src.times):
        if t > end:
            break
        w = src.hour(h)
        zen, az = sun_position(t - timedelta(minutes=30), lat0, lon0)
        G = slope_irradiance(w["dir"], w["dif"], zen, az, slope, aspect, horizon, svf)
        k = np.round(w["wdir"] / (360.0 / WIND_DIRS)).astype(int) % WIND_DIRS
        step(state, CellForcing(T=w["T"], RH=w["RH"], P=w["P"], wind=w["wind"], expo=expo_dir[k, idx],
                                dz_wind=w["dz_wind"], G=G, cloud=w["cloud"], svf=svf, z=z,
                                shelter=forms["gully"]), pe)
        if t in want:
            cls, conf, sec, rid, act = rulebook.evaluate(state, forms, pr, valid)
            states[t] = state.copy()
            out[t] = (cls.reshape(ny, nx), rid.reshape(ny, nx))
    missing = [t for t in frames if t not in out]
    if missing:
        log(f"  Regelbasiert: {len(missing)} Zeitpunkte ohne Messwetter (nach {src.times[-1]:%d.%m. %H} UTC)")
    return out, states, forms, valid


# ------------------------------------------------------------------ 1 + 4 Variante A


def run_variant_a(terr, date, days, cache, workers, wp_radius_km, log):
    from variant_a import config as VC
    from variant_a import forcing, matrix, subregions, wind
    from variant_a import terrain as VT
    from variant_a.gridding import METS

    win = (datetime.strptime(date, "%Y-%m-%d") - timedelta(days=days),)
    win = (win[0], win[0] + timedelta(hours=(2 * days + 1) * 24 - 1))
    # Saisonbeginn wie die App (1.9.), aber nicht früher, als Open-Meteo die Kurzfristprognosen
    # aufbewahrt (~92 Tage zurück; der Antrieb beginnt 2 Tage vor dem Start)
    earliest = (datetime.now(UTC) - timedelta(days=88)).replace(tzinfo=None, hour=0, minute=0, second=0,
                                                                 microsecond=0)
    ss = max(VC.season_start(win[0]), earliest)
    ng = subregions.load_national_grid()
    e0, n0, e1, n1 = terr.region.bounds
    Ec, Nc = (e0 + e1) / 2, (n0 + n1) / 2
    wps = [w for w in matrix.weather_points(ng)
           if math.hypot(w["e_lv95"] - Ec, w["n_lv95"] - Nc) <= wp_radius_km * 1000]
    runs = matrix.matrix_runs(wps)
    log(f"Variante A: {len(wps)} Wetterpunkte im Umkreis {wp_radius_km:.0f} km, {len(runs)} SNOWPACK-Läufe, "
        f"Saisonbeginn {ss:%Y-%m-%d} (nackter Boden; App: 1.9., Open-Meteo hält ~92 Tage), Fenster {win[0]:%d.%m.} bis {win[1]:%d.%m. %H} UTC")
    # gemessener Niederschlag der letzten Tage, wie live (falls erreichbar)
    obs_blocks = {}
    try:
        from variant_a import obs as obs_mod
        now = datetime.now(UTC).replace(tzinfo=None, minute=0, second=0, microsecond=0)
        if obs_mod.ENABLED and win[1] >= now - timedelta(days=obs_mod.CPC_DAYS):
            obs_blocks, summ = obs_mod.build(wps, now - timedelta(days=obs_mod.CPC_DAYS), now,
                                             cache_dir=VC.WORK_DIR / "obs", keep={})
            log(f"  gemessenes Wetter (wie live): {summ}")
    except Exception as e:                                  # noqa: BLE001
        log(f"  gemessenes Wetter nicht verfügbar ({type(e).__name__}), nur Open-Meteo")
        obs_blocks = {}
    t0 = time.time()
    used = forcing.build_forcing_matrix(wps, runs, date, win, since=ss, obs=obs_blocks)
    wps = [w for w in wps if w["id"] in used]
    runs = [r for r in runs if r["wp"] in {w["id"] for w in wps}]
    log(f"  Antrieb: {len(wps)} Wetterpunkte ({time.time() - t0:.0f} s)")
    if not wps:
        raise SystemExit("Variante A: kein Wetterpunkt hat Antrieb bekommen (Open-Meteo-Ratenlimit?) -- Abbruch")
    sno = VC.WORK_DIR / "vergleich_sno"
    t0 = time.time()
    matrix.advance_state(runs, set(), None, None, win[0], sno, workers=workers, bare=True, cold_from=ss)
    log(f"  Saison bis Fensterbeginn gerechnet ({time.time() - t0:.0f} s)")
    t0 = time.time()
    results, layer_ts, _ = matrix.run_matrix(runs, date, win, 1, 24, workers=workers, sno_src=sno)
    log(f"  Fenster gerechnet: {len(results)}/{len(runs)} Läufe, {len(layer_ts)} Stunden ({time.time() - t0:.0f} s)")
    wp_hourly = {}
    for w in wps:
        f = VC.WORK_DIR / "meteo" / f"{w['id']}.json"
        try:
            wp_hourly[w["id"]] = json.loads(f.read_text())["hourly"]
        except Exception:                                   # noqa: BLE001
            pass
    wind.apply(runs, results, layer_ts, wp_hourly, METS)
    # Raster des Ausschnitts als «NationalGrid» (LV03), wie die App es pro Zelle rechnet
    tile_id = 1
    dem = terr.elev.astype(np.float64)
    slope_, aspect_ = subregions._terrain(dem, terr.region.res)
    g = subregions.NationalGrid(elevation=dem, slope=slope_, aspect=aspect_,
                                tile=np.full(dem.shape, tile_id, np.int32), tile_names={tile_id: "Grüsch"},
                                xll=e0 - 2_000_000, yll=n0 - 1_000_000, cs=terr.region.res,
                                nr=dem.shape[0], nc=dem.shape[1])
    # Schatten mit Gelände rundherum (der Ausschnitt allein hätte am Rand keinen Horizont)
    shade = _shade_buffered(terr, win, VT, subregions)
    W, ci = matrix.build_weights(g, wps, runs, shade=shade)
    return g, runs, results, layer_ts, W, ci, win, ss


def _shade_buffered(terr, win, VT, subregions):
    from snowclass.terrain import _read_dem
    big = _read_dem(terr.region, Path(os.environ["SNOWCLASS_CACHE"]))
    b = int(round(terr.region.horizon_buffer_m / terr.region.res))
    e0, n0, e1, n1 = terr.region.bounds
    gb = subregions.NationalGrid(elevation=big.astype(np.float64), slope=None, aspect=None,
                                 tile=np.ones(big.shape, np.int32), tile_names={1: "x"},
                                 xll=e0 - terr.region.horizon_buffer_m - 2_000_000,
                                 yll=n0 - terr.region.horizon_buffer_m - 1_000_000,
                                 cs=terr.region.res, nr=big.shape[0], nc=big.shape[1])
    sl, asp = subregions._terrain(gb.elevation, gb.cs)
    gb.slope, gb.aspect = sl, asp
    mid = win[0] + (win[1] - win[0]) / 2
    htan = VT.horizon_tan(gb)
    s = VT.shade_fraction(gb, mid, htan)
    ny, nx = terr.shape
    return s[b:b + ny, b:b + nx].astype(np.float32)


def va_frames(g, runs, results, layer_ts, W, ci, want, no_thin=True):
    """Klassen der App (ski6) und reine SNOWPACK-Klassen (ski18) + Kennwerte pro Zelle.

    no_thin: die Regel «dünne Schneedecke» (Schneehöhe < THIN_COVER_HS = 20 cm) aus: jede Zelle
    bekommt die Klasse ihrer Oberfläche; «kein Schnee» bleibt nur unter SK_THIN_POWDER_HS (3 cm,
    App) bzw. 0.5 cm (ski18). Die Oberflächen-Korrektur (RF) darf «dünn» nicht wählen
    (Gewicht 0), sie nimmt dann ihre nächste Klasse."""
    from scipy import sparse
    from variant_a import classify, matrix
    if no_thin:
        classify.THIN_COVER_HS = 0.0
        classify.RF_W_THIN = 0.0
    from variant_a.gridding import METS
    want_naive = {t.astimezone(UTC).replace(tzinfo=None): t for t in want}
    cls = {}
    for dt, fr in matrix.grid_frames(g, runs, results, layer_ts, W, ci):
        if dt in want_naive:
            cls[want_naive[dt]] = (fr["ski6"].copy(), fr["ski18"].copy())
    # Kennwerte wie in grid_frames (gleiche Gewichte, gleiches Gating)
    ok = np.array([r["id"] in results for r in runs])
    Wk = W
    if not ok.all():
        Wk = W.tocsc()[:, np.nonzero(ok)[0]].tocsr()
        rs = np.asarray(Wk.sum(axis=1)).ravel(); rs[rs == 0] = 1.0
        Wk = sparse.diags(1.0 / rs).dot(Wk).tocsr()
    kept = [r for r, o in zip(runs, ok) if o]
    stack = np.stack([results[r["id"]][0] for r in kept])
    ix = {k: i for i, k in enumerate(METS)}
    gated = ("crust_thick_cm", "weak_below_cm", "weak_layer_depth_cm", "sh_surface")
    mets = {}
    for f, dt in enumerate(layer_ts):
        if dt not in want_naive:
            continue
        T = stack[:, f, :]
        extra = np.column_stack([(T[:, ix[k]] > 0) for k in gated]).astype(np.float32)
        Gm = Wk.dot(np.column_stack([T, extra]))
        full = np.zeros((len(METS) + len(gated), g.nr * g.nc), np.float32)
        full[:, ci] = Gm.T
        m = {k: full[i] for k, i in ix.items()}
        for j, k in enumerate(gated):
            m[k] = np.where(full[len(METS) + j] >= classify.CRUST_GATE, m[k], 0.0)
        valid = np.zeros(g.nr * g.nc, bool); valid[ci] = True
        m["_valid"] = valid
        mets[want_naive[dt]] = m
    return cls, mets


def _mask(cls2d, valid_flat, shape):
    """Zellen ohne Gewicht von Variante A: keine Aussage (255), damit «kein Schnee» (0) sichtbar bleibt."""
    c = np.array(cls2d, np.uint8, copy=True)
    c[~valid_flat.reshape(shape)] = 255
    return c


# ------------------------------------------------------------------ 3 Kombination


def combine(state_rules, m, forms, params, valid_rules):
    """Regelwerk von snowclass auf der Schneedecke von Variante A."""
    from snowclass import rulebook
    from snowclass.engine import SUN_CRUST, WIND_CRUST
    from variant_a import classify as VCL
    s = state_rules.copy()
    v = m["_valid"]
    crust = m["crust_thick_cm"] > 0
    pw = m["powder_depth_cm"]

    def put(name, val):
        getattr(s, name)[v] = np.asarray(val, np.float32)[v]

    put("hs", m["total_hs_cm"])
    put("loose_cm", np.where(crust, 0.0, pw))                       # Kruste oben: nichts Lockeres darüber
    dens = np.where(m["dens_0_20"] > 0, m["dens_0_20"], m["surface_density"])
    put("loose_rho", np.where(pw > 0.5, np.maximum(m["surface_density"], 50.0), dens))
    put("facet", m["powder_facet"])
    put("hoar", m["sh_surface"])
    put("lwc", 2.0 * m["surface_lw"])                               # % Volumen -> mm in den obersten 2 cm
    put("wet_depth", m["soft_top_cm"])
    put("crust_cm", m["crust_thick_cm"])
    put("crust_depth", np.zeros_like(pw))
    put("soft_below", np.where(crust, pw + m["weak_below_cm"], 0.0))
    kind = np.where(m["sun_crust"] >= 0.5, SUN_CRUST,
                    np.where(m["wind_scour"] >= VCL.WIND_MIN, WIND_CRUST,
                             np.where(s.crust_kind > 0, s.crust_kind, SUN_CRUST)))
    s.crust_kind[v] = np.where(crust, kind, 0)[v].astype(np.int8)
    cyc = np.where(m["mf_base_cm"] >= VCL.SULZ_BASE_MIN, 2.0, np.where(m["mf_base_cm"] > 0, 1.0, 0.0))
    put("mf_cycles", np.maximum(cyc, np.where(crust, s.mf_cycles, 0.0)))
    put("frz12", np.where(m["refrozen"] >= 0.5, 4.0, np.minimum(s.frz12, 1.0)))
    cls, conf, sec, rid, act = rulebook.evaluate(s, forms, params["rules"], valid_rules & v)
    return cls, rid


# ------------------------------------------------------------------ HTML


def _png_b64(arr_rgba):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr_rgba, "RGBA").save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def _png_b64_rgb(arr):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


WMTS = ("https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.pixelkarte-farbe-winter/default/current/3857/"
        "{z}/{x}/{y}.jpeg")


def _basemap(bounds, max_px=2400):
    """swisstopo-Winterkarte für die Bounds als ein JPEG (Web Mercator, genau auf die Bounds
    zugeschnitten), base64. None, wenn die Kacheln nicht zu holen sind."""
    import requests
    from PIL import Image
    (south, west), (north, east) = bounds

    def px(lat, lon, z):
        n = 256 * 2 ** z
        x = (lon + 180) / 360 * n
        s = math.sin(math.radians(lat))
        y = (0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * n
        return x, y
    z = 16
    while z > 8:
        x0, y0 = px(north, west, z); x1, y1 = px(south, east, z)
        if x1 - x0 <= max_px:
            break
        z -= 1
    tx0, ty0, tx1, ty1 = int(x0 // 256), int(y0 // 256), int(x1 // 256), int(y1 // 256)
    mosaic = Image.new("RGB", ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256), (240, 240, 240))
    s = requests.Session()
    s.headers["User-Agent"] = "snow-research-vergleich/1.0"
    try:
        for tx in range(tx0, tx1 + 1):
            for ty in range(ty0, ty1 + 1):
                r = s.get(WMTS.format(z=z, x=tx, y=ty), timeout=30)
                r.raise_for_status()
                mosaic.paste(Image.open(io.BytesIO(r.content)).convert("RGB"), ((tx - tx0) * 256, (ty - ty0) * 256))
    except Exception as e:                                  # noqa: BLE001
        print(f"  Grundkarte nicht geholt ({type(e).__name__}) -- Kacheln werden im Browser geladen")
        return None
    crop = mosaic.crop((round(x0 - tx0 * 256), round(y0 - ty0 * 256), round(x1 - tx0 * 256), round(y1 - ty0 * 256)))
    buf = io.BytesIO()
    crop.save(buf, "JPEG", quality=82, optimize=True)
    print(f"  Grundkarte: Zoom {z}, {crop.size[0]} x {crop.size[1]} px, {len(buf.getvalue()) // 1024} KB")
    return base64.b64encode(buf.getvalue()).decode()


def _inline_leaflet(html):
    """Leaflet direkt einbetten, damit die Seite ohne Zugriff auf unpkg.com läuft."""
    import requests
    try:
        css = requests.get("https://unpkg.com/leaflet@1.9.4/dist/leaflet.css", timeout=30).text
        js = requests.get("https://unpkg.com/leaflet@1.9.4/dist/leaflet.js", timeout=30).text
        if "Leaflet" not in js[:2000]:
            raise ValueError("unerwartete Antwort")
    except Exception as e:                                  # noqa: BLE001
        print(f"  Leaflet nicht eingebettet ({type(e).__name__}) -- wird im Browser von unpkg geladen")
        return html
    html = html.replace('<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">',
                        "<style>" + css + "</style>")
    return html.replace('<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>',
                        "<script>" + js.replace("</script>", "<\\/script>") + "</script>")


def build_html(terr, frames, layers, out_path, meta):
    """layers: [{key, title, sub, legend:[{id,label,rgb}], frames:{t: (cls2d uint8, rule2d|None)}, nodata}]"""
    from snowclass.export import _warp, _warp_setup
    dst = _warp_setup(terr)
    south, west, north, east = dst[3]
    bounds = [[south, west], [north, east]]
    payload = {"bounds": bounds, "meta": meta, "groups": GROUPS, "basemap": _basemap(bounds),
               "times": [t.isoformat() for t in frames], "layers": []}
    stats = {"share": {}, "agree": {}}
    grp_maps = {}
    for L in layers:
        lut = np.zeros((256, 4), np.uint8)
        for e in L["legend"]:
            lut[e["id"]] = (*e["rgb"], 230)
        lut[L["nodata"]] = (0, 0, 0, 0)
        gl = np.full(256, 255, np.uint8)
        for e in L["legend"]:
            gl[e["id"]] = e["group"]
        imgs, dats, shares = [], [], []
        for t in frames:
            if t not in L["frames"]:
                imgs.append(None); dats.append(None); shares.append(None)
                continue
            c, r = L["frames"][t]
            cw = _warp(c.astype(np.uint8), terr, dst, L["nodata"])
            rw = _warp((r if r is not None else np.zeros_like(c)).astype(np.uint8), terr, dst, 0)
            imgs.append(_png_b64(lut[cw]))
            dats.append(_png_b64_rgb(np.dstack([cw, rw, gl[cw]])))
            ok = c != L["nodata"]
            vals, cnt = np.unique(c[ok], return_counts=True)
            shares.append({int(k): round(float(n) / ok.sum(), 4) for k, n in zip(vals, cnt)} if ok.any() else {})
            grp_maps.setdefault(L["key"], {})[t] = np.where(ok, gl[c], 255)
        payload["layers"].append({"key": L["key"], "title": L["title"], "sub": L["sub"],
                                  "legend": L["legend"], "rules": L.get("rules"),
                                  "img": imgs, "dat": dats, "share": shares})
    # Übereinstimmung der Gruppen je Kartenpaar (gültige Zellen beider Karten)
    keys = [L["key"] for L in layers]
    agree = []
    for t in frames:
        row = {}
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                A, B = grp_maps.get(a, {}).get(t), grp_maps.get(b, {}).get(t)
                if A is None or B is None:
                    continue
                ok = (A != 255) & (B != 255)
                if ok.any():
                    row[f"{a}|{b}"] = round(float((A[ok] == B[ok]).mean()), 3)
        agree.append(row)
    payload["agree"] = agree
    # Gruppenanteile je Karte und Zeitpunkt
    gshare = {}
    for k, d in grp_maps.items():
        gshare[k] = []
        for t in frames:
            G = d.get(t)
            if G is None:
                gshare[k].append(None)
                continue
            ok = G != 255
            gshare[k].append([round(float((G[ok] == j).mean()), 3) if ok.any() else 0 for j in range(len(GROUPS))])
    payload["gshare"] = gshare
    tpl = (Path(__file__).resolve().parent / "vergleich_template.html").read_text(encoding="utf-8")
    html = _inline_leaflet(tpl.replace("/*__DATA__*/null", json.dumps(payload, ensure_ascii=False)))
    Path(out_path).write_text(html, encoding="utf-8")


# ------------------------------------------------------------------ main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--date", default="2026-12-12")
    ap.add_argument("--days", type=int, default=3)
    ap.add_argument("--hours", default="8,12,16")
    ap.add_argument("--half-km", type=float, default=12.0,
                    help="halbe Kantenlänge des Ausschnitts um Grüsch (12 = 24 x 24 km)")
    ap.add_argument("--wp-radius-km", type=float, default=None,
                    help="Wetterpunkte von Variante A im Umkreis (Standard: halbe Diagonale + 12 km)")
    ap.add_argument("--keep-thin", action="store_true", help="Regel «wenig Schnee» behalten")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--snowpack-bin")
    ap.add_argument("--snowpack-libs")
    ap.add_argument("--out", default="out/vergleich_gruesch")
    a = ap.parse_args()
    model = Path(a.model_dir).resolve()
    sys.path.insert(0, str(model))
    if a.snowpack_bin:
        os.environ["SNOWPACK_BIN"] = a.snowpack_bin
    if a.snowpack_libs:
        os.environ["SNOWPACK_LIBS"] = a.snowpack_libs
    cache = model / "data" / "snowclass_cache"
    os.environ["SNOWCLASS_CACHE"] = str(cache)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    log = lambda *x: print(*x, flush=True)  # noqa: E731

    from snowclass import classes as SC
    from snowclass import rulebook
    from snowclass.config import load_params, load_region
    from snowclass.terrain import build_terrain
    from variant_a import classify as VCL
    from variant_a import config as VC

    params = load_params()
    base = load_region("gruesch")
    Ec = (base.bounds[0] + base.bounds[2]) / 2
    Nc = (base.bounds[1] + base.bounds[3]) / 2
    h = a.half_km * 1000
    from snowclass.config import Region
    region = Region(key=f"gruesch_{int(2 * a.half_km)}km", name=f"Grüsch ({2 * a.half_km:.0f} x {2 * a.half_km:.0f} km)",
                    bounds=(Ec - h, Nc - h, Ec + h, Nc + h), res=base.res,
                    horizon_buffer_m=base.horizon_buffer_m, weather_grid=base.weather_grid, stations=base.stations)
    if a.wp_radius_km is None:
        a.wp_radius_km = math.hypot(h, h) / 1000 + 12
    if not a.keep_thin:
        # Regelwerk: «Aper» nur noch ohne Schnee (< 3 cm), keine Schwelle nach Rauigkeit
        params["rules"].update({"hs_min_base": 3.0, "hs_min_per_m_rough": 0.0, "hs_min_max": 3.0})
    terr = build_terrain(region, cache)
    frames = frame_times(a.date, a.days, [int(h) for h in a.hours.split(",")])
    log(f"Ausschnitt {region.name}, {terr.shape[1]} x {terr.shape[0]} Zellen à 50 m, {len(frames)} Zeitpunkte "
        f"{frames[0].astimezone(ZRH):%d.%m. %H:%M} bis {frames[-1].astimezone(ZRH):%d.%m. %H:%M}")

    # 1 + 4  Variante A
    g, runs, results, layer_ts, W, ci, win, ss = run_variant_a(terr, a.date, a.days, cache, a.workers,
                                                           a.wp_radius_km, log)
    va_cls, va_mets = va_frames(g, runs, results, layer_ts, W, ci, frames, no_thin=not a.keep_thin)
    log(f"  Variante A: {len(va_cls)} Zeitpunkte gezeichnet")
    # 2  Regelbasiert (gleicher Saisonbeginn wie Variante A)
    start = ss.replace(tzinfo=UTC)
    rules_out, rules_states, forms, valid_rules = run_rules(terr, params, start, frames[-1], frames, cache, log,
                                                           region=region)
    # 3  Kombination
    comb = {}
    for t in frames:
        if t in rules_states and t in va_mets:
            c, r = combine(rules_states[t], va_mets[t], forms, params, valid_rules)
            comb[t] = (c.reshape(terr.shape), r.reshape(terr.shape))
    log(f"  Kombination: {len(comb)} Zeitpunkte")

    # Legenden
    leg_rules = [{"id": i, "label": f"{e} {l}", "rgb": list(rgb), "group": group_rules(k)}
                 for i, (k, l, e, rgb) in enumerate(SC.CLASSES)]
    thin6 = VCL.SKI6_LABELS.index("thin_cover")
    leg6 = [{"id": i, "label": VCL.SKI6_DE[i], "rgb": list(VCL.SKI6_RGBA[i][:3]),
             "group": group_label(VCL.SKI6_LABELS[i])} for i in range(1, len(VCL.SKI6_LABELS))
            if a.keep_thin or i != thin6]
    leg18 = [{"id": i, "label": VCL.SKI_DE[i] if i < len(VCL.SKI_DE) else VCL.SKI_LABELS[i],
              "rgb": list(VCL.SKI_RGBA.get(i, (128, 128, 128, 0))[:3]),
              "group": group_label(VCL.SKI_LABELS[i])} for i in range(1, len(VCL.SKI_LABELS))
             if a.keep_thin or VCL.SKI_LABELS[i] != "thin_cover"]
    # «kein Schnee» sichtbar machen (in der App durchsichtig): eigene Farbe in allen Karten
    none_rgb = [146, 102, 66]
    if not a.keep_thin:
        leg6.insert(0, {"id": 0, "label": "kein Schnee (< 3 cm)", "rgb": none_rgb, "group": 4})
        leg18.insert(0, {"id": 0, "label": "kein Schnee", "rgb": none_rgb, "group": 4})
    rules_tab = {r["id"]: f"{r['group']}{r['id']} {r['name']}" for r in rulebook.rules_table()}
    na6 = 0
    layers = [
        {"key": "app", "title": "1 · Variante A wie in der App",
         "sub": "SNOWPACK-Matrix, pro Zelle gewichtet wie die App, ski6 mit Oberflächen-Korrektur (RF)",
         "legend": leg6, "nodata": 255 if not a.keep_thin else na6,
         "frames": {t: (_mask(v[0], va_mets[t]["_valid"], terr.shape), None) for t, v in va_cls.items()}},
        {"key": "rules", "title": "2 · Regelbasiert (snowclass)",
         "sub": "eigene Oberflächen-Physik pro 50-m-Zelle, MeteoSwiss-Messungen, 37 Regeln",
         "legend": leg_rules, "nodata": SC.NODATA, "frames": rules_out, "rules": rules_tab},
        {"key": "comb", "title": "3 · Kombination Regeln + Variante A",
         "sub": "Regelwerk auf der Schneedecke von Variante A, Wind/Ereignisse pro Zelle aus snowclass",
         "legend": leg_rules, "nodata": SC.NODATA, "frames": comb, "rules": rules_tab},
        {"key": "pure", "title": "4 · Reine SNOWPACK-Klassen (ski18)",
         "sub": "Klassen direkt aus dem SNOWPACK-Profil, feste Regeln, ohne Korrektur",
         "legend": leg18, "nodata": 255 if not a.keep_thin else 0,
         "frames": {t: (_mask(v[1], va_mets[t]["_valid"], terr.shape), None) for t, v in va_cls.items()}},
    ]
    meta = {"region": f"{region.name}, 50 m", "date": a.date, "days": a.days,
            "created": datetime.now(UTC).isoformat(), "va_runs": len(runs), "va_ok": len(results),
            "season_start": start.date().isoformat(),
            "notes": "Variante A lokal nachgerechnet: Saison ab nacktem Boden, kein mitgeführter Live-Zustand, "
                     "keine IMIS-/Kalibrier-Korrektur des Niederschlags. "
                     + ("Regel «wenig / dünne Schneedecke» in allen Karten aus: jede Zelle mit Schnee bekommt die Klasse "
                        "ihrer Oberfläche, «kein Schnee» nur unter 3 cm. " if not a.keep_thin else "")
                     + "Gruppen für den Vergleich: "
                     + ", ".join(GROUPS) + "."}
    html = out / "vergleich_gruesch.html"
    meta["basemap"] = "swisstopo Landeskarte Winter (eingebettet)"
    build_html(terr, frames, layers, html, meta)
    log(f"fertig in {time.time() - t_start:.0f} s -> {html}")


if __name__ == "__main__":
    main()
