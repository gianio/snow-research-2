#!/usr/bin/env python3
"""Die vier Schneeklassen-Karten (wie vergleich_gruesch.py) gegen die SF-Oberflächenmeldungen,
an der exakten 50-m-Zelle der Meldung und zur Meldestunde, für einen ganzen Winter.

  1  Variante A wie in der App   ski6 mit Oberflächen-Korrektur (RF), App-Gewichtung pro Zelle
  2  Regelbasiert                snowclass, gemessenes MeteoSwiss-Wetter (historische Dateien)
  3  Kombination                 Regelwerk auf der Schneedecke von Variante A
  4  Reine SNOWPACK-Klassen      ski18
Alle ohne die Klasse «wenig / dünne Schneedecke» (wie die letzten Karten).

Ziele: jede SF-Meldung im Ausschnitt (24 x 24 km um Grüsch) und jede genannte Exposition (Nord / Süd /
flach); verglichen wird an der Zelle, die die Koordinate enthält, auch wenn deren Exposition nicht zur
genannten passt (im Bericht getrennt ausgewiesen).

Variante A: Saison ab 1.9. auf nacktem Boden, Antrieb aus dem Prognose-Archiv von Open-Meteo.
SNOWPACK schreibt nur in den Tagen mit Meldungen Profile; dazwischen wird durchgerechnet.

Datenschutz: Die Meldungen kommen nur aus den Secrets SF1.. und verlassen den Runner nicht. Ins Log und
in den Bericht kommen nur Anzahlen und Anteile, keine Orte, Zeiten oder einzelnen Meldungen.

  python hindcast/sf_vergleich_gruesch.py --model-dir model --season 2024 --out out/sf_vergleich
"""
from __future__ import annotations

import argparse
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

SF_CATS = ["LOOSE_NEW_SNOW", "LOOSE_FACETS", "SURFACE_HOAR_SMALL", "SURFACE_HOAR_LARGE", "HARD", "BREAKABLE",
           "UNEVEN", "MOIST"]
SF_DE = {"LOOSE_NEW_SNOW": "locker (Neuschnee)", "LOOSE_FACETS": "locker (kantig)",
         "SURFACE_HOAR_SMALL": "Reif klein", "SURFACE_HOAR_LARGE": "Reif gross", "HARD": "tragfähig",
         "BREAKABLE": "brüchig", "UNEVEN": "unregelmässig (Wind)", "MOIST": "feucht"}
# grob: locker / fest / nass, wie man am Hang zuerst unterscheidet
SF_COARSE = {"LOOSE_NEW_SNOW": "locker", "LOOSE_FACETS": "locker", "SURFACE_HOAR_SMALL": "locker",
             "SURFACE_HOAR_LARGE": "locker", "HARD": "fest", "BREAKABLE": "fest", "UNEVEN": "fest", "MOIST": "nass"}
GROUP_COARSE = {0: "locker", 1: "fest", 2: "fest", 3: "nass", 4: "kein Schnee"}

# streng: welche Klasse jeder Karte zu welcher Beobachtung passt
POWDER6 = {"powder_0_10", "powder_10_20", "powder_20_30", "powder_30_40", "powder_gt_40"}
POWDER18 = {"thin_powder", "powder", "good_powder", "deep_powder"}
STRICT = {
    "rules": {"LOOSE_NEW_SNOW": {"fresh_powder"}, "LOOSE_FACETS": {"fresh_powder"},
              "SURFACE_HOAR_SMALL": {"fresh_powder", "compact"}, "SURFACE_HOAR_LARGE": {"fresh_powder", "compact"},
              "HARD": {"compact", "hard_ice"}, "BREAKABLE": {"breakable_crust"},
              "UNEVEN": {"wind_pressed", "hard_ice"}, "MOIST": {"wet_snow", "firn"}},
    "ski6": {"LOOSE_NEW_SNOW": POWDER6, "LOOSE_FACETS": POWDER6 | {"loose_faceted"},
             "SURFACE_HOAR_SMALL": POWDER6 | {"loose_faceted", "settled"},
             "SURFACE_HOAR_LARGE": POWDER6 | {"loose_faceted", "settled"},
             "HARD": {"hard", "settled"}, "BREAKABLE": {"crust"}, "UNEVEN": {"hard"}, "MOIST": {"wet", "corn"}},
    "ski18": {"LOOSE_NEW_SNOW": POWDER18, "LOOSE_FACETS": POWDER18 | {"depth_hoar"},
              "SURFACE_HOAR_SMALL": POWDER18 | {"surface_hoar", "settled"},
              "SURFACE_HOAR_LARGE": POWDER18 | {"surface_hoar", "settled"},
              "HARD": {"ice", "carrying_crust", "carrying_crust_over_weak", "hard_pack", "settled", "wind_packed"},
              "BREAKABLE": {"breaking_crust", "breaking_crust_over_powder", "breaking_crust_over_weak",
                            "fine_crust", "fine_crust_over_powder", "fine_crust_over_weak"},
              "UNEVEN": {"wind_packed", "wind_slab", "hard_pack"}, "MOIST": {"spring_corn", "wet_powder"}},
}
MAPS = [("app", "1 · Variante A wie in der App", "ski6"), ("rules", "2 · Regelbasiert (snowclass)", "rules"),
        ("comb", "3 · Kombination Regeln + Variante A", "rules"), ("pure", "4 · Reine SNOWPACK-Klassen (ski18)", "ski18")]


def side_matches(side, aspect, slope):
    if side == "flat":
        return slope < 10
    target = 0.0 if side == "north" else 180.0
    return slope >= 10 and abs((aspect - target + 180) % 360 - 180) <= 45


# ------------------------------------------------------------------ Ziele


def load_targets(terr, season, log):
    import surf_obs as SO
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, 2056, always_xy=True)
    e0, n0, e1, n1 = terr.region.bounds
    res = terr.region.res
    ny, nx = terr.shape
    targets = []
    n_obs = 0
    for r in SO.load():
        y, m = int(r["t"][:4]), int(r["t"][5:7])
        if (y if m >= 9 else y - 1) != season:
            continue
        E, N = tr.transform(r["lon"], r["lat"])
        if not (e0 <= E < e1 and n0 <= N < n1):
            continue
        t = datetime.fromisoformat(r["t"][:16]).replace(tzinfo=UTC)
        t = (t + timedelta(minutes=30)).replace(minute=0)
        i, j = int((n1 - N) // res), int((E - e0) // res)
        cell = i * nx + j
        n_obs += 1
        for side in ("north", "south", "flat"):
            cat = r.get(side)
            if cat in SF_CATS:
                targets.append({"cell": cell, "t": t, "side": side, "obs": cat,
                                "aspect": float(terr.aspect.ravel()[cell]),
                                "slope": float(terr.slope.ravel()[cell]),
                                "elev": float(terr.elev.ravel()[cell])})
    log(f"SF: {n_obs} Meldungen im Ausschnitt im Winter {season}/{(season + 1) % 100:02d}, "
        f"{len(targets)} Ziele (Meldung x Exposition), {len({x['cell'] for x in targets})} Zellen, "
        f"{len({x['t'] for x in targets})} Stunden")
    return targets


# ------------------------------------------------------------------ Regelbasiert auf den Zielzellen


class _Sub:
    """Die Zielzellen als flaches Gelände (Form (1, n)), wie engine/stations es erwarten."""

    def __init__(self, terr, cells):
        c = np.asarray(cells)
        f = lambda a: a.reshape(-1)[c][None]                  # noqa: E731
        g = lambda a: a.reshape(a.shape[0], -1)[:, c][:, None, :]  # noqa: E731
        self.elev, self.slope, self.aspect = f(terr.elev), f(terr.slope), f(terr.aspect)
        self.svf, self.rough, self.tpi_s, self.tpi_l = f(terr.svf), f(terr.rough), f(terr.tpi_s), f(terr.tpi_l)
        self.lat, self.lon = f(terr.lat), f(terr.lon)
        self.horizon, self.sx, self.sx_near = g(terr.horizon), g(terr.sx), g(terr.sx_near)

    @property
    def shape(self):
        return self.elev.shape


def run_rules_cells(terr, region, cells, hours, params, start, cache, log):
    from snowclass import rulebook
    from snowclass.engine import CellForcing, SurfaceState, step
    from snowclass.simulate import terrain_forms
    from snowclass.solar import slope_irradiance, sun_position
    from snowclass.terrain import WIND_DIRS
    from snowclass_ext.stations import StationDownscaler, load_stations

    pe, pr, pt = params["engine"], params["rules"], params["terrain"]
    sub = _Sub(terr, cells)
    end = max(hours) + timedelta(hours=1)
    abbrs = sorted({s for v in region.stations.values() for s in v})
    sts = load_stations(abbrs, cache, since=start - timedelta(hours=1), until=end)
    src = StationDownscaler(sts, sub, region.stations, pe, start, end)
    log(f"Regelbasiert: {len(cells)} Zellen, Wetter {src.source}, {src.times[0]:%Y-%m-%d} bis {src.times[-1]:%Y-%m-%d %H} UTC")
    n = len(cells)
    forms = terrain_forms(sub, pt)
    slope, aspect = sub.slope.ravel(), sub.aspect.ravel()
    horizon = sub.horizon.reshape(sub.horizon.shape[0], -1)
    svf, z = sub.svf.ravel(), sub.elev.ravel()
    sx = 0.5 * sub.sx.reshape(WIND_DIRS, -1) + 0.5 * sub.sx_near.reshape(WIND_DIRS, -1)
    expo_dir = np.clip(np.clip(-sx / pt["sx_scale"], -1, 1) + 0.35 * forms["ridge"] - 0.35 * forms["gully"], -1, 1)
    idx = np.arange(n)
    valid = slope <= pe["max_slope_snow"]
    lat0, lon0 = float(sub.lat.mean()), float(sub.lon.mean())
    want = set(hours)
    state = SurfaceState.empty(n)
    states, out = {}, {}
    for h, t in enumerate(src.times):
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
            out[t] = (cls.copy(), rid.copy())
    log(f"  Regelbasiert: {len(out)}/{len(want)} Stunden ausgewertet")
    return out, states, forms, valid


# ------------------------------------------------------------------ Variante A über den Winter


def _windows(hours):
    """Aufeinanderfolgende Meldetage zu Fenstern von höchstens 7 Tagen."""
    days = sorted({t.date() for t in hours})
    out, cur = [], [days[0]]
    for d in days[1:]:
        if (d - cur[-1]).days == 1 and len(cur) < 7:
            cur.append(d)
        else:
            out.append(cur); cur = [d]
    out.append(cur)
    return [(datetime(c[0].year, c[0].month, c[0].day), datetime(c[-1].year, c[-1].month, c[-1].day, 23))
            for c in out]


def run_variant_a_season(terr, cells, hours, season, workers, wp_radius_km, log):
    """{t: {cell: (ski6_label, ski18_label, metrics dict)}} an den Zielzellen und -stunden."""
    from scipy import sparse
    from variant_a import classify as VCL
    from variant_a import config as VC
    from variant_a import forcing, matrix, subregions, wind
    from variant_a import terrain as VT
    from variant_a.gridding import METS
    import vergleich_gruesch as V

    VCL.THIN_COVER_HS = 0.0                       # ohne Regel «dünne Schneedecke», wie die Karten
    VCL.RF_W_THIN = 0.0
    forcing._recent = lambda end_iso: False       # immer das Prognose-Archiv (wie run_model.py)
    ss = datetime(season, 9, 1)
    wins = _windows(hours)
    end = wins[-1][1]
    ng = subregions.load_national_grid()
    e0, n0, e1, n1 = terr.region.bounds
    Ec, Nc = (e0 + e1) / 2, (n0 + n1) / 2
    wps = [w for w in matrix.weather_points(ng)
           if math.hypot(w["e_lv95"] - Ec, w["n_lv95"] - Nc) <= wp_radius_km * 1000]
    runs = matrix.matrix_runs(wps)
    log(f"Variante A: {len(wps)} Wetterpunkte, {len(runs)} Läufe, Saison {ss:%Y-%m-%d} bis {end:%Y-%m-%d}, "
        f"{len(wins)} Fenster mit Meldungen ({sum((b - a).days + 1 for a, b in wins)} Tage)")
    t0 = time.time()
    used = forcing.build_forcing_matrix(wps, runs, end.strftime("%Y-%m-%d"), (ss, end), since=ss)
    wps = [w for w in wps if w["id"] in used]
    keep = {w["id"] for w in wps}
    runs = [r for r in runs if r["wp"] in keep]
    log(f"  Antrieb: {len(wps)} Wetterpunkte ({time.time() - t0:.0f} s)")
    if not wps:
        raise SystemExit("Variante A: kein Antrieb")
    wp_hourly = {}
    for w in wps:
        try:
            wp_hourly[w["id"]] = json.loads((VC.WORK_DIR / "meteo" / f"{w['id']}.json").read_text())["hourly"]
        except Exception:                                   # noqa: BLE001
            pass
    # Raster wie in vergleich_gruesch: App-Gewichte pro Zelle, Schatten mit Gelände rundherum
    dem = terr.elev.astype(np.float64)
    sl, asp = subregions._terrain(dem, terr.region.res)
    g = subregions.NationalGrid(elevation=dem, slope=sl, aspect=asp, tile=np.ones(dem.shape, np.int32),
                                tile_names={1: "x"}, xll=e0 - 2_000_000, yll=n0 - 1_000_000,
                                cs=terr.region.res, nr=dem.shape[0], nc=dem.shape[1])
    mid = ss + (end - ss) / 2
    shade = V._shade_buffered(terr, (mid - timedelta(days=1), mid + timedelta(days=1)), VT, subregions)
    W, ci = matrix.build_weights(g, wps, runs, shade=shade)
    row_of = {int(c): k for k, c in enumerate(ci)}
    rows = [row_of.get(int(c), -1) for c in cells]
    have = np.array([r >= 0 for r in rows])
    Wc = W.tocsr()[[r for r in rows if r >= 0]]
    ix = {k: i for i, k in enumerate(METS)}
    gated = ("crust_thick_cm", "weak_below_cm", "weak_layer_depth_cm", "sh_surface")
    want_by_naive = defaultdict(list)
    for t in hours:
        want_by_naive[t.astimezone(UTC).replace(tzinfo=None)].append(t)
    out = {}
    prev_dir, prev_t = None, None
    for k, (w0, w1) in enumerate(wins):
        t0 = time.time()
        sno = VC.WORK_DIR / f"sf_sno_{k}"
        if prev_dir is None:
            matrix.advance_state(runs, set(), None, None, w0, sno, workers=workers, bare=True, cold_from=ss)
        else:
            matrix.advance_state(runs, {r["id"] for r in runs}, prev_dir, prev_t, w0, sno, workers=workers)
            shutil.rmtree(prev_dir, ignore_errors=True)
        results, layer_ts, _ = matrix.run_matrix(runs, w0.strftime("%Y-%m-%d"), (w0, w1), 1, 24,
                                                 workers=workers, sno_src=sno)
        wind.apply(runs, results, layer_ts, wp_hourly, METS)
        prev_dir, prev_t = sno, w0
        ok = np.array([r["id"] in results for r in runs])
        Wk = Wc
        if not ok.all():
            Wk = Wc.tocsc()[:, np.nonzero(ok)[0]].tocsr()
            rs = np.asarray(Wk.sum(axis=1)).ravel(); rs[rs == 0] = 1.0
            Wk = sparse.diags(1.0 / rs).dot(Wk).tocsr()
        stack = np.stack([results[r["id"]][0] for r, o in zip(runs, ok) if o])
        nf = 0
        for f, dt in enumerate(layer_ts):
            if dt not in want_by_naive:
                continue
            T = stack[:, f, :]
            extra = np.column_stack([(T[:, ix[kk]] > 0) for kk in gated]).astype(np.float32)
            Gm = Wk.dot(np.column_stack([T, extra]))           # (Zielzellen mit Gewicht, METS+gates)
            full = np.zeros((len(cells), Gm.shape[1]), np.float32)
            full[have] = Gm
            m = {kk: full[:, i] for kk, i in ix.items()}
            for j, kk in enumerate(gated):
                m[kk] = np.where(full[:, len(METS) + j] >= VCL.CRUST_GATE, m[kk], 0.0)
            m["_valid"] = have.copy()
            ski6 = VCL.classify_ski6(m["total_hs_cm"], m["powder_depth_cm"], m["crust_thick_cm"],
                                     m["surface_density"], m["surface_lw"], m.get("soft_top_cm"),
                                     m.get("mf_base_cm"), m.get("refrozen"), m.get("powder_facet"),
                                     m.get("wind_scour"), sun=m.get("sun_crust"),
                                     rf={kk: v for kk, v in m.items() if kk.startswith("rf_")} or None)
            ski6 = VCL.old_powder_as_powder(ski6, m["powder_depth_cm"])
            ski18 = VCL.classify_grid_metrics(
                m["total_hs_cm"], m["powder_depth_cm"], m["crust_thick_cm"], m["powder_dd"], m["powder_lw"],
                m["surface_density"], m["surface_hardness"], m["surface_lw"], m["weak_below_cm"],
                sh=m["sh_surface"], drift=m["drift_load"], scour=m["wind_scour"])
            for t in want_by_naive[dt]:
                out[t] = (np.asarray(ski6), np.asarray(ski18), m)
            nf += 1
        log(f"  Fenster {k + 1}/{len(wins)} {w0:%d.%m.}-{w1:%d.%m.}: {len(results)}/{len(runs)} Läufe, "
            f"{nf} Meldestunden ({time.time() - t0:.0f} s)")
    if prev_dir is not None:
        shutil.rmtree(prev_dir, ignore_errors=True)
    return out


# ------------------------------------------------------------------ Bericht


def _pct(a, n):
    return f"{100 * a / n:.0f} %" if n else "–"


def report(rows, season, meta):
    L = [f"# Vier Schneeklassen-Karten gegen die SF-Oberflächenmeldungen · Grüsch 24 x 24 km · "
         f"Winter {season}/{(season + 1) % 100:02d}", "",
         "Nur zusammengefasste Zahlen. Verglichen an der exakten 50-m-Zelle der Meldung und zur Meldestunde.",
         "Alle Karten ohne die Klasse «wenig / dünne Schneedecke».", "",
         f"- Ziele (Meldung x Exposition): **{meta['n_targets']}** aus {meta['n_obs']} Meldungen, "
         f"{meta['n_cells']} Zellen, {meta['n_hours']} Meldestunden",
         f"- davon passt die Exposition der Zelle zur genannten: {meta['n_match']} "
         "(Nord/Süd: Zelle ±45° und ≥ 10° steil, flach: < 10°)", "",
         "**Streng**: Die Klasse passt zur Beobachtung (locker → Pulver, tragfähig → hart/gesetzt, brüchig → "
         "Bruchharsch/Kruste, Wind → windgepresst/hart, feucht → nass/Sulz, Reif → Pulver/gesetzt). "
         "**Grob**: nur locker / fest / nass (Karte «kein Schnee» zählt immer falsch).", ""]
    obs_c = Counter(r["obs"] for r in rows)
    maj = obs_c.most_common(1)[0] if obs_c else ("", 0)
    coarse_c = Counter(SF_COARSE[r["obs"]] for r in rows)
    cmaj = coarse_c.most_common(1)[0] if coarse_c else ("", 0)
    L += ["## Gesamt", "", "| Karte | n | streng | grob | streng, Exposition passt | grob, Exposition passt |",
          "|---|---:|---:|---:|---:|---:|"]
    for key, title, _ in MAPS:
        v = [r for r in rows if r.get(key)]
        vm = [r for r in v if r["match"]]
        L.append(f"| {title} | {len(v)} | **{_pct(sum(r[key]['strict'] for r in v), len(v))}** | "
                 f"{_pct(sum(r[key]['coarse'] for r in v), len(v))} | "
                 f"{_pct(sum(r[key]['strict'] for r in vm), len(vm))} | {_pct(sum(r[key]['coarse'] for r in vm), len(vm))} |")
    L += [f"| Vergleich: immer «{SF_DE.get(maj[0], maj[0])}» | {len(rows)} | {_pct(maj[1], len(rows))} | "
          f"{_pct(cmaj[1], len(rows))} (immer «{cmaj[0]}») | | |", ""]
    L += ["## Was die Karten sagen, je Beobachtung (Gruppen, Anteil der Ziele)", ""]
    for key, title, _ in MAPS:
        L += [f"### {title}", "", "| beobachtet | n | Pulver | Gesetzt/Wind | Kruste/Hart | Nass/Firn | kein Schnee | streng |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for o in SF_CATS:
            v = [r for r in rows if r["obs"] == o and r.get(key)]
            if not v:
                continue
            c = Counter(r[key]["group"] for r in v)
            L.append(f"| {SF_DE[o]} | {len(v)} | " + " | ".join(_pct(c.get(gi, 0), len(v)) for gi in range(5))
                     + f" | {_pct(sum(r[key]['strict'] for r in v), len(v))} |")
        L.append("")
    L += ["## Nach Exposition der Meldung (streng)", "", "| | n | " + " | ".join(t.split(" · ")[0] for _, t, _ in MAPS) + " |",
          "|---|---:|" + "---:|" * len(MAPS)]
    for side in ("north", "south", "flat"):
        v = [r for r in rows if r["side"] == side]
        L.append(f"| {side} | {len(v)} | " + " | ".join(_pct(sum(r[k]["strict"] for r in v if r.get(k)),
                                                          sum(1 for r in v if r.get(k))) for k, _, _ in MAPS) + " |")
    L += ["", "## Nach Monat (streng)", "", "| | n | " + " | ".join(t.split(" · ")[0] for _, t, _ in MAPS) + " |",
          "|---|---:|" + "---:|" * len(MAPS)]
    for mo in sorted({r["month"] for r in rows}, key=lambda x: (x < 9, x)):
        v = [r for r in rows if r["month"] == mo]
        L.append(f"| {mo} | {len(v)} | " + " | ".join(_pct(sum(r[k]["strict"] for r in v if r.get(k)),
                                                         sum(1 for r in v if r.get(k))) for k, _, _ in MAPS) + " |")
    L += ["", "## Nach Höhe der Zelle (streng)", "", "| | n | " + " | ".join(t.split(" · ")[0] for _, t, _ in MAPS) + " |",
          "|---|---:|" + "---:|" * len(MAPS)]
    for lo, hi in [(0, 1000), (1000, 1500), (1500, 2000), (2000, 4000)]:
        v = [r for r in rows if lo <= r["elev"] < hi]
        if v:
            L.append(f"| {lo}–{hi} m | {len(v)} | " + " | ".join(
                _pct(sum(r[k]["strict"] for r in v if r.get(k)), sum(1 for r in v if r.get(k))) for k, _, _ in MAPS) + " |")
    L += ["", "Hinweise: Variante A ab 1.9. auf nacktem Boden, Antrieb Open-Meteo-Prognose-Archiv (ohne IMIS-/"
          "Kalibrier-Korrektur); Regelbasiert mit MeteoSwiss-Messungen. Kleine Zahlen je Zeile sind unsicher."]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--season", type=int, default=2024)
    ap.add_argument("--half-km", type=float, default=12.0)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--snowpack-bin")
    ap.add_argument("--snowpack-libs")
    ap.add_argument("--out", default="out/sf_vergleich")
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
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    t_start = time.time()

    from snowclass import classes as SC
    from snowclass.config import Region, load_params, load_region
    from snowclass.terrain import build_terrain
    from variant_a import classify as VCL
    import vergleich_gruesch as V

    params = load_params()
    params["rules"].update({"hs_min_base": 3.0, "hs_min_per_m_rough": 0.0, "hs_min_max": 3.0})
    base = load_region("gruesch")
    Ec, Nc = (base.bounds[0] + base.bounds[2]) / 2, (base.bounds[1] + base.bounds[3]) / 2
    h = a.half_km * 1000
    region = Region(key=f"gruesch_{int(2 * a.half_km)}km", name=f"Grüsch ({2 * a.half_km:.0f} x {2 * a.half_km:.0f} km)",
                    bounds=(Ec - h, Nc - h, Ec + h, Nc + h), res=base.res, horizon_buffer_m=base.horizon_buffer_m,
                    weather_grid=base.weather_grid, stations=base.stations)
    terr = build_terrain(region, cache)
    targets = load_targets(terr, a.season, log)
    if not targets:
        raise SystemExit("keine SF-Meldungen im Ausschnitt in diesem Winter")
    cells = sorted({x["cell"] for x in targets})
    pos = {c: k for k, c in enumerate(cells)}
    hours = sorted({x["t"] for x in targets})

    # 1 + 4  Variante A
    va = run_variant_a_season(terr, cells, hours, a.season, a.workers, math.hypot(h, h) / 1000 + 12, log)
    # 2  Regelbasiert
    start = datetime(a.season, 9, 1, tzinfo=UTC)
    rules_out, rules_states, forms, valid = run_rules_cells(terr, region, cells, hours, params, start, cache, log)
    # 3  Kombination
    comb_out = {}
    for t in hours:
        if t in rules_states and t in va:
            c, r = V.combine(rules_states[t], va[t][2], forms, params, valid)
            comb_out[t] = (c, r)

    rows = []
    for x in targets:
        k = pos[x["cell"]]
        row = {"obs": x["obs"], "side": x["side"], "month": x["t"].month, "elev": x["elev"],
               "match": side_matches(x["side"], x["aspect"], x["slope"])}

        def put(key, label, scheme, group):
            if label is None:
                return
            row[key] = {"strict": label in STRICT[scheme][x["obs"]],
                        "coarse": GROUP_COARSE[group] == SF_COARSE[x["obs"]], "group": group}
        if x["t"] in va and va[x["t"]][2]["_valid"][k]:
            l6 = VCL.SKI6_LABELS[int(va[x["t"]][0][k])]
            l18 = VCL.SKI_LABELS[int(va[x["t"]][1][k])]
            put("app", l6, "ski6", V.group_label(l6))
            put("pure", l18, "ski18", V.group_label(l18))
        for key, src in (("rules", rules_out), ("comb", comb_out)):
            if x["t"] in src:
                ci = int(src[x["t"]][0][k])
                if ci < len(SC.KEYS):
                    put(key, SC.KEYS[ci], "rules", V.group_rules(SC.KEYS[ci]))
        rows.append(row)
    meta = {"n_targets": len(targets), "n_cells": len(cells), "n_hours": len(hours),
            "n_obs": len({(x["cell"], x["t"]) for x in targets}), "n_match": sum(r["match"] for r in rows)}
    md = report(rows, a.season, meta)
    f = out / f"sf_vergleich_gruesch_{a.season}.md"
    f.write_text(md, encoding="utf-8")
    print("----- Bericht (nur Kennzahlen) -----")
    print(md)
    log(f"fertig in {time.time() - t_start:.0f} s -> {f}")


if __name__ == "__main__":
    main()
