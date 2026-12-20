"""Pixel-Modell rechnen und prüfen.

  python hindcast/pixel/lauf.py --model-dir <snow-mapper-v17> --von 2025-01-01 --bis 2025-04-30 \
      --karten-tage 2025-03-05 2025-03-20 --out out/pixel

Gebiet: Prättigau um Grüsch, 40 × 40 km, 25 m. Prüfung an den IMIS-Stationen im Gebiet (Oberflächentemperatur:
jede Station gegen ein Modell, das ihre eigene Messung nicht kennt; Wind: jede Windstation aus den anderen).
Ausgabe: pixel_bericht.md (Kennzahlen) und Karten (PNG). Nur öffentliche Daten (IMIS, MeteoSwiss, swisstopo).
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from pixel import daten as D  # noqa: E402
from pixel import modell as M  # noqa: E402

UTC = timezone.utc
GRUESCH = (2767500, 1205500)


class Punkte:
    """Mini-Gelände für einzelne Orte (Stationen als Flachfeld), gleiche Schnittstelle wie modell.Gelaende."""

    def __init__(self, g: M.Gelaende, sts):
        ix = [(int(np.clip(round((g.N[0] - s["N"]) / (g.N[0] - g.N[1])), 0, len(g.N) - 1)),
               int(np.clip(round((s["E"] - g.E[0]) / (g.E[1] - g.E[0])), 0, len(g.E) - 1))) for s in sts]
        n = len(sts)
        self.z = np.array([[s["elev"] for s in sts]], np.float32)
        self.slope = np.zeros((1, n), np.float32)
        self.aspect = np.zeros((1, n), np.float32)
        self.svf = np.array([[g.svf[i, j] for i, j in ix]], np.float32)
        self.hor = np.stack([np.array([[g.hor[k][i, j] for i, j in ix]]) for k in range(g.n_az)])
        self.n_az = g.n_az
        self.lat0, self.lon0 = g.lat0, g.lon0
        self.lat = np.array([[s["lat"] for s in sts]])
        self.lon = np.array([[s["lon"] for s in sts]])
        self.EE = np.array([[s["E"] for s in sts]], float)
        self.NN = np.array([[s["N"] for s in sts]], float)
        self.krumm = np.zeros((1, n), np.float32)

    schatten = M.Gelaende.schatten


def stunde(g, sat, st_all, i, h, Tmean):
    """Ein Zeitschritt: Felder und Oberflächentemperatur auf g."""
    T, RH, lapse = M.luft(g, st_all, i)
    if T is None:
        return None
    W, th = M.wind(g, [(s, d) for s, d in st_all if s["typ"] in ("WIND", "FLOWCAPT", "SNOW_FLAT")], i)
    if W is None:
        W = np.full(g.z.shape, 2.0, np.float32)
    dni = sat.feld("sisdni-no-horizon", h, g.lat, g.lon)
    dif = sat.feld("sisdif-no-horizon", h, g.lat, g.lon)
    sdl = sat.feld("sdl", h, g.lat, g.lon)
    sw, ghi, cz = M.strahlung(g, dni, dif, h)
    lw = M.langwelle(g, sdl, T)
    Ts, melt = M.oberflaeche(sw, lw, T, RH, W, Tmean)
    return {"T": T, "RH": RH, "W": W, "dir": th, "sw": sw, "lw": lw, "Ts": Ts, "melt": melt, "lapse": lapse,
            "schneegrenze": schneegrenze(st_all, i)}


def schneegrenze(st_all, i):
    """Schneegrenze (m) aus der gemessenen Schneehöhe: zwischen der höchsten Station ohne und der tiefsten mit Schnee."""
    mit = [s["elev"] for s, d in st_all if np.isfinite(d["hs"][i]) and d["hs"][i] >= 10]
    ohne = [s["elev"] for s, d in st_all if np.isfinite(d["hs"][i]) and d["hs"][i] < 5]
    if not mit:
        return 9999.0
    lo = min(mit)
    hi_bare = max([z for z in ohne if z < lo], default=None)
    return (lo + hi_bare) / 2 if hi_bare is not None else lo - 300.0


def pruefung_stationen(g, sat, st_all, h0, h_von, h_bis, log=print):
    """Oberflächentemperatur an den Schneestationen: Modell roh und nachgeführt (Leave-one-out)."""
    snow = [(s, d) for s, d in st_all if s["typ"] == "SNOW_FLAT" and np.isfinite(d["tss"]).sum() > 100]
    P = Punkte(g, [s for s, _ in snow])
    n = len(snow)
    Tmean = np.full((1, n), -5.0, np.float32)
    rows = []
    for h in range(h_von, h_bis):
        i = h - h0
        r = stunde(P, sat, st_all, i, h, Tmean)
        if r is None:
            continue
        Tmean = (Tmean * 23 + r["Ts"]) / 24
        mess = np.array([d["tss"][i] for _, d in snow])
        hs = np.array([d["hs"][i] for _, d in snow])
        mod = r["Ts"][0]
        rows.append((h, mess, mod, hs))
    # Nachführung leave-one-out: Korrektur jeder Station aus den anderen (gleiche Stunde)
    E = np.array([s["E"] for s, _ in snow])
    N = np.array([s["N"] for s, _ in snow])
    Z = np.array([s["elev"] for s, _ in snow])
    out = {"roh": [], "nach": [], "mess": [], "stunde": [], "sid": []}
    for h, mess, mod, hs in rows:
        diff = np.where(np.isfinite(mess) & (mess < -1.0) & (np.nan_to_num(hs) >= 10), mess - mod, np.nan)
        for k in range(n):
            if not np.isfinite(mess[k]) or not (np.nan_to_num(hs[k]) >= 10):
                continue
            m = np.isfinite(diff) & (np.arange(n) != k)
            if m.any():
                d = np.hypot(E[m] - E[k], N[m] - N[k]) + 1000.0
                w = d ** -2 * np.exp(-np.abs(Z[m] - Z[k]) / 400.0)
                corr = float((w * diff[m]).sum() / w.sum()) * math.exp(-d.min() / 25000.0)
            else:
                corr = 0.0
            out["roh"].append(mod[k])
            out["nach"].append(min(0.0, mod[k] + corr))
            out["mess"].append(min(0.0, mess[k]))
            out["stunde"].append(h)
            out["sid"].append(k)
    for k_ in out:
        out[k_] = np.array(out[k_])
    log(f"  Prüfung Oberflächentemperatur: {n} Stationen, {len(out['mess'])} Station-Stunden")
    return out, [s for s, _ in snow]


def pruefung_wind(g, st_all, h0, h_von, h_bis):
    """Wind an jeder Windstation aus den anderen Stationen: ohne und mit Geländeanpassung."""
    wst = [(s, d) for s, d in st_all if s["typ"] in ("WIND", "FLOWCAPT") and np.isfinite(d["vw"]).sum() > 100]
    res = {"mess": [], "idw": [], "micro": []}
    for k, (s, d) in enumerate(wst):
        others = [(s2, d2) for s2, d2 in st_all if s2["code"] != s["code"] and s2["typ"] in ("WIND", "FLOWCAPT", "SNOW_FLAT")]
        P = Punkte(g, [s])
        # Geländewerte des Stationspixels (Grat!) statt Flachfeld
        i0 = int(np.clip(round((g.N[0] - s["N"]) / (g.N[0] - g.N[1])), 0, len(g.N) - 1))
        j0 = int(np.clip(round((s["E"] - g.E[0]) / (g.E[1] - g.E[0])), 0, len(g.E) - 1))
        P.slope[0, 0], P.aspect[0, 0], P.krumm[0, 0] = g.slope[i0, j0], g.aspect[i0, j0], g.krumm[i0, j0]
        for h in range(h_von, h_bis, 3):
            i = h - h0
            if not np.isfinite(d["vw"][i]):
                continue
            W, _ = M.wind(P, others, i)
            if W is None:
                continue
            save = (M.GAMMA_S, M.GAMMA_C)
            M.GAMMA_S = M.GAMMA_C = 0.0
            W0, _ = M.wind(P, others, i)
            M.GAMMA_S, M.GAMMA_C = save
            res["mess"].append(d["vw"][i]); res["idw"].append(W0[0, 0]); res["micro"].append(W[0, 0])
    return {k: np.array(v) for k, v in res.items()}, len(wst)


def karten(g, sat, st_all, h0, tag: datetime, out: Path, log=print):
    """Volle 25-m-Karten für einen Tag (Oberflächentemperatur 7, 11, 15 Uhr MEZ; Strahlung; Wind)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Tmean = np.full(g.z.shape, -5.0, np.float32)
    snow = [(s, d) for s, d in st_all if s["typ"] == "SNOW_FLAT" and np.isfinite(d["tss"]).sum() > 100]
    P = Punkte(g, [s for s, _ in snow])
    TmP = np.full((1, len(snow)), -5.0, np.float32)
    res = {}
    for hh in range(-24, 24):                         # Vortag zum Einschwingen
        t = tag + timedelta(hours=hh + 1)
        h = D.hstunde(t)
        r = stunde(g, sat, st_all, h - h0, h, Tmean)
        rp = stunde(P, sat, st_all, h - h0, h, TmP)
        if r is None or rp is None:
            continue
        Tmean = (Tmean * 23 + r["Ts"]) / 24
        TmP = (TmP * 23 + rp["Ts"]) / 24
        if hh in (6, 10, 14):
            mess = [d["tss"][h - h0] if np.nan_to_num(d["hs"][h - h0]) >= 10 else np.nan for _, d in snow]
            k = M.korrektur(g, ([s for s, _ in snow], mess), rp["Ts"][0])
            r["Ts_roh"] = r["Ts"]
            r["Ts"] = np.minimum(0.0, r["Ts"] + k)
            aper = g.z < r["schneegrenze"]
            r["Ts"] = np.where(aper, np.nan, r["Ts"])
            r["melt"] = np.where(aper, np.nan, r["melt"])
            res[hh] = r
    ext = (g.E[0] - 2_000_000, g.E[-1] - 2_000_000, g.N[-1] - 1_000_000, g.N[0] - 1_000_000)
    fig, ax = plt.subplots(2, 3, figsize=(18, 11.5), dpi=110)
    hill = _schummerung(g.z)
    for k, hh in enumerate((6, 10, 14)):
        if hh not in res:
            continue
        a = ax[0, k]
        a.imshow(hill, cmap="gray", extent=ext, alpha=0.6)
        im = a.imshow(res[hh]["Ts"], cmap="coolwarm", vmin=-15, vmax=0, extent=ext, alpha=0.75)
        a.set_title(f"Oberflächentemperatur {tag:%d.%m.%Y} {hh + 1}:00 MEZ (nachgeführt)\n"
                    f"Schneegrenze ~{res[hh]['schneegrenze']:.0f} m (grau: aper)")
        fig.colorbar(im, ax=a, fraction=0.04, label="°C")
    if 10 in res:
        a = ax[1, 0]
        im = a.imshow(res[10]["sw"], cmap="magma", extent=ext)
        a.set_title("Kurzwelle am Hang 11:00 MEZ (W/m², mit Geländeschatten)")
        fig.colorbar(im, ax=a, fraction=0.04)
        a = ax[1, 1]
        a.imshow(hill, cmap="gray", extent=ext, alpha=0.6)
        im = a.imshow(res[10]["W"], cmap="viridis", extent=ext, alpha=0.75)
        a.set_title("Wind 11:00 MEZ (m/s, Gelände nach MicroMet)")
        fig.colorbar(im, ax=a, fraction=0.04)
    if 14 in res:
        a = ax[1, 2]
        a.imshow(hill, cmap="gray", extent=ext, alpha=0.6)
        im = a.imshow(res[14]["melt"], cmap="Blues", extent=ext, alpha=0.8, vmin=0, vmax=200)
        a.set_title("Schmelzenergie 15:00 MEZ (W/m²)")
        fig.colorbar(im, ax=a, fraction=0.04)
    for a in ax.ravel():
        a.plot(GRUESCH[0] - 2_000_000, GRUESCH[1] - 1_000_000, "k^", ms=6)
        a.set_xticks([]); a.set_yticks([])
    fig.text(0.01, 0.005, "Pixel-Modell 25 m (Prototyp). Daten: MeteoSwiss Satellit (Strahlung, Langwelle), SLF IMIS, "
             "swisstopo swissALTIregio. ▲ Grüsch.", fontsize=8, color="grey")
    fig.tight_layout()
    p = out / f"pixel_karten_{tag:%Y%m%d}.png"
    fig.savefig(p)
    plt.close(fig)
    log(f"  Karte {p.name}")
    return p


def _schummerung(z):
    gy, gx = np.gradient(z)
    sl = np.pi / 2 - np.arctan(np.hypot(gx, gy) / 25.0)
    asp = np.arctan2(-gx, gy)
    az, alt = np.radians(315), np.radians(45)
    return np.sin(alt) * np.sin(sl) + np.cos(alt) * np.cos(sl) * np.cos(az - asp)


def bericht(tss, sts, wind_res, n_wind, out: Path, von, bis):
    def kz(a, b, m):
        d = a[m] - b[m]
        return float(np.mean(np.abs(d))), float(np.mean(d))
    mess = tss["mess"]
    hh = (tss["stunde"] % 24)
    nacht = (hh >= 20) | (hh <= 5)
    tag = (hh >= 9) & (hh <= 15)
    L = ["# Pixel-Modell 25 m (Prototyp Prättigau): Prüfung", "",
         f"Zeitraum {von} bis {bis}. Gebiet 40 × 40 km um Grüsch, 25 m. Nur öffentliche Daten.", "",
         "## Oberflächentemperatur an den IMIS-Schneestationen", "",
         f"{len(sts)} Stationen, {len(mess)} Station-Stunden mit Schnee. «nachgeführt»: Korrektur aus den ANDEREN "
         "Stationen (die geprüfte Station kennt das Modell nicht).", "",
         "| | mittlerer Fehler (alle) | Verzerrung | Nacht (20–05 UTC) | Mittag (09–15 UTC) | Tauen gleich erkannt |",
         "|---|---:|---:|---:|---:|---:|"]
    for key, t in (("roh", "Modell (Energiebilanz)"), ("nach", "Modell + Nachführung (Leave-one-out)")):
        a = tss[key]
        m = np.isfinite(a) & np.isfinite(mess)
        e, b = kz(a, mess, m)
        en, _ = kz(a, mess, m & nacht)
        et, _ = kz(a, mess, m & tag)
        th = float(np.mean((a[m] >= -0.5) == (mess[m] >= -0.5)))
        L.append(f"| {t} | {e:.1f} °C | {b:+.1f} °C | {en:.1f} °C | {et:.1f} °C | {100 * th:.0f} % |")
    L += ["", "| Station | Höhe | Fehler roh | Fehler nachgeführt |", "|---|---:|---:|---:|"]
    for k, s in enumerate(sts):
        m = (tss["sid"] == k) & np.isfinite(tss["roh"])
        if m.sum() > 50:
            L.append(f"| {s['name']} | {s['elev']:.0f} m | {np.mean(np.abs(tss['roh'][m] - mess[m])):.1f} °C | "
                     f"{np.mean(np.abs(tss['nach'][m] - mess[m])):.1f} °C |")
    if wind_res and len(wind_res["mess"]):
        w = wind_res
        def idx(u):
            q = np.maximum(u - 5.0, 0) ** 3
            return q
        L += ["", "## Wind an den IMIS-Windstationen (jede Station aus den anderen)", "",
              f"{n_wind} Windstationen, {len(w['mess'])} Station-Stunden (jede 3. Stunde).", "",
              "| | mittlerer Fehler | Verzerrung | Verfrachtungs-Wind (> 8 m/s) gleich erkannt |", "|---|---:|---:|---:|"]
        for key, t in (("idw", "nur Interpolation"), ("micro", "mit Geländeanpassung (MicroMet)")):
            a = w[key]
            L.append(f"| {t} | {np.mean(np.abs(a - w['mess'])):.1f} m/s | {np.mean(a - w['mess']):+.1f} m/s | "
                     f"{100 * np.mean((a > 8) == (w['mess'] > 8)):.0f} % |")
    L += ["", "Quellen: MeteoSwiss Satellit (stündlich, Direkt- und Streustrahlung ohne Horizont, Langwelle), "
          "SLF IMIS (CC BY 4.0), swisstopo swissALTIregio.", ""]
    (out / "pixel_bericht.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--von", required=True)
    ap.add_argument("--bis", required=True)
    ap.add_argument("--karten-tage", nargs="*", default=[])
    ap.add_argument("--halb-km", type=float, default=20.0)
    ap.add_argument("--cache", default="data/pixel")
    ap.add_argument("--out", default="out/pixel")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from snowclass.config import Region
    from snowclass.terrain import build_terrain
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache)
    hk = a.halb_km * 1000
    b = (GRUESCH[0] - hk, GRUESCH[1] - hk, GRUESCH[0] + hk, GRUESCH[1] + hk)
    t0 = time.time()
    terr = build_terrain(Region(key="praettigau25", name="Prättigau", bounds=b, res=25.0, horizon_buffer_m=6000.0),
                         cache / "gelaende")
    g = M.Gelaende(terr)
    log(f"Gelände {g.z.shape} ({time.time() - t0:.0f} s)")
    von = datetime.fromisoformat(a.von).replace(tzinfo=UTC)
    bis = datetime.fromisoformat(a.bis).replace(tzinfo=UTC)
    sts = D.imis_stationen(b)
    data, h0 = D.imis_reihen(sts, von - timedelta(days=2), bis + timedelta(days=1), cache / "imis", log)
    st_all = [(s, data[s["code"]]) for s in sts if s["code"] in data]
    sat = D.Satellit(cache / "satellit", (float(g.lat.min()), float(g.lat.max())), (float(g.lon.min()), float(g.lon.max())))
    for tag in a.karten_tage:
        karten(g, sat, st_all, h0, datetime.fromisoformat(tag).replace(tzinfo=UTC), out, log)
    t1 = time.time()
    tss, snow_sts = pruefung_stationen(g, sat, st_all, h0, D.hstunde(von), D.hstunde(bis), log)
    log(f"  Stationsprüfung {time.time() - t1:.0f} s")
    wres, nw = pruefung_wind(g, st_all, h0, D.hstunde(von), D.hstunde(bis))
    bericht(tss, snow_sts, wres, nw, out, a.von, a.bis)
    print((out / "pixel_bericht.md").read_text())


if __name__ == "__main__":
    main()
