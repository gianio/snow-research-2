#!/usr/bin/env python3
"""Ganze Kette gegen Meldungen: SNOWPACK der App mit heutiger, korrigierter und ICON-Sonne, direkt verglichen mit den
SF-Meldungen rund um die gerechneten Wetterpunkte. Nur Kennzahlen.

kette_tage.csv.gz: eigene Modellläufe (kein Messwert, keine Meldung): Wetterpunkt, Höhe, Hang (38 Grad Nord und Süd,
flach), Tag, Kartenklasse um 13 Uhr und Wasser oben je Art Sonne. A heute, B korrigiert, I ICON.
Schatten am Ort: wie in der App wird der Südhang je nach Schatten mit dem Nordhang gemischt.

Datenschutz wie hindcast/wind/sf_test.py: SF nur aus Secrets, nur Summen, Gruppen unter 20 Meldungen fehlen.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HIER = Path(__file__).resolve().parent
sys.path[:0] = [str(HIER), str(HIER.parent / "wind"), str(HIER.parent)]
import daten  # noqa: E402
import gelaende as G  # noqa: E402
import sf_test as T  # noqa: E402
import strahlung as R  # noqa: E402
import uebertragen as U  # noqa: E402

MIN_N = 20
GRUPPE = {2: "Kruste", 3: "locker", 4: "locker", 5: "locker", 8: "locker", 9: "locker", 11: "locker", 12: "locker", 6: "feucht", 7: "feucht", 1: "hart"}
GEMELDET = {0: "locker", 1: "locker", 2: "locker", 3: "locker", 4: "feucht", 5: "Kruste", 6: "Kruste", 7: "uneben"}
ARTEN = {"A": "heute", "B": "korrigiert", "I": "ICON"}
KL = ("locker", "Kruste", "feucht")


def schatten(g, Z):
    """Mischanteil s des Südhangs am Meldeort (50-m-Horizont), je Meldung für ihren Tag."""
    H = R.horizont_punkte(Z, g.e.to_numpy(), g.n.to_numpy(), G.X0, G.Y1, z0=g.z.to_numpy() + 2, n_az=36, weit=15000).T
    s = np.zeros(len(g))
    F = R.himmelsanteil(H, np.full(len(g), 38.0), np.full(len(g), 180.0))
    for tag, ix in g.groupby(g.t.dt.dayofyear // 5 * 5 + 2).indices.items():
        z = g.z.to_numpy()[ix]
        eig = U.tagesenergie(tag, 46.7, 8.2, z, 38.0, 180.0, himmel=(1 + np.cos(np.radians(38))) / 2)
        nord = U.tagesenergie(tag, 46.7, 8.2, z, 38.0, 0.0, himmel=(1 + np.cos(np.radians(38))) / 2)
        hier = U.tagesenergie(tag, 46.7, 8.2, z, 38.0, 180.0, H=H[:, ix], himmel=F[ix])
        s[ix] = U.schatten_am_fleck(hier, eig, nord)
    return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ordner", required=True)
    p.add_argument("--probe", type=int, default=0)
    a = p.parse_args()
    t0 = time.time()
    k = pd.read_csv(HIER / "kette_tage.csv.gz", parse_dates=["tag"])
    wp = k.groupby("wp")[["lat", "lon"]].first()
    wp["e"], wp["n"] = G.punkte_lv95(wp.lon, wp.lat)
    Z = np.nan_to_num(daten.dem50(Path(a.ordner) / "dem50.npy"), nan=500.0)
    g = T.orte(T.meldungen(a.probe, "2020-10-01", "2026-12-31"), Z)
    g = g[g.t >= "2025-11-01"].reset_index(drop=True)
    d = np.hypot(g.e.to_numpy()[:, None] - wp.e.to_numpy(), g.n.to_numpy()[:, None] - wp.n.to_numpy()) / 1000
    g["km"], g["wp"] = d.min(1), wp.index.to_numpy()[d.argmin(1)]
    g["band"] = np.where(g.z < 2100, 1800, 2400)
    g = g[(g.km <= 25) & (np.abs(g.z - g.band) <= 400)].reset_index(drop=True)
    g["s"] = schatten(g, Z)
    r = pd.concat([g.assign(hang=x, y=g[x]) for x in T.SEITEN], ignore_index=True)
    r = r[r.y >= 0].assign(tag=lambda q: q.t.dt.normalize(), gem=lambda q: q.y.map(GEMELDET))
    r = r.merge(k.drop(columns=["lat", "lon"]).rename(columns={"z": "band"}), on=["wp", "band", "hang", "tag"], how="inner")
    nord = k[k.hang == "north"].drop(columns=["lat", "lon", "hang"]).rename(columns={"z": "band"})
    r = r.merge(nord[["wp", "band", "tag", *(f"klasse_{x}" for x in ARTEN)]], on=["wp", "band", "tag"], how="left", suffixes=("", "_nord"))
    ok = np.logical_and.reduce([r[f"klasse_{x}"].isin(list(GRUPPE)) for x in ARTEN])
    r = r[ok].reset_index(drop=True)
    r["s"] = np.where(r.hang == "south", r.s, 0.0)
    print(f"# SNOWPACK-Kette gegen Meldungen: {len(r)} Meldungen je Seite im Umkreis von 25 km um {', '.join(wp.index)}, {r.tag.nunique()} Tage; {time.time() - t0:.0f} s\n")

    def anteil(art, kl, m, mit_schatten):
        eig = r.loc[m, f"klasse_{art}"].map(GRUPPE).eq(kl).to_numpy(float)
        if not mit_schatten:
            return eig
        no = r.loc[m, f"klasse_{art}_nord"].map(GRUPPE).eq(kl).to_numpy(float)
        s = r.s[m].to_numpy()
        return (1 - s) * eig + s * no

    zeiten = {"Dez./Jan.": [12, 1], "Nov.": [11], "Febr.–April": [2, 3, 4], "alle": [11, 12, 1, 2, 3, 4]}
    for km in (12, 25):
        for sch in (False, True):
            print(f"## bis {km} km, {'mit Schatten am Ort (wie die Karte)' if sch else 'ohne Schatten am Ort'}\n")
            print("| Zeit | Hang | n | Tage | " + " | ".join(f"{x}: gemeldet, dann " + " / ".join(ARTEN.values()) for x in KL) + " | uneben gemeldet | richtige Gruppe " + " / ".join(ARTEN.values()) + " | korrigiert minus heute (90 %) |")
            print("|---|---|---|---|" + "---|" * (len(KL) + 3))
            for zn, mo in zeiten.items():
                for hang, hn in (("south", "Süd"), ("flat", "flach"), ("north", "Nord")):
                    m = (r.km <= km) & (r.hang == hang) & r.t.dt.month.isin(mo)
                    if m.sum() < MIN_N or (sch and hang != "south"):
                        continue
                    gem = r.gem[m]
                    sp = [f"{gem.eq(x).mean():.0%}, " + " / ".join(f"{anteil(q, x, m, sch).mean():.0%}" for q in ARTEN) for x in KL]
                    mm = m & r.gem.isin(KL)
                    if mm.sum() < MIN_N:
                        continue
                    tr = {q: sum(anteil(q, x, mm, sch) * r.gem[mm].eq(x).to_numpy() for x in KL) for q in ARTEN}
                    _, inv = np.unique(r.tag[mm], return_inverse=True)
                    dd, nn = np.bincount(inv, tr["B"] - tr["A"]), np.bincount(inv)
                    rg = np.random.default_rng(0)
                    b = [(lambda i: dd[i].sum() / nn[i].sum())(rg.integers(0, len(nn), len(nn))) for _ in range(1000)]
                    print(f"| {zn} | {hn} | {m.sum()} | {r.tag[m].nunique()} | " + " | ".join(sp) + f" | {gem.eq('uneben').mean():.0%} | " + " / ".join(f"{tr[q].mean():.0%}" for q in ARTEN)
                          + f" | {dd.sum() / nn.sum():+.0%} ({np.quantile(b, .05):+.0%} bis {np.quantile(b, .95):+.0%}) |")
            print()
    # Südseite je Wetterpunkt, damit nicht einer alles bestimmt
    print("## Südhang Dez./Jan. je Wetterpunkt, mit Schatten am Ort, bis 25 km\n")
    print("| Wetterpunkt | n | " + " | ".join(f"{x}: gemeldet, dann " + " / ".join(ARTEN.values()) for x in KL) + " | richtige Gruppe |")
    print("|---|---|" + "---|" * (len(KL) + 1))
    for w in wp.index:
        m = (r.wp == w) & (r.hang == "south") & r.t.dt.month.isin([12, 1])
        if m.sum() < MIN_N:
            print(f"| {w} | <{MIN_N} |" + " |" * (len(KL) + 1))
            continue
        mm = m & r.gem.isin(KL)
        print(f"| {w} | {m.sum()} | " + " | ".join(f"{r.gem[m].eq(x).mean():.0%}, " + " / ".join(f"{anteil(q, x, m, True).mean():.0%}" for q in ARTEN) for x in KL) + " | "
              + " / ".join(f"{sum(anteil(q, x, mm, True) * r.gem[mm].eq(x).to_numpy() for x in KL).mean():.0%}" for q in ARTEN) + " |")
    print(f"\n_{time.time() - t0:.0f} s_")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:                         # noqa: BLE001  nur Art und Zeile, nie Inhalte von Meldungen
        import traceback
        print("Fehler:", type(e).__name__, "|", " < ".join(f"{Path(f.filename).name}:{f.lineno}" for f in reversed(traceback.extract_tb(e.__traceback__)[-4:])))
        sys.exit(1)
