#!/usr/bin/env python3
"""Ganze Kette gegen Meldungen: SNOWPACK der App mit heutiger, korrigierter und ICON-Sonne, direkt verglichen mit den
SF-Meldungen rund um die gerechneten Wetterpunkte. Nur Kennzahlen.

kette_tage.csv.gz: eigene Modellläufe (kein Messwert, keine Meldung): Wetterpunkt, Höhe, Hang (38 Grad Nord und Süd,
flach), Tag und Kartenklasse um 13 Uhr. Sonne: A wie heute, B korrigiert, I ICON. Regel: mit 0 die Karte, wie sie heute
gezeichnet wird, sonst mit der Regel des Krusten-PR (gianio/sm-v17, Nr. 295). Ohne die Korrektur aus den Meldungen (RF).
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
ARTEN = {"A0": "Karte heute", "A": "nur Krusten-PR", "B0": "nur Sonne", "B": "beides", "I": "ICON-Sonne und PR"}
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


def schatten_flach(g, Z):
    """Anteil der direkten Sonne, der flachem Boden am Meldeort fehlt: 250-m-Horizont wie variant_a/terrain.shade_fraction."""
    Q = Z[:Z.shape[0] // 5 * 5, :Z.shape[1] // 5 * 5].reshape(Z.shape[0] // 5, 5, -1, 5).mean((1, 3))
    H = R.horizont_punkte(Q, g.e.to_numpy(), g.n.to_numpy(), G.X0, G.Y1, res=250.0, n_az=16, weit=15000).T
    s = np.zeros(len(g))
    for tag, ix in g.groupby(g.t.dt.dayofyear).indices.items():
        zu = voll = 0.0
        for t in np.arange(0.125, 24, 0.25):
            h, az = R.sonne(tag, t, 46.7, 8.2)
            if h > 0:
                w = np.sin(np.radians(h))
                zu, voll = zu + w * (R.horizont_bei(H[:, ix], float(az)) > h), voll + w
        s[ix] = zu / voll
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
    g["s"], g["s_flach"] = schatten(g, Z), schatten_flach(g, Z)
    r = pd.concat([g.assign(hang=x, y=g[x]) for x in T.SEITEN], ignore_index=True)
    r = r[r.y >= 0].assign(tag=lambda q: q.t.dt.normalize(), gem=lambda q: q.y.map(GEMELDET))
    r = r.merge(k.drop(columns=["lat", "lon"]).rename(columns={"z": "band"}), on=["wp", "band", "hang", "tag"], how="inner")
    nord = k[k.hang == "north"].drop(columns=["lat", "lon", "hang"]).rename(columns={"z": "band"})
    r = r.merge(nord[["wp", "band", "tag", *(f"klasse_{x}" for x in ARTEN)]], on=["wp", "band", "tag"], how="left", suffixes=("", "_nord"))
    # flach im Bergschatten: gemischt mit dem 20-Grad-Nordhang, eigene Tabelle am Schluss
    n20 = k[k.hang == "north20"].drop(columns=["lat", "lon", "hang"]).rename(columns={"z": "band"})
    r = r.merge(n20[["wp", "band", "tag", *(f"klasse_{x}" for x in ARTEN)]], on=["wp", "band", "tag"], how="left", suffixes=("", "_n20"))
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

    r["mo"] = r.t.dt.month
    reihen = " / ".join(ARTEN.values())
    print(f"Reihenfolge immer: {reihen}. «uneben» (Wind) kennt die Karte nicht, zählt bei «richtig» nicht mit.\n")
    kopf = "| Orte | n | Tage | " + " | ".join(f"{x}: gemeldet, dann gerechnet" for x in KL) + " | uneben | richtige Gruppe | Kruste T−F | Sonne: beides minus nur PR (90 %) | alles: beides minus heute (90 %) |\n|---|---|---|" + "---|" * (len(KL) + 5)

    def zeile(name, m):
        mm = m & r.gem.isin(KL)
        if mm.sum() < MIN_N:
            return
        gem = r.gem[m]
        tr = {q: sum(anteil(q, x, mm, True) * r.gem[mm].eq(x).to_numpy() for x in KL) for q in ARTEN}
        ist = r.gem[mm].eq("Kruste").to_numpy()
        kr = {q: anteil(q, "Kruste", mm, True) for q in ARTEN}
        _, inv = np.unique(r.tag[mm], return_inverse=True)
        nn = np.bincount(inv)
        rg = np.random.default_rng(0)
        zieh = [rg.integers(0, len(nn), len(nn)) for _ in range(1000)]

        def mehr(neu, alt):
            dd = np.bincount(inv, tr[neu] - tr[alt])
            b_ = [dd[i].sum() / nn[i].sum() for i in zieh]
            return f"{dd.sum() / nn.sum():+.0%} ({np.quantile(b_, .05):+.0%} bis {np.quantile(b_, .95):+.0%})"
        tf = " / ".join(f"{kr[q][ist].mean() - kr[q][~ist].mean():+.2f}" for q in ARTEN) if ist.sum() >= MIN_N and (~ist).sum() >= MIN_N else "–"
        print(f"| {name} | {m.sum()} | {r.tag[m].nunique()} | " + " | ".join(f"{gem.eq(x).mean():.0%}, " + " / ".join(f"{anteil(q, x, m, True).mean():.0%}" for q in ARTEN) for x in KL)
              + f" | {gem.eq('uneben').mean():.0%} | " + " / ".join(f"{tr[q].mean():.0%}" for q in ARTEN) + f" | {tf} | {mehr('B', 'A')} | {mehr('B', 'A0')} |")

    HN = (("south", "Süd"), ("flat", "flach"), ("north", "Nord"))
    for km in (12, 25):
        print(f"## bis {km} km\n\n{kopf}")
        for zn, mo in (("Dez./Jan.", [12, 1]), ("Febr.–April", [2, 3, 4]), ("Nov.–April", [11, 12, 1, 2, 3, 4])):
            for hang, hn in HN:
                zeile(f"{zn} {hn}", (r.km <= km) & (r.hang == hang) & r.mo.isin(mo))
        print()
    print(f"## Dez./Jan. je Wetterpunkt und Winter, bis 25 km\n\n{kopf}")
    for hang, hn in HN[:2]:
        for w in wp.index:
            for j in (2025, 2026):
                zeile(f"{hn}, {w}, Winter {j}/{j - 1999}", (r.wp == w) & (r.hang == hang) & r.mo.isin([12, 1]) & (r.winter == j))
    # Schatten auf flachem Boden: heute wirkt er nicht. Mit ihm zählt der verdeckte Anteil als 20-Grad-Nordhang.
    print("\n## Flach: Schatten am Ort nicht gerechnet, dann gerechnet (beides: Krusten-PR und Sonne)\n\n| Orte | n | Tage | Schatten im Mittel | "
          + " | ".join(f"{x}: gemeldet, ohne, mit" for x in KL) + " | richtige Gruppe ohne, mit | mit minus ohne (90 %) |\n|---|---|---|---|" + "---|" * (len(KL) + 2))
    fl = r[(r.hang == "flat") & r.gem.isin(KL) & r.klasse_B_n20.isin(list(GRUPPE))]
    for zn, mo in (("Dez./Jan.", [12, 1]), ("Febr.–April", [2, 3, 4])):
        for sn, lo, hi in (("alle", -1, 2), ("Schatten unter 10 %", -1, .1), ("10 bis 40 %", .1, .4), ("ab 40 %", .4, 2)):
            q = fl[fl.mo.isin(mo) & (fl.s_flach >= lo) & (fl.s_flach < hi)]
            if len(q) < MIN_N:
                continue
            ohne = {x: q.klasse_B.map(GRUPPE).eq(x).to_numpy(float) for x in KL}
            mit = {x: (1 - q.s_flach.to_numpy()) * ohne[x] + q.s_flach.to_numpy() * q.klasse_B_n20.map(GRUPPE).eq(x).to_numpy(float) for x in KL}
            a_, b_ = (sum(v[x] * q.gem.eq(x).to_numpy() for x in KL) for v in (ohne, mit))
            _, inv = np.unique(q.tag, return_inverse=True)
            nn, dd = np.bincount(inv), np.bincount(inv, b_ - a_)
            rg = np.random.default_rng(0)
            zg = [dd[i].sum() / nn[i].sum() for i in (rg.integers(0, len(nn), len(nn)) for _ in range(1000))]
            print(f"| {zn} {sn} | {len(q)} | {q.tag.nunique()} | {q.s_flach.mean():.0%} | " + " | ".join(f"{q.gem.eq(x).mean():.0%}, {ohne[x].mean():.0%}, {mit[x].mean():.0%}" for x in KL)
                  + f" | {a_.mean():.0%}, {b_.mean():.0%} | {(b_ - a_).mean():+.1%} ({np.quantile(zg, .05):+.1%} bis {np.quantile(zg, .95):+.1%}) |")
    print(f"\n_{time.time() - t0:.0f} s_")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:                         # noqa: BLE001  nur Art und Zeile, nie Inhalte von Meldungen
        import traceback
        print("Fehler:", type(e).__name__, "|", " < ".join(f"{Path(f.filename).name}:{f.lineno}" for f in reversed(traceback.extract_tb(e.__traceback__)[-4:])))
        sys.exit(1)
