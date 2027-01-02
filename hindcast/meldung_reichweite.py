#!/usr/bin/env python3
"""Wie weit gilt eine Meldung, je Schneeart? Paare vom gleichen Tag, nur Kennzahlen.

Meldung A nennt auf einer Seite (Nord, Süd, flach) eine Art. Wie oft nennt Meldung B, d km entfernt und auf ähnlicher
Höhe, dieselbe Art: auf derselben Seite, auf der Gegenseite? Vergleich ist das Zufallsniveau: gleicher Tag, 100 bis 300 km.
Vorsprung = (Anteil − Zufall) / (1 − Zufall): 1 = gilt immer, 0 = Meldung sagt nichts.

Datenschutz: SF nur aus Secrets, im Speicher. Nur Summen, Gruppen unter MIN_N Paaren als «–». Keine Datei mit Meldungen.

  python hindcast/meldung_reichweite.py --dem wind_daten/dem50.npy      # oder --probe für erfundene Meldungen
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
H = Path(__file__).resolve().parent
sys.path[:0] = [str(H), str(H / "wind")]
import gelaende as G  # noqa: E402

ART = {"LOOSE_NEW_SNOW": 0, "LOOSE_FACETS": 1, "SURFACE_HOAR_SMALL": 1, "SURFACE_HOAR_LARGE": 1, "MOIST": 2, "HARD": 3, "BREAKABLE": 3, "UNEVEN": 4}
DE = ["Pulver neu", "kantig / Reif", "feucht", "Deckel (trägt oder bricht)", "uneben (Wind)"]
SEITEN = ["north", "south", "flat"]
KM = [0, 1, 3, 5, 10, 20, 40]
DZ = [0, 150, 300, 500, 800, 3000]
MIN_N = 300


def main():
    a = argparse.ArgumentParser(); a.add_argument("--dem"); a.add_argument("--probe", action="store_true"); a = a.parse_args()
    if a.probe:
        r = np.random.default_rng(0); n = 20000
        d = pd.DataFrame({"t": pd.Timestamp("2025-01-01") + pd.to_timedelta(r.integers(0, 90 * 24, n), unit="h"), "e": r.uniform(2.6e6, 2.8e6, n), "n": r.uniform(1.1e6, 1.2e6, n), "z": r.uniform(1500, 2800, n)})
        feld = (np.sin(d.e / 8000) + np.sin(d.n / 8000) > 0)
        for s in SEITEN: d[s] = np.where(r.random(n) < .2, -1, np.where(feld ^ (s == "south"), 0, 3))
    else:
        import surf_obs
        o = surf_obs.load()
        d = pd.DataFrame({"t": pd.to_datetime([x["t"][:16] for x in o])}); d["e"], d["n"] = G.punkte_lv95([x["lon"] for x in o], [x["lat"] for x in o])
        d["z"] = G.bilinear(np.load(a.dem, mmap_mode="r"), d.e, d.n)
        for s in SEITEN: d[s] = [ART.get(x.get(s), -1) for x in o]
    d = d[d.t.dt.month.isin([11, 12, 1, 2, 3, 4]) & np.isfinite(d.z) & (d.z > 1000)]
    nk, na = len(KM) - 1, len(DE)
    # [Seite, Art, Topf] -> (Paare, gleich); Töpfe: Abstände, dann Zufall
    gl, ge = np.zeros((2, 3, na, nk + 1)), np.zeros((2, 2, na, nk + 1)); hz = np.zeros((2, 3, na, len(DZ) - 1)); tage = 0
    for _, g in d.groupby(d.t.dt.date):
        if len(g) < 5: continue
        tage += 1; e, n, z, t = g.e.to_numpy(), g.n.to_numpy(), g.z.to_numpy(), g.t.to_numpy()
        km = np.hypot(e[:, None] - e, n[:, None] - n) / 1000; dz = np.abs(z[:, None] - z)
        nah = np.abs(t[:, None] - t) <= np.timedelta64(6, "h"); np.fill_diagonal(nah, False)
        topf = np.where(km < KM[-1], np.digitize(km, KM) - 1, np.where((km >= 100) & (km < 300), nk, -1)); topf[~nah | (dz >= 250)] = -1
        hoch = np.where(nah & (km < 10), np.digitize(dz, DZ) - 1, -1)
        for si, s in enumerate(SEITEN):
            x = g[s].to_numpy()
            for k in range(na):
                A = x == k
                if not A.any(): continue
                def zaehle(y, T, ziel):
                    TT = T[A][:, y >= 0]; J = np.broadcast_to(y[y >= 0] == k, TT.shape)
                    for b in range(ziel.shape[1]): m = TT == b; ziel[0, b] += m.sum(); ziel[1, b] += J[m].sum()
                zaehle(x, topf, gl[:, si, k]); zaehle(x, hoch, hz[:, si, k])
                if si < 2: zaehle(g[SEITEN[1 - si]].to_numpy(), topf, ge[:, si, k])
    print(f"{len(d)} Meldungen, {tage} Tage\n")
    def zeilen(titel, Q, seiten):
        print(f"### {titel}\n\n| Art | Seite | " + " | ".join(f"{KM[i]}–{KM[i+1]} km" for i in range(nk)) + " | Zufall |\n|" + "---|" * (nk + 3))
        for k in range(na):
            for si in seiten:
                n, j = Q[:, si, k]
                if n[:nk].max() < MIN_N or n[nk] < MIN_N: continue
                p = j / np.maximum(n, 1); p0 = p[nk]
                print(f"| {DE[k]} | {['Nord', 'Süd', 'flach'][si]} | " + " | ".join("–" if n[b] < MIN_N else f"{100*p[b]:.0f} % ({(p[b]-p0)/(1-p0):+.2f})" for b in range(nk)) + f" | {100*p0:.0f} % |")
        print()
    zeilen("Gleiche Seite, Höhe ± 250 m: Anteil gleich (Vorsprung)", gl, (0, 1, 2)); zeilen("Gegenseite (Nord gemeldet, Süd verglichen und umgekehrt)", ge, (0, 1))
    print("### Höhenunterschied, unter 10 km, gleiche Seite: Anteil gleich\n\n| Art | Seite | " + " | ".join(f"{DZ[i]}–{DZ[i+1]} m" for i in range(len(DZ) - 1)) + " | Zufall |\n|" + "---|" * (len(DZ) + 2))
    for k in range(na):
        for si in range(3):
            n, j = hz[:, si, k]
            if n.max() >= MIN_N: print(f"| {DE[k]} | {['Nord', 'Süd', 'flach'][si]} | " + " | ".join("–" if n[b] < MIN_N else f"{100*j[b]/n[b]:.0f} %" for b in range(len(n))) + f" | {100*gl[1,si,k,nk]/max(1,gl[0,si,k,nk]):.0f} % |")


if __name__ == "__main__":
    main()
