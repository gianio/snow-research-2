#!/usr/bin/env python3
"""Bringt die korrigierte Sonne den Skifahrern etwas? Prüfung an den SF-Meldungen, nur Kennzahlen.

Gleiche Oberflächen-Bilanz (oberflaeche.py) an jedem Meldeort, für Nordhang, Südhang (35 Grad) und flach, mit vier
Arten von Sonne:
  A  wie der Modellhang der App heute: gemessene W/m² der nächsten Stationen gemittelt
  D  wie die Karte heute: A, dazu der Schatten am Ort (der Stationsschatten zählt also doppelt)
  B  Klarheit nur von besonnten Stationen, auf Ort und Höhe gerechnet (uebertragen.py)
  C  wie B, dazu der Schatten am Ort (50 m): genau einmal Schatten
Ziele: «feucht», «Kruste» (trägt oder bricht), «uneben (Wind)». Dazu: wird die Wind-Engine besser, wenn sie weiss, wo
der Schnee nass oder verkrustet und damit gebunden ist?

Datenschutz wie hindcast/wind/sf_test.py: SF nur aus Secrets, nur Summen.
"""
from __future__ import annotations

import argparse
import io
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HIER = Path(__file__).resolve().parent
sys.path[:0] = [str(HIER), str(HIER.parent / "wind"), str(HIER.parent)]
import daten  # noqa: E402
import engine as E  # noqa: E402
import feld as F  # noqa: E402
import gelaende as G  # noqa: E402
import oberflaeche as O  # noqa: E402
import sf_test as T  # noqa: E402
import strahlung as R  # noqa: E402
import uebertragen as U  # noqa: E402

SEITEN = ("north", "south", "flat")
NEIGUNG = ((35.0, 0.0), (35.0, 180.0), (0.0, 0.0))
ARTEN = ("A", "D", "B", "C")
TEXT = {"A": "Modellhang heute", "D": "Karte heute (mit Schatten am Ort)", "B": "korrigiert", "C": "korrigiert, mit Schatten am Ort"}


def _sonne_station(a):
    code, t0, n, pfad = a
    if os.path.exists(pfad):
        return
    v = np.full(n, np.nan, np.float32)
    for art in ("historical_2010-2019", "historical_2020-2029", "recent", "now"):
        if art.endswith("2019") and t0.year >= 2020:
            continue
        b = daten._hole(f"{daten.SMN}/{code.lower()}/ogd-smn_{code.lower()}_h_{art}.csv")
        if b is None:
            continue
        d = pd.read_csv(io.BytesIO(b), sep=";", usecols=lambda c: c in ("reference_timestamp", "gre000h0"), low_memory=False)
        if "gre000h0" not in d:
            continue
        k = ((pd.to_datetime(d["reference_timestamp"], format="%d.%m.%Y %H:%M", errors="coerce") - t0) / pd.Timedelta(hours=1) - 1).to_numpy()
        x = pd.to_numeric(d["gre000h0"], errors="coerce").to_numpy(float)
        ok = (k >= 0) & (k < n) & np.isfinite(x)
        v[k[ok].astype(int)] = x[ok]
    np.savez_compressed(pfad, sw=v.astype(np.float16))


def laden(ordner, ab, bis):
    """Globalstrahlung aller SwissMetNet-Stationen, die sie messen: SW_<Kürzel>.npz und SW_stationen.csv."""
    liste = Path(ordner) / "SW_stationen.csv"
    t0 = pd.Timestamp(ab)
    n = int((pd.Timestamp(bis) - t0) / pd.Timedelta(hours=1))
    if not liste.exists():
        lies = lambda f: pd.read_csv(io.BytesIO(daten._hole(f"{daten.SMN}/{f}")), sep=";", encoding="latin-1")
        m, inv = lies("ogd-smn_meta_stations.csv"), lies("ogd-smn_meta_datainventory.csv")
        s = pd.DataFrame({"code": m["station_abbr"].str.strip(), "lat": m["station_coordinates_wgs84_lat"], "lon": m["station_coordinates_wgs84_lon"], "z": m["station_height_masl"].astype(float)})
        s = s[s.code.isin(set(inv[inv.parameter_shortname == "gre000h0"].station_abbr.str.strip()))]
        s.to_csv(liste, index=False)
    s = pd.read_csv(liste, keep_default_na=False)
    s["pfad"] = [str(Path(ordner) / f"SW_{c}.npz") for c in s.code]
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(_sonne_station, [(c, t0, n, p) for c, p in zip(s.code, s.pfad)]))
    return s, t0, n


def sonnenstationen(ordner, ab, bis, Z):
    """Globalstrahlung aller SwissMetNet-Stationen (Stunden) und ihre Klarheit."""
    s, t0, n = laden(ordner, ab, bis)
    g = np.stack([np.load(p)["sw"].astype(np.float32) if os.path.exists(p) else np.full(n, np.nan, np.float32) for p in s.pfad])
    ok = np.isfinite(g).mean(1) > 0.2
    s, g = s[ok].reset_index(drop=True), g[ok]
    s["e"], s["n"] = G.punkte_lv95(s.lon, s.lat)
    drin = np.isfinite(G.bilinear(Z, s.e, s.n))
    s, g = s[drin].reset_index(drop=True), g[drin]
    H = R.horizont_punkte(Z, s.e, s.n, G.X0, G.Y1, z0=G.bilinear(Z, s.e, s.n) + 2, n_az=72)
    F0 = R.himmelsanteil(H.T, np.zeros(len(s)), np.zeros(len(s)))
    t = t0 + pd.to_timedelta(np.arange(n), unit="h")
    c = np.full(g.shape, np.nan, np.float32)
    for k in np.array_split(np.arange(n), 12):       # in Stücken: Speicher
        him = U.himmel_stunde(t[k].dayofyear.to_numpy(), t[k].hour.to_numpy(), s.lat, s.lon, s.z, H)
        c[:, k] = U.klarheit(g[:, k], him, F0)
    return s, g, c, t


class Sonne:
    """Haken für T.merkmale: rechnet je Tagesblock die Oberfläche für drei Seiten und drei Arten von Sonne."""

    def __init__(self, g, st, sw, c, t, Z):
        self.st, self.sw, self.c, self.t = st, sw, c, t
        self.H = np.zeros((len(g), 36), np.float32)
        for ix in np.array_split(np.arange(len(g)), max(1, len(g) // 5000)):
            self.H[ix] = R.horizont_punkte(Z, g.e.to_numpy()[ix], g.n.to_numpy()[ix], G.X0, G.Y1, z0=g.z.to_numpy()[ix] + 2, n_az=36, weit=15000)
        self.F = [R.himmelsanteil(self.H.T, np.full(len(g), b), np.full(len(g), a)) for b, a in NEIGUNG]
        self.A = {}

    def lege(self, name, o, w):
        if name not in self.A:
            self.A[name] = np.full(len(self.H), np.nan, np.float32)
        self.A[name][o] = w

    def __call__(self, g, ix, k0, zeit, P, T_, Q):
        nt = P.shape[1]
        w0 = slice(k0, k0 + nt)
        t = self.t[w0]
        tag, std = t.dayofyear.to_numpy(), t.hour.to_numpy()
        e, n, z, lat, lon = (g[c].to_numpy(float)[ix] for c in ("e", "n", "z", "lat", "lon"))
        d = np.hypot(e[:, None] - self.st.e.to_numpy(), n[:, None] - self.st.n.to_numpy()) / 1000
        dz = z[:, None] - self.st.z.to_numpy()
        him, cos0 = O.himmel_stuendlich(tag, std, lat, lon, z)
        _, cosH = O.himmel_stuendlich(tag, std, lat, lon, z, H=self.H[ix])
        voll = him["direkt"] + him["diffus"]
        sw, c = self.sw[:, w0], self.c[:, w0]
        GA, GB = np.zeros(voll.shape), np.zeros(voll.shape)
        for i in range(len(ix)):
            k1 = {"direkt": him["direkt"][i:i + 1], "diffus": him["diffus"][i:i + 1]}
            GB[i] = np.nan_to_num(U.sonne_am_ort(sw, c, k1, d[i], dz[i]))
            GA[i] = np.nan_to_num(U.mische(sw, d[i], dz[i]))
        hell = voll > 30
        cA, cB = (np.where(hell, np.clip(x / np.maximum(voll, 30), 0, 1.15), np.nan) for x in (GA, GB))
        wolken = np.clip((1 - pd.DataFrame(cB.T).ffill(limit=16).bfill(limit=16).to_numpy().T) / 0.75, 0, 1)
        wolken = np.nan_to_num(wolken, nan=0.5)
        j = np.arange(len(ix))
        self.lege("sonne_A", ix, [GA[a, max(0, q - 71):q + 1].sum() for a, q in zip(j, zeit)])
        self.lege("sonne_B", ix, [GB[a, max(0, q - 71):q + 1].sum() for a, q in zip(j, zeit)])
        for art, cc, cs in (("A", cA, cos0), ("D", cA, cosH), ("B", cB, cos0), ("C", cB, cosH)):
            for i, sname in enumerate(SEITEN):
                him_ant = self.F[i][ix][:, None] if art in "CD" else (1 + np.cos(np.radians(NEIGUNG[i][0]))) / 2
                sh = O.sonne_auf_hang(np.nan_to_num(cc), him["direkt"], him["diffus"], him["sinh"], cs[i], him_ant)
                b = O.bilanz(sh, T_, wolken, P, him_ant)
                for q in ("wasser", "schmelze", "deck"):
                    self.lege(f"{q}_{art}_{sname}", ix, b[q][j, zeit])
                ww = b["wasser"]
                self.lege(f"wmax_{art}_{sname}", ix, [ww[a, max(0, q - O.KRUSTE_H + 1):q + 1].max() for a, q in zip(j, zeit)])
                self.lege(f"sh24_{art}_{sname}", ix, [sh[a, max(0, q - 23):q + 1].sum() for a, q in zip(j, zeit)])
                if art == "B":                     # Wind-Engine, wenn nasser Schnee gebunden ist
                    self.lege(f"spur_{art}_{sname}", ix, E.reihe(P, T_, Q, b["nass"])["spur"][j, zeit])


_V = {}                                            # für die Kindprozesse (fork): grosse Felder nicht kopieren


def _winter(w):
    v = _V
    g = v["g"][v["g"].winter == w].reset_index(drop=True)
    so = Sonne(g, v["st"], v["sw"], v["c"], v["t"], v["Z"])
    g = T.merkmale(g, v["s"], v["D"], v["EA"], v["Z"], v["S"], haken=so)
    return pd.concat([g, pd.DataFrame(so.A)], axis=1)


def teil_ziele(r, bericht):
    from sklearn.ensemble import HistGradientBoostingClassifier
    w = r.winter.to_numpy()
    ziele = {"feucht": (r.y == 4).to_numpy(), "Kruste (trägt oder bricht)": r.y.isin([5, 6]).to_numpy(), "uneben (Wind)": (r.y == 7).to_numpy()}
    log = lambda c, a=0.5: np.log(np.maximum(r[c], 0) + a)
    grund = np.stack([r.ta, r.z / 1000, log("neu24"), log("neu72"), r.t.dt.dayofyear.map(lambda d: d if d < 200 else d - 365) / 100, r.t.dt.hour,
                      r.seite.eq("north"), r.seite.eq("south")], 1).astype(float)
    wind = np.stack([log("q24", 20), log("q48", 20), log("dran"), r.bewegt, log("frisch"), r.spur], 1)
    anders = (r.sonne_A < 0.8 * r.sonne_B).to_numpy()
    bericht += [f"Orte, an denen die Sonne der letzten 3 Tage heute um mehr als 20 % zu klein ankommt: {anders.mean():.0%} aller Meldungen, "
                f"im Dezember und Januar {anders[r.t.dt.month.isin([12, 1])].mean():.0%}", ""]
    formel = {"feucht": lambda a: r[f"wasser_{a}"], "Kruste (trägt oder bricht)": lambda a: np.where(r[f"wasser_{a}"] < O.NASS_MM, r[f"schmelze_{a}"] * np.exp(-r[f"deck_{a}"] / 5), 0),
              "uneben (Wind)": lambda a: r.spur}
    merk = {}
    for ziel, y in ziele.items():
        bericht += [f"### {ziel} ({y.mean():.0%} der Meldungen)", "", "| Sonne | Formel: Treffer / Fehlalarm | T−F | AUC | gelernt: T−F | AUC | gelernt, betroffene Orte: AUC | Südhang Dez./Jan.: AUC |", "|---|---|---|---|---|---|---|---|"]
        for a in ARTEN:
            x = np.nan_to_num(np.asarray(formel[ziel](a), float))
            h, f, _ = T.tf(x, y, w)
            M = np.c_[grund, wind, r[f"wasser_{a}"], np.log(r[f"schmelze_{a}"].clip(lower=0) + 0.1), r[f"deck_{a}"], r[f"wmax_{a}"], r[f"sh24_{a}"] / 1000]
            p = np.zeros(len(r))
            for v in np.unique(w):
                m = w == v
                c = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.06, max_leaf_nodes=12, min_samples_leaf=150, l2_regularization=5, random_state=0)
                p[m] = c.fit(M[~m], y[~m]).predict_proba(M[m])[:, 1]
            h2, f2, _ = T.tf(p, y, w)
            sd = ((r.seite == "south") & r.t.dt.month.isin([12, 1])).to_numpy()
            merk[ziel, a] = p
            bericht.append(f"| {TEXT[a]} | {h:.0%} / {f:.0%} | {h - f:+.3f} | {T.auc(x, y):.3f} | {h2 - f2:+.3f} | {T.auc(p, y):.3f} | {T.auc(p[anders], y[anders]):.3f} | {T.auc(p[sd], y[sd]):.3f} |")
        # Unterschied A gegen B, Streuung über Tage
        tag = (r.k // 24).to_numpy()
        ut, inv = np.unique(tag, return_inverse=True)
        rg = np.random.default_rng(0)
        for b_, a_ in (("B", "A"), ("C", "D")):
            v = [T.auc(merk[ziel, b_][i], y[i]) - T.auc(merk[ziel, a_][i], y[i]) for i in (np.flatnonzero(np.bincount(rg.integers(0, len(ut), len(ut)), minlength=len(ut))[inv] > 0) for _ in range(30))]
            jw = [T.auc(merk[ziel, b_][w == u], y[w == u]) - T.auc(merk[ziel, a_][w == u], y[w == u]) for u in np.unique(w)]
            bericht.append("")
            bericht.append(f"Gewinn {TEXT[b_]} gegen {TEXT[a_]} (AUC, gelernt): {np.mean(v):+.4f} ({np.quantile(v, .05):+.4f} bis {np.quantile(v, .95):+.4f}); besser in {sum(x > 0 for x in jw)} von {len(jw)} Wintern")
        bericht.append("")
    return bericht


def _lern(X, y, tr, te):
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.06, max_leaf_nodes=12, min_samples_leaf=150, l2_regularization=5, random_state=0)
    return m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]


def teil_fair(r, bericht):
    """Welche Sonne stimmt? Gelernt nur dort, wo der Stationsschatten fast nichts ausmacht (A und B innerhalb 10 %): dort
    lernt das Modell, was eine bestimmte Sonne mit der Oberfläche macht, ohne den Fehler von heute mitzulernen. Geprüft
    dort, wo die Sonne heute um mehr als 20 % zu klein ankommt. Immer andere Winter."""
    v = r.sonne_A / np.maximum(r.sonne_B, 1)
    gut, weg = v.between(0.9, 1.1).to_numpy(), (v < 0.8).to_numpy()
    stark, dj = (v < 0.6).to_numpy(), r.t.dt.month.isin([12, 1]).to_numpy()
    w, tag = r.winter.to_numpy(), (r.k // 24).to_numpy()
    log = lambda c, a=0.5: np.log(np.maximum(r[c], 0) + a)
    grund = np.stack([r.ta, log("neu24"), log("neu72"), r.t.dt.hour, r.seite.eq("north"), r.seite.eq("south"), log("quelle"), r.spur], 1).astype(float)
    zeit = np.stack([r.z / 1000, r.t.dt.dayofyear.map(lambda d: d if d < 200 else d - 365) / 100], 1).astype(float)
    ziele = {"feucht": (r.y == 4).to_numpy(), "Kruste": r.y.isin([5, 6]).to_numpy(), "locker": r.y.isin([0, 1, 2, 3]).to_numpy()}
    M = {a: np.c_[grund, r[f"wasser_{a}"], np.log(r[f"schmelze_{a}"].clip(lower=0) + 0.1), r[f"deck_{a}"], r[f"wmax_{a}"], r[f"sh24_{a}"] / 1000] for a in ARTEN}
    kopf = " / ".join(TEXT[a] for a in ARTEN)
    bericht += [f"## Welche Sonne stimmt? Gelernt an {gut.sum()} Meldungen ohne Stationsschatten, geprüft an {weg.sum()} mit", "", f"Reihenfolge immer: {kopf}", ""]
    seite = r.seite.to_numpy()
    gruppen = [("mit Stationsschatten", weg, None), ("mit Stationsschatten, Süd", weg, "south"), ("mit Stationsschatten, flach", weg, "flat"), ("mit Stationsschatten, Nord", weg, "north"),
               ("starker Stationsschatten (über 40 %), Süd", stark, "south"), ("starker Stationsschatten, flach", stark, "flat"),
               ("Kontrolle: ohne Stationsschatten, Dez./Jan., Süd", gut & dj, "south"), ("Kontrolle: ohne, Dez./Jan., flach", gut & dj, "flat")]
    for hinweis, X in (("ohne Jahreszeit und Höhe als Hinweis", M), ("mit Jahreszeit und Höhe als Hinweis", {a: np.c_[M[a], zeit] for a in ARTEN})):
        bericht += [f"### Gelernt {hinweis}", "", "| Ziel | Orte | n | gemeldet | gerechnet | AUC | Fehlermass (kleiner ist besser) | korrigiert mit Schatten besser als Karte heute (90 %) | korrigiert besser als Modellhang heute (90 %) |", "|---|---|---|---|---|---|---|---|---|"]
        for ziel, y in ziele.items():
            P = {a: np.full(len(r), np.nan) for a in ARTEN}
            for u in np.unique(w):
                te, tr = np.flatnonzero(w == u), np.flatnonzero(gut & (w != u))
                for a in ARTEN:
                    P[a][te] = _lern(X[a], y, tr, te)
            for name, o, sn in gruppen:
                q = o if sn is None else o & (seite == sn)
                if q.sum() < 200 or y[q].sum() < T.MIN_N:
                    continue
                ll = {a: -np.where(y[q], np.log(np.clip(P[a][q], 1e-4, 1)), np.log(np.clip(1 - P[a][q], 1e-4, 1))) for a in ARTEN}
                _, inv = np.unique(tag[q], return_inverse=True)
                n_ = np.bincount(inv)
                rg = np.random.default_rng(0)
                zieh = [rg.integers(0, len(n_), len(n_)) for _ in range(400)]

                def besser(neu, alt):
                    d_ = np.bincount(inv, ll[alt] - ll[neu])
                    b = [d_[i].sum() / n_[i].sum() for i in zieh]
                    return f"{d_.sum() / n_.sum():+.4f} ({np.quantile(b, .05):+.4f} bis {np.quantile(b, .95):+.4f})"
                bericht.append(f"| {ziel} | {name} | {q.sum()} | {y[q].mean():.1%} | " + " / ".join(f"{P[a][q].mean():.1%}" for a in ARTEN) + " | " + " / ".join(f"{T.auc(P[a][q], y[q]):.3f}" for a in ARTEN)
                               + " | " + " / ".join(f"{ll[a].mean():.3f}" for a in ARTEN) + f" | {besser('C', 'D')} | {besser('B', 'A')} |")
        bericht.append("")
    # dieselbe Regel wie in der App, ohne Lernen
    bericht += ["Regel wie in der App, ohne Lernen (oben feucht; Kruste unter weniger als 5 cm Neuschnee):", "", "| Orte | Seite | n | gemeldet feucht | gerechnet | gemeldet Kruste | gerechnet | T−F Kruste |", "|---|---|---|---|---|---|---|---|"]
    yk, yf = ziele["Kruste"], ziele["feucht"]
    for name, o in (("mit Stationsschatten", weg), ("ohne", gut), ("ohne, Dez./Jan.", gut & dj)):
        for sname in SEITEN:
            q = o & (seite == sname)
            if q.sum() < 200:
                continue
            na = {a: (r[f"wasser_{a}"] > O.NASS_MM).to_numpy()[q] for a in ARTEN}
            kr = {a: ((r[f"deck_{a}"] < O.KRUSTE_CM) & (r[f"wmax_{a}"] > O.NASS_MM)).to_numpy()[q] & ~na[a] for a in ARTEN}
            bericht.append(f"| {name} | {dict(zip(SEITEN, ('Nord', 'Süd', 'flach')))[sname]} | {q.sum()} | {yf[q].mean():.0%} | " + " / ".join(f"{na[a].mean():.0%}" for a in ARTEN) + f" | {yk[q].mean():.0%} | "
                           + " / ".join(f"{kr[a].mean():.0%}" for a in ARTEN) + " | " + " / ".join(f"{kr[a][yk[q]].mean() - kr[a][~yk[q]].mean():+.2f}" for a in ARTEN) + " |")
    bericht.append("")
    return bericht


def teil_wind(r, bericht):
    y = (r.y == 7).to_numpy()
    w = r.winter.to_numpy()
    bericht += ["## Wind-Engine mit gebundenem Schnee", "", "| Mass | Treffer / Fehlalarm | T−F | AUC |", "|---|---|---|---|"]
    for name, x in (("Windspur, ohne Nässe", r.spur), ("nasser Schnee ist gebunden", r.spur_B), ("Windspur, aber nicht, wo es jetzt nass ist", r.spur * (r.wasser_B <= O.NASS_MM)), ("dito, und nicht, wo eine Kruste liegt", r.spur * ((r.wasser_B <= O.NASS_MM) & ~((r.deck_B < O.KRUSTE_CM) & (r.wmax_B > O.NASS_MM))))):
        h, f, _ = T.tf(np.asarray(x, float), y, w)
        bericht.append(f"| {name} | {h:.0%} / {f:.0%} | {h - f:+.3f} | {T.auc(np.asarray(x, float), y):.3f} |")
    lage = np.select([r.wasser_B > O.NASS_MM, (r.deck_B < O.KRUSTE_CM) & (r.wmax_B > O.NASS_MM)], ["nass", "Kruste"], "trocken")
    sp = np.digitize(r.spur, [0.05, 0.15, 0.4, 0.7])
    bericht += ["", "Anteil «uneben» je Windspur (Zeile: Oberfläche nach der Bilanz):", "", "| | < 0.05 | 0.05–0.15 | 0.15–0.4 | 0.4–0.7 | > 0.7 |", "|---|---|---|---|---|---|"]
    for l in ("trocken", "Kruste", "nass"):
        bericht.append(f"| {l} | " + " | ".join(str(T.zeig(((lage == l) & (sp == k)).sum(), f"{y[(lage == l) & (sp == k)].mean():.0%} ({int(((lage == l) & (sp == k)).sum())})")) for k in range(5)) + " |")
    zk = np.digitize(r.z, [1500, 1800, 2100, 2400, 2700])
    bericht += ["", "Dasselbe je Höhe (nur trocken):", "", "| Höhe | < 0.05 | 0.05–0.15 | 0.15–0.4 | 0.4–0.7 | > 0.7 |", "|---|---|---|---|---|---|"]
    for i, nme in enumerate(("< 1500", "1500–1800", "1800–2100", "2100–2400", "2400–2700", "> 2700")):
        bericht.append(f"| {nme} | " + " | ".join(str(T.zeig(((lage == 'trocken') & (zk == i) & (sp == k)).sum(), f"{y[(lage == 'trocken') & (zk == i) & (sp == k)].mean() if ((lage == 'trocken') & (zk == i) & (sp == k)).any() else 0:.0%}")) for k in range(5)) + " |")
    # was die Bäume mehr wissen: eine Gruppe weglassen
    from sklearn.ensemble import HistGradientBoostingClassifier
    log = lambda c, a=0.5: np.log(np.maximum(r[c], 0) + a)
    M = {"Wind": np.stack([log("q24", 20), log("q48", 20), r.bewegt, log("frisch"), r.spur, r.spur_B], 1), "Neuschnee": np.stack([log("dran"), log("neu24"), log("neu72")], 1),
         "Temperatur": r[["ta"]].to_numpy(), "Sonne und Nässe": np.stack([r.wasser_B, r.schmelze_B, r.deck_B, r.wmax_B, r.sh24_B], 1), "Höhe": r[["z"]].to_numpy(),
         "Jahreszeit": r.t.dt.dayofyear.map(lambda d: d if d < 200 else d - 365).to_numpy()[:, None], "Seite": np.stack([r.seite.eq("north"), r.seite.eq("south")], 1).astype(float)}
    bericht += ["", "Was braucht es, um «uneben» zu treffen? Gelerntes Modell, je eine Gruppe weggelassen:", "", "| weggelassen | T−F | AUC |", "|---|---|---|"]
    for weg in (None, *M):
        X = np.concatenate([v for k, v in M.items() if k != weg], 1)
        p = np.zeros(len(r))
        for v in np.unique(w):
            m = w == v
            p[m] = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.06, max_leaf_nodes=12, min_samples_leaf=150, l2_regularization=5, random_state=0).fit(X[~m], y[~m]).predict_proba(X[m])[:, 1]
        h, f, _ = T.tf(p, y, w)
        bericht.append(f"| {weg or 'nichts'} | {h - f:+.3f} | {T.auc(p, y):.3f} |")
    return bericht


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ordner", required=True)
    p.add_argument("--ab", default="2020-10-01")
    p.add_argument("--bis", default="2026-12-31")
    p.add_argument("--probe", type=int, default=0)
    p.add_argument("--laden", action="store_true", help="nur die Strahlungsdaten der Stationen holen")
    a = p.parse_args()
    t0 = time.time()
    teile = json.loads((HIER / "sf_sonne.json").read_text()).get("teile") or ["fair", "ziele", "wind"]
    if not a.laden and not {"fair", "ziele", "wind"} & set(teile):
        return                                     # nur sf_kette.py
    if a.laden:
        s, _, _ = laden(a.ordner, a.ab, a.bis)
        print(f"{len(s)} Stationen mit Globalstrahlung; {time.time() - t0:.0f} s")
        return
    s, D, _ = daten.stationen(a.ordner, a.ab, a.bis)
    Z = np.nan_to_num(daten.dem50(Path(a.ordner) / "dem50.npy"), nan=500.0)
    f = Path(a.ordner) / "exposition.npy"
    S = np.load(f).astype(np.float32) if f.exists() else F.stroemung(Z)
    s, EA = daten.lage(s, Z, S)
    st, sw, c, t = sonnenstationen(a.ordner, a.ab, a.bis, Z)
    print(f"{len(st)} Stationen mit Globalstrahlung, Klarheit bekannt in {np.isfinite(c).mean() / np.isfinite(np.where(sw > 40, sw, np.nan)).mean():.0%} der hellen Stunden; {time.time() - t0:.0f} s", flush=True)
    g = T.orte(T.meldungen(a.probe, a.ab, a.bis), Z)
    _V.update(g=g, st=st, sw=sw, c=c, t=t, Z=Z, s=s, D=D, EA=EA, S=S)
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("fork")) as ex:
        g = pd.concat(ex.map(_winter, g.winter.value_counts().index), ignore_index=True).sort_values("k", kind="stable").reset_index(drop=True)
    r = T.zeilen(g)
    for q, arten in (("wasser", ARTEN), ("schmelze", ARTEN), ("deck", ARTEN), ("wmax", ARTEN), ("sh24", ARTEN), ("spur", "B")):
        for art in arten:
            r[f"{q}_{art}"] = np.select([r.seite == x for x in SEITEN], [r[f"{q}_{art}_{x}"] for x in SEITEN])
    print(f"Oberfläche an {len(g)} Orten gerechnet; {time.time() - t0:.0f} s", flush=True)
    print(f"# Korrigierte Sonne an {len(r)} SF-Meldungen je Seite\n")
    if "fair" in teile:
        print("\n".join(teil_fair(r, [])), flush=True)
    if "ziele" in teile:
        print("\n".join(teil_ziele(r, ["## Alle Orte, gelernt mit Jahreszeit und Höhe", ""])), flush=True)
    if "wind" in teile:
        print("\n".join(teil_wind(r, [])), flush=True)
    print(f"\n_{time.time() - t0:.0f} s_")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:                         # noqa: BLE001  nur Art und Zeile, nie Inhalte von Meldungen
        import traceback
        print("Fehler:", type(e).__name__, "|", " < ".join(f"{Path(f.filename).name}:{f.lineno}" for f in reversed(traceback.extract_tb(e.__traceback__)[-4:])))
        sys.exit(1)
