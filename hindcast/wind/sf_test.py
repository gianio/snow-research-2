#!/usr/bin/env python3
"""Wind-Engine gegen beobachtete Schneeoberflächen (SF-Meldungen). Nur Kennzahlen.

Je Meldung (Ort, Stunde, Seite Nord/Süd/flach) rechnet die Engine aus den Stationsmessungen der 10 Tage davor,
was der Wind dort gemacht hat. Fragen:
  1. Wie gut trifft sie «uneben (Wind)»? Grenze immer aus den anderen Wintern. Vergleich: nächste Gratstation allein.
  2. Was melden Leute dort, wo die Engine verblasen, abgetragen, windgepresst, abgelagert sagt?
  3. Bringt das Gelände am Fleck (50 m) etwas? Paare vom selben Tag aus derselben Gegend und Höhe.
  4. Lee oder Luv: welche Seite ist uneben, wenn nur eine es ist?

Datenschutz: SF nur aus Secrets, im Speicher des Runners. Ausgegeben werden nur Summen; Gruppen unter MIN_N
Meldungen erscheinen als «<n». Es wird keine Datei mit Meldungen geschrieben.

  python hindcast/wind/sf_test.py --ordner wind_daten --ab 2020-10-01 --bis 2026-12-31
  python hindcast/wind/sf_test.py --probe 4000 ...        # erfundene Meldungen, prüft nur den Ablauf
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import daten  # noqa: E402
import engine as E  # noqa: E402
import feld as F  # noqa: E402
import gelaende as G  # noqa: E402

CATS = ["LOOSE_NEW_SNOW", "LOOSE_FACETS", "SURFACE_HOAR_SMALL", "SURFACE_HOAR_LARGE", "MOIST", "HARD", "BREAKABLE", "UNEVEN"]
DE = ["locker neu", "locker kantig", "Reif klein", "Reif gross", "feucht", "trägt", "bricht", "uneben"]
SEITEN = {"north": 0.0, "south": 180.0, "flat": np.nan}
UNEBEN, TRAEGT, LOCKER = 7, 5, 0
MIN_N = 10
TAGE = 10
NARBE = [(2, 10), (4, 10), (8, 10), (16, 10), (8, 5), (8, 20)]      # Tage, cm Neuschnee: so lange sieht man Windspuren


def meldungen(probe, ab, bis):
    if probe:
        r = np.random.default_rng(1)
        t = pd.Timestamp(ab) + pd.to_timedelta(r.integers(30 * 24, int((pd.Timestamp(bis) - pd.Timestamp(ab)) / pd.Timedelta(hours=1)) - 24, probe), unit="h")
        g = pd.DataFrame({"t": t, "lat": r.uniform(46.2, 46.95, probe), "lon": r.uniform(7.2, 10.3, probe)})
        for s in SEITEN:
            g[s] = np.where(r.random(probe) < 0.7, r.integers(0, 8, probe), -1)
    else:
        import surf_obs
        o = surf_obs.load()
        g = pd.DataFrame({"t": pd.to_datetime([x["t"][:16] for x in o]), "lat": [x["lat"] for x in o], "lon": [x["lon"] for x in o]})
        for s in SEITEN:
            g[s] = [CATS.index(x[s]) if x.get(s) in CATS else -1 for x in o]
    g["k"] = ((g.t - pd.Timestamp(ab)) / pd.Timedelta(hours=1)).round().astype(int)
    m = g.t.dt.month
    g = g[(g.k > TAGE * 24) & (g.t < pd.Timestamp(bis) - pd.Timedelta(hours=2)) & m.isin([11, 12, 1, 2, 3, 4])]
    g["winter"] = np.where(g.t.dt.month >= 8, g.t.dt.year, g.t.dt.year - 1)
    return g.sort_values("k").reset_index(drop=True)


def orte(g, Z):
    """Meldungen ab 1000 m mit Lage (LV95) und Höhe aus dem 50-m-Raster."""
    g = g.copy()
    g["e"], g["n"] = G.punkte_lv95(g.lon, g.lat)
    g["z"] = G.bilinear(Z, g.e, g.n)
    return g[np.isfinite(g.z) & (g.z > 1000)].reset_index(drop=True)


def merkmale(g, s, D, EA, Z, S, haken=None):
    """Engine an jedem Ort der Meldungen; eine Zeile je Meldung. haken: rechnet je Tagesblock mit denselben Reihen weiter."""
    g = g.copy()
    Ea = np.stack([G.bilinear(S[i], g.e, g.n) for i in range(4)], 1)
    sx = G.sx_punkte(Z, g.e, g.n, laengen=(300, 1000))
    q, dw = F.antrieb(D["vw"]), D["dw"]
    frei, sf = s.frei.to_numpy(), s.schneefeld.to_numpy()
    p = daten.neuschnee(D["hs"])
    st_e, st_n, st_z, st_E = (s[c].to_numpy(float) for c in ("e", "n", "z", "E"))
    n = len(g)
    A = {k: np.full(n, np.nan, np.float32) for k in ("q24", "q48", "q24_nah", "quelle", "spur", "dran", "bewegt", "frisch", "ta", "neu24", "neu72", "richtung", "einheit", "km")}
    A |= {f"narbe{i}": np.zeros(n, np.float32) for i in range(len(NARBE))}
    A["narbe_fleck"] = np.zeros(n, np.float32)
    h = TAGE * 24
    for _, ix in g.groupby(g.k // 24).indices.items():
        k1, k0 = int(g.k.iloc[ix].max()), int(g.k.iloc[ix].min()) - h
        w0 = slice(k0, k1 + 1)
        e_, n_, z_ = (g[c].to_numpy(float)[ix] for c in ("e", "n", "z"))
        W = F.gewichte(e_, n_, z_, st_e, st_n, st_z, frei)
        Q = np.nan_to_num(F.transport(q[:, w0], W, st_E, st_z, z_))
        ri, ei = F.richtung(q[:, w0], dw[:, w0], W)
        d = np.hypot(e_[:, None] - st_e, n_[:, None] - st_n) / 1000
        ws = np.exp(-d / 8) * sf
        pp, tt = p[:, w0], D["ta"][:, w0] + 0.0065 * st_z[:, None]
        mitt = lambda X: (ws @ np.nan_to_num(X)) / np.maximum(ws @ np.isfinite(X), 1e-9)
        P, T = mitt(pp), mitt(tt) - 0.0065 * z_[:, None]
        r = E.reihe(P, T, Q)
        if haken is not None:
            haken(g, ix, k0, g.k.to_numpy()[ix] - k0, P, T, Q)
        # Windspuren: bleiben, bis Neuschnee sie zudeckt oder sie verblassen
        b = np.where(r["dran"] * r["bewegt"] >= E.CM_SPUERBAR, r["bewegt"], 0.0)
        Es = F.exposition(Ea[ix].T, np.degrees(np.arctan2((Q * np.sin(np.radians(ri))).sum(1), (Q * np.cos(np.radians(ri))).sum(1))) % 360)
        bf = E.anteil_am_fleck(b, Es[:, None])
        N = [np.zeros(len(ix)) for _ in NARBE]
        Nf = np.zeros(len(ix))
        zeit = g.k.to_numpy()[ix] - k0
        nah = np.where(frei & (np.isfinite(q[:, w0]).mean(1) > 0.5), d, np.inf).argmin(1)
        cs = np.cumsum(np.pad(Q, ((0, 0), (1, 0))), 1)
        cp = np.cumsum(np.pad(P, ((0, 0), (1, 0))), 1)
        cn = np.cumsum(np.pad(np.nan_to_num(q[nah][:, w0]), ((0, 0), (1, 0))), 1)
        for t in range(Q.shape[1]):
            for i, (tg, cm) in enumerate(NARBE):
                N[i] = np.maximum(N[i] * np.exp(-1 / (24 * tg) - P[:, t] / cm), b[:, t])
            Nf = np.maximum(Nf * np.exp(-1 / (24 * 8) - P[:, t] / 10), bf[:, t])
            j = np.flatnonzero(zeit == t)
            if len(j):
                o = ix[j]
                for i in range(len(NARBE)):
                    A[f"narbe{i}"][o] = N[i][j]
                A["narbe_fleck"][o] = Nf[j]
                A["q24"][o], A["q48"][o] = cs[j, t + 1] - cs[j, t - 23], cs[j, t + 1] - cs[j, t - 47]
                A["q24_nah"][o] = cn[j, t + 1] - cn[j, t - 23]
                A["neu24"][o], A["neu72"][o] = cp[j, t + 1] - cp[j, t - 23], cp[j, t + 1] - cp[j, t - 71]
                for a, b_ in (*((k_, r[k_]) for k_ in ("quelle", "spur", "dran", "bewegt", "frisch")), ("ta", T)):
                    A[a][o] = b_[j, t]
                f = slice(t - 47, t + 1)
                g_ = Q[j][:, f] + 1.0
                x, y = (g_ * np.sin(np.radians(ri[j][:, f]))).sum(1), (g_ * np.cos(np.radians(ri[j][:, f]))).sum(1)
                A["richtung"][o] = np.degrees(np.arctan2(x, y)) % 360
                A["einheit"][o] = np.hypot(x, y) / g_.sum(1)
                A["km"][o] = d[j, nah[j]]
    for k, v in A.items():
        g[k] = v
    a = g.richtung.to_numpy(float)
    g["E"] = F.exposition(Ea.T, a)
    pick = lambda L, x: sx[L][np.arange(n), (np.round(x / 10) % 36).astype(int)]
    g["lee"], g["sx300"] = pick(1000, a) - pick(1000, a + 180), pick(300, a)
    g["bewegt_fleck"], g["spur_fleck"] = E.anteil_am_fleck(g.bewegt, g.E), E.anteil_am_fleck(g.spur, g.E)
    return g


def zeilen(g):
    """Eine Zeile je Meldung und Seite."""
    o = []
    for s, asp in SEITEN.items():
        t = g[g[s] >= 0].copy()
        t["y"], t["seite"] = t[s], s
        t["lee_seite"] = 0.0 if np.isnan(asp) else -np.cos(np.radians(t.richtung - asp))      # +1: Seite liegt im Lee
        o.append(t)
    return pd.concat(o, ignore_index=True)


def grenze(x, y):
    c = np.unique(np.quantile(x, np.linspace(0.02, 0.995, 150)))
    v = [(x[y] >= a).mean() - (x[~y] >= a).mean() for a in c]
    return c[int(np.argmax(v))]


def tf(x, y, w):
    """Treffer, Fehlalarm; Grenze je Winter aus den anderen."""
    j = np.zeros(len(x), bool)
    for a in np.unique(w):
        m = w == a
        j[m] = x[m] >= grenze(x[~m], y[~m])
    return j[y].mean(), j[~y].mean(), j


def auc(x, y):
    r = pd.Series(x).rank().to_numpy()
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def zeig(n, wert):
    return wert if n >= MIN_N else f"<{MIN_N}"


def teil1(r):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    y, w = (r.y == UNEBEN).to_numpy(), r.winter.to_numpy()
    L = [f"## 1. «uneben (Wind)» treffen: {len(r)} Meldungen je Seite, {y.mean():.0%} uneben", "",
         "| Mass | Treffer | Fehlalarm | T−F | AUC | " + " | ".join(f"{a % 100}/{(a + 1) % 100}" for a in np.unique(w)) + " |",
         "|---|---|---|---|---|" + "---|" * len(np.unique(w))]
    X = {"nächste Gratstation, 24 h": r.q24_nah, "Stationen auf den Ort gerechnet, 24 h": r.q24, "dito 48 h": r.q48,
         "Engine: Anteil bewegt am Grat": np.where(r.dran * r.bewegt >= E.CM_SPUERBAR, r.bewegt, 0),
         "Engine: Anteil bewegt am Fleck (50 m)": np.where(r.dran * r.bewegt_fleck >= E.CM_SPUERBAR, r.bewegt_fleck, 0),
         "Engine: cm bewegt": r.dran * r.bewegt, "Engine: frischer Triebschnee": r.frisch,
         "Engine: Windspur am Grat": r.spur, "Engine: Windspur am Fleck (50 m)": r.spur_fleck}
    for i, (t, c) in enumerate(NARBE):
        X[f"Windspur, {t} Tage, deckt sich mit {c} cm zu"] = r[f"narbe{i}"]
    X["Windspur am Fleck (50 m), 8 Tage, 10 cm"] = r.narbe_fleck
    log = lambda c: np.log(np.maximum(r[c], 0) + {"q24": 20, "q48": 20}.get(c, 0.5))
    gross = np.stack([log("q24"), log("q48"), log("dran"), r.bewegt, log("frisch"), r.narbe2, r.narbe0, log("neu24"), log("neu72"), r.ta, r.z / 1000,
                      r.t.dt.dayofyear.map(lambda d: d if d < 200 else d - 365) / 100], 1)
    fein = np.c_[gross, r.E, r.lee / 20, r.sx300 / 20, r.bewegt_fleck, r.narbe_fleck]
    seite = np.c_[fein, r.seite.eq("north"), r.seite.eq("south"), r.lee_seite, r.lee_seite * r.bewegt]
    for name, M in (("gelernt: nur Wetter an der Höhe", gross), ("  dazu Gelände am Fleck (50 m)", fein), ("  dazu Seite Nord/Süd und Lee/Luv", seite)):
        for art in ("Formel", "Bäume"):
            pr = np.zeros(len(r))
            for a in np.unique(w):
                m = w == a
                mu, sd = np.nanmean(M[~m], 0), np.nanstd(M[~m], 0) + 1e-6
                N = np.nan_to_num((M - mu) / sd)
                c = LogisticRegression(C=0.3, max_iter=400) if art == "Formel" else HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=12, min_samples_leaf=150, l2_regularization=5)
                pr[m] = c.fit(N[~m], y[~m]).predict_proba(N[m])[:, 1]
            X[f"{name} ({art})"] = pr
    best = {}
    for name, x in X.items():
        x = np.nan_to_num(np.asarray(x, float))
        h, f, j = tf(x, y, w)
        best[name] = j
        L.append(f"| {name} | {h:.0%} | {f:.0%} | {h - f:+.2f} | {auc(x, y):.2f} | " + " | ".join(
            str(zeig((y & (w == a)).sum(), f"{j[y & (w == a)].mean() - j[~y & (w == a)].mean():+.2f}")) for a in np.unique(w)) + " |")
    q = r.z >= 1800
    L += ["", f"Nur ab 1800 m ({int(q.sum())} Meldungen, {y[q].mean():.0%} uneben), gleiche Grenzen:", ""]
    for name in ("nächste Gratstation, 24 h", "Stationen auf den Ort gerechnet, 24 h", "Engine: Anteil bewegt am Grat", "Windspur, 8 Tage, deckt sich mit 10 cm zu"):
        j = best[name]
        L.append(f"- {name}: Treffer {j[y & q].mean():.0%}, Fehlalarm {j[~y & q].mean():.0%}")
    return L, best


def teil2(r):
    L = ["", "## 2. Was melden Leute, wo die Engine einen Zustand sagt?", ""]
    lee = np.where(r.seite == "flat", 0.0, 20 * r.lee_seite)
    for titel, Ex, le in (("Fleck aus der 50-m-Karte (Exposition und Lee am Meldeort)", r.E, r.lee), ("nur grob: Schneefeld (E = 0), Seite im Lee oder Luv", 0.0 * r.E, lee), ("nur grob: freier Grat (E = 0.7)", 0.0 * r.E + 0.7, 0 * lee)):
        z, _, _ = E.fleck(r.quelle.to_numpy(), r.spur.to_numpy(), np.asarray(Ex, float), np.asarray(le, float))
        L += [f"**{titel}**", "", "| Engine | n | " + " | ".join(DE) + " |", "|---|---|" + "---|" * 8]
        for k, name in enumerate(E.NAMEN):
            m = z == k
            L.append(f"| {name} | {zeig(m.sum(), m.sum())} | " + " | ".join(str(zeig(m.sum(), f"{(r.y[m] == c).mean():.0%}")) for c in range(8)) + " |")
        L.append("| alle | " + str(len(r)) + " | " + " | ".join(f"{(r.y == c).mean():.0%}" for c in range(8)) + " |")
        w, y = np.isin(z, (E.VERBLASEN, E.ABGETRAGEN, E.WINDGEPRESST)), (r.y == UNEBEN).to_numpy()
        L += ["", f"Wind am Werk (verblasen, abgetragen oder windgepresst) gegen «uneben»: Treffer {w[y].mean():.0%}, Fehlalarm {w[~y].mean():.0%}; "
              + "T−F je Winter " + " ".join(f"{w[y & (r.winter == a)].mean() - w[~y & (r.winter == a)].mean():+.2f}" for a in np.unique(r.winter)), ""]
    return L


def teil5(r):
    """Ab wann merkt man den Wind? Anteil je Meldung nach Stärke der Windspur am Fleck."""
    r = r[~r.y.isin([4])]                          # «feucht» sagt nichts über Wind
    b = np.digitize(r.spur_fleck, [0.02, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    name = ["< 0.02", "0.02–0.1", "0.1–0.2", "0.2–0.3", "0.3–0.4", "0.4–0.5", "0.5–0.6", "0.6–0.7", "0.7–0.8", "> 0.8"]
    L = ["", "## 5. Ab wann merkt man den Wind? (ohne «feucht»)", ""]
    for titel, m in (("alle Höhen", r.z > 0), ("ab 1800 m", r.z >= 1800), ("ab 1800 m, Nordseite", (r.z >= 1800) & (r.seite == "north")), ("ab 1800 m, Südseite", (r.z >= 1800) & (r.seite == "south"))):
        L += [f"**{titel}**", "", "| Windspur am Fleck | n | locker neu | alt locker / Reif | trägt | bricht | uneben | uneben je Winter |", "|---|---|---|---|---|---|---|---|"]
        for k, nme in enumerate(name):
            q = m.to_numpy() & (b == k)
            y = r.y.to_numpy()[q]
            jw = " ".join(zeig(int((r.winter.to_numpy()[q] == a).sum()), f"{(y[r.winter.to_numpy()[q] == a] == UNEBEN).mean() if (r.winter.to_numpy()[q] == a).any() else 0:.0%}") for a in np.unique(r.winter))
            L.append(f"| {nme} | {zeig(q.sum(), q.sum())} | " + " | ".join(str(zeig(q.sum(), f"{np.isin(y, c).mean() if len(y) else 0:.0%}")) for c in ([0], [1, 2, 3], [5], [6], [7])) + f" | {jw} |")
        L.append("")
    return L


def paare(r, ziel, bis_km=10, dz=200, gegen=None):
    """Meldungspaare vom selben Tag, gleiche Seite, nahe, ähnliche Höhe: eine ist ziel, die andere nicht."""
    a, b = [], []
    for _, ix in r.groupby([r.k // 24, "seite"]).indices.items():
        y = r.y.to_numpy()[ix]
        p, n = ix[y == ziel], ix[(y != ziel) if gegen is None else np.isin(y, gegen)]
        if not len(p) or not len(n):
            continue
        d = np.hypot(r.e.to_numpy()[p][:, None] - r.e.to_numpy()[n], r.n.to_numpy()[p][:, None] - r.n.to_numpy()[n])
        i, j = np.nonzero((d > 150) & (d < bis_km * 1000) & (np.abs(r.z.to_numpy()[p][:, None] - r.z.to_numpy()[n]) < dz))
        a.append(p[i])
        b.append(n[j])
    return (np.concatenate(a), np.concatenate(b)) if a else (np.zeros(0, int),) * 2


def teil3(r):
    L = ["", "## 3. Bringt das Gelände am Fleck (50 m) etwas?", "",
         "Paare vom selben Tag, gleiche Seite, 150 m bis 10 km auseinander, höchstens 200 m Höhenunterschied; eine Meldung nennt das Ziel, die andere nicht. "
         "Wie oft hat die Ziel-Meldung den höheren Wert? 50 % = Zufall. In Klammern der Bereich (90 %) über Tage gezogen.", "",
         "| Ziel | Paare | Tage | Exposition E | Lee-Schutz | Schutz 300 m | Höhe |", "|---|---|---|---|---|---|---|"]
    rg = np.random.default_rng(0)
    for name, ziel, gegen, wind in (("uneben, alle Tage", UNEBEN, None, 0), ("uneben, nach starkem Wind", UNEBEN, None, 0.4), ("uneben statt locker, nach starkem Wind", UNEBEN, [0, 1, 2, 3], 0.4),
                                    ("trägt statt locker, nach starkem Wind", TRAEGT, [0, 1, 2, 3], 0.4), ("locker neu, nach starkem Wind", LOCKER, None, 0.4)):
        q = r[r.narbe2 >= wind].reset_index(drop=True)
        a, b = paare(q, ziel, gegen=gegen)
        if len(a) < 100:
            L.append(f"| {name} | {zeig(len(a), len(a))} | – | – | – | – | – |")
            continue
        tag = (q.k.to_numpy() // 24)[a]
        ut, inv = np.unique(tag, return_inverse=True)
        zelle = []
        for c in ("E", "lee", "sx300", "z"):
            x = q[c].to_numpy(float)
            v = (x[a] > x[b]) + 0.5 * (x[a] == x[b])
            # jeder Tag zählt mit höchstens 20 Paaren, sonst bestimmen wenige Tage alles
            s_, n_ = np.bincount(inv, v), np.bincount(inv)
            g_ = np.minimum(n_, 20) / n_
            B = [(lambda i: (s_ * g_)[i].sum() / (n_ * g_)[i].sum())(rg.integers(0, len(ut), len(ut))) for _ in range(400)]
            zelle.append(f"{(s_ * g_).sum() / (n_ * g_).sum():.0%} ({np.quantile(B, .05):.0%}–{np.quantile(B, .95):.0%})")
        L.append(f"| {name} | {len(a)} | {len(ut)} | " + " | ".join(zelle) + " |")
    return L


def teil4(g):
    L = ["", "## 4. Lee oder Luv?", "",
         "Meldungen, die Nord und Süd nennen und bei denen genau eine Seite uneben ist; Wind klar aus Nord oder Süd (Lee-Anteil > 0.5), seit dem Schneefall spürbar verfrachtet.", ""]
    m = (g.north >= 0) & (g.south >= 0) & (g.narbe2 >= 0.3) & (g.einheit > 0.6)
    c = np.cos(np.radians(g.richtung))                        # +1: Wind aus Nord, Nordseite ist Luv
    for name, ziel in (("uneben", UNEBEN), ("trägt", TRAEGT), ("locker neu", LOCKER)):
        ein = m & ((g.north == ziel) != (g.south == ziel)) & (np.abs(c) > 0.5)
        for wind, q in (("aus Nord", ein & (c > 0)), ("aus Süd", ein & (c < 0))):
            n = int(q.sum())
            L.append(f"- {name}, Wind {wind} (n {zeig(n, n)}): Nordseite {zeig(n, format((g.north[q] == ziel).mean() if n else 0, '.0%'))}, Südseite {zeig(n, format((g.south[q] == ziel).mean() if n else 0, '.0%'))}")
    return L


def teil6(r, ordner):
    """Wald: ist die Windspur unter Bäumen wirklich weg? Raster der App (ESA WorldCover, 100 m, 4 Stufen)."""
    L = ["## 6. Wald: «uneben» je Windspur am freien Grat", ""]
    f = Path(ordner) / "wald_100m.png"
    if not f.exists():
        b = daten._hole("https://raw.githubusercontent.com/gianio/sm-v17/release/1.0/variant_a/data/forest_100m.png")
        if b is None:
            return L + ["Waldraster nicht erreichbar", ""]
        f.write_bytes(b)
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    w = np.asarray(Image.open(f), np.float32) / 255.0                # LV03, links 480 000, oben 300 000
    z, s = ((300000.0 - (r.n - 1e6)) / 100).astype(int).clip(0, w.shape[0] - 1), ((r.e - 2e6 - 480000.0) / 100).astype(int).clip(0, w.shape[1] - 1)
    wald = np.select([w[z, s] < 0.2, w[z, s] > 0.9], [0, 2], 1)
    y, t = (r.y == UNEBEN).to_numpy(), np.digitize(r.spur, [0.1, 0.3, 0.6])
    for name, h in (("1300 bis 1700 m", r.z.between(1300, 1700)), ("1700 bis 2100 m", r.z.between(1700, 2100))):
        L += [f"**{name}**", "", "| Wald am Meldeort (100 m) | n | < 0.1 | 0.1–0.3 | 0.3–0.6 | > 0.6 |", "|---|---|---|---|---|---|"]
        for k, wn in enumerate(("offen", "teils", "dicht")):
            m = h.to_numpy() & (wald == k)
            L.append(f"| {wn} | {zeig(m.sum(), m.sum())} | " + " | ".join(str(zeig((m & (t == j)).sum(), f"{y[m & (t == j)].mean() if (m & (t == j)).any() else 0:.0%} ({int((m & (t == j)).sum())})")) for j in range(4)) + " |")
        L.append("")
    L += ["Zustand der Engine am Meldeort gegen «uneben» (Treffer / Fehlalarm, T−F):", "", "| Höhe | n | im Wald | ohne Wald gerechnet | mit Wald gerechnet |", "|---|---|---|---|---|"]
    a = [np.isin(E.fleck(r.quelle.to_numpy(), r.spur.to_numpy(), r.E.to_numpy(), r.lee.to_numpy(), wald=x)[0], (E.VERBLASEN, E.ABGETRAGEN, E.WINDGEPRESST)) for x in (0.0, w[z, s])]
    for name, h in (("1300 bis 1700 m", r.z.between(1300, 1700)), ("1700 bis 2100 m", r.z.between(1700, 2100)), ("über 2100 m", r.z > 2100), ("alle", r.z > 0)):
        h = h.to_numpy()
        for wn, m in (("alle", h), ("teils oder dicht", h & (wald > 0))):
            if (m & y).sum() >= MIN_N:
                L.append(f"| {name} | {m.sum()} | {wn} | " + " | ".join(f"{x[m & y].mean():.0%} / {x[m & ~y].mean():.0%}, {x[m & y].mean() - x[m & ~y].mean():+.2f}" for x in a) + " |")
    return L + [""]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ordner", required=True)
    p.add_argument("--ab", default="2020-10-01")
    p.add_argument("--bis", default="2026-12-31")
    p.add_argument("--probe", type=int, default=0)
    a = p.parse_args()
    t0 = time.time()
    s, D, _ = daten.stationen(a.ordner, a.ab, a.bis)
    Z = np.nan_to_num(daten.dem50(Path(a.ordner) / "dem50.npy"), nan=500.0)
    f = Path(a.ordner) / "exposition.npy"
    S = np.load(f).astype(np.float32) if f.exists() else F.stroemung(Z)
    s, EA = daten.lage(s, Z, S)
    print(f"{len(s)} Stationen, davon {int(s.frei.sum())} frei im Wind, {int(s.schneefeld.sum())} Schneefelder; {time.time() - t0:.0f} s", flush=True)
    g = meldungen(a.probe, a.ab, a.bis)
    g = merkmale(orte(g, Z), s, D, EA, Z, S)
    r = zeilen(g)
    print(f"{len(g)} Orte und Zeiten gerechnet, nächste Gratstation im Median {g.km.median():.0f} km; {time.time() - t0:.0f} s", flush=True)
    L, _ = teil1(r)
    L = [f"# Wind-Engine an den SF-Meldungen (Winter {', '.join(f'{x}/{(x + 1) % 100}' for x in np.unique(g.winter))})", ""] + L + teil2(r) + teil3(r) + teil4(g) + teil5(r) + teil6(r, a.ordner)
    print("\n".join(L), flush=True)
    print(f"\n_{time.time() - t0:.0f} s_")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:                         # noqa: BLE001  nur Art und Zeile, nie Inhalte von Meldungen
        import traceback
        print("Fehler:", type(e).__name__, "|", " < ".join(f"{Path(f.filename).name}:{f.lineno}" for f in reversed(traceback.extract_tb(e.__traceback__)[-4:])))
        sys.exit(1)
