#!/usr/bin/env python3
"""Baut die feste 50-m-Karte «Fang» (muster_50m.png). Nur nötig, wenn Gelände oder Lernziel sich ändern.

  hoehen    Schneehöhen vom Flugzeug, Davos, 10 Winter (EnviDat, doi 10.16904/envidat.418, Lizenz ODbL) -> 50 m.
            Liest nur die nötigen Teile der Zips (rund 7 statt 29 GB).
  ziel      daraus das Muster: cm Gewinn oder Verlust je cm bewegtem Schnee -> muster_ziel.npz (liegt im Repo)
  gelaende  swissALTI3D 2 m (swisstopo, frei nutzbar) ab 1250 m -> 10 m; rund 25 GB Verkehr, 3.3 GB auf der Platte
  karte     Formwerte rechnen, lernen, ganze Schweiz ab 1300 m schreiben
  pruefen   nur lernen und in ausgelassenen 2-km-Blöcken prüfen

  python hindcast/wind/muster_bauen.py --ordner bau_daten hoehen ziel gelaende karte
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
import daten  # noqa: E402
import engine as E  # noqa: E402
import feld as F  # noqa: E402
import gelaende as G  # noqa: E402
import muster as M  # noqa: E402

ZIEL = HIER / "muster_ziel.npz"
REGION = (2770000, 1200000, 600)                   # Davos: linke obere Ecke (LV95), Zellen je Seite
QUELLE = "https://zhc-c.s3.cloud.switch.ch/envidat-doi/10.16904_envidat.418/data/snowdepthmap_{}.zip"
FLUEGE = ("20170316", "20180411", "20190316", "20200406", "20210416", "20220323", "20230322", "20240411", "20250410", "20260405")
STAC = "https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swissalti3d/items"
MIND_GELAENDE, MIND_KARTE = 1250.0, 1300.0
KERN = 24                                          # km, Seitenlänge eines Rechenfensters ohne Rand


def _netz():
    import requests
    s = requests.Session()
    s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=32, max_retries=4))
    return s


# ---------------------------------------------------------------- 1. Schneehöhen
class _Fern(io.RawIOBase):
    """Datei im Netz, lesbar an beliebiger Stelle (für das Inhaltsverzeichnis der Zips)."""

    def __init__(self, netz, url):
        self.netz, self.url, self.ort = netz, url, 0
        self.n = int(netz.head(url, timeout=60).headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.ort

    def seek(self, o, woher=0):
        self.ort = (0, self.ort, self.n)[woher] + o
        return self.ort

    def readinto(self, b):
        k = min(len(b), self.n - self.ort)
        if k <= 0:
            return 0
        d = self.netz.get(self.url, headers={"Range": f"bytes={self.ort}-{self.ort + k - 1}"}, timeout=120).content
        b[:len(d)] = d
        self.ort += len(d)
        return len(d)


def _entpacken(netz, url, glied, ziel):
    """Ein Glied des Zips holen und gleich entpacken, in Happen (leere Flächen blähen sich stark auf)."""
    k = netz.get(url, headers={"Range": f"bytes={glied.header_offset}-{glied.header_offset + 29}"}, timeout=60).content
    a = glied.header_offset + 30 + int.from_bytes(k[26:28], "little") + int.from_bytes(k[28:30], "little")
    ende, crc = a + glied.compress_size, 0
    if glied.compress_type == zipfile.ZIP_DEFLATED:
        d = zlib.decompressobj(-15)
    elif glied.compress_type == 9:                 # Deflate64
        import inflate64
        d = inflate64.Inflater()
    else:
        d = None
    with open(ziel, "wb") as o:
        while a < ende:
            r = netz.get(url, headers={"Range": f"bytes={a}-{min(a + (32 << 20), ende) - 1}"}, timeout=180)
            r.raise_for_status()
            a, rest = a + len(r.content), r.content
            while rest:
                if glied.compress_type == zipfile.ZIP_DEFLATED:
                    b, rest = d.decompress(rest, 64 << 20), d.unconsumed_tail
                else:
                    b, rest = (d.inflate(rest) if d else rest), b""
                crc = zlib.crc32(b, crc)
                o.write(b)
    if crc != glied.CRC:
        raise OSError(f"Prüfsumme falsch: {glied.filename}")


def _auf_50m(pfad, links, oben, res):
    """Mittel der gültigen Pixel (0 bis 15 m) je Zelle der Region und ihr Anteil; gelesen wird alle 2 m ein Pixel."""
    import rasterio
    from rasterio.windows import Window
    x0, y1, n = REGION
    su, an, k = np.zeros(n * n), np.zeros(n * n), int(round(2.0 / res))
    with rasterio.open(pfad) as r:
        for y in range(0, r.height, 2048 * k):
            for x in range(0, r.width, 4096 * k):
                w = Window(x, y, min(4096 * k, r.width - x), min(2048 * k, r.height - y))
                h, b = int(np.ceil(w.height / k)), int(np.ceil(w.width / k))
                a = r.read(1, window=w, out_shape=(h, b))
                s = np.floor((links + (x + (np.arange(b) + 0.5) * k) * res - x0) / 50).astype(int)
                z = np.floor((y1 - oben + (y + (np.arange(h) + 0.5) * k) * res) / 50).astype(int)
                ok = np.isfinite(a) & (a >= 0) & (a <= 15) & ((s >= 0) & (s < n))[None] & ((z >= 0) & (z < n))[:, None]
                i = (z[:, None] * n + s[None])[ok]
                su += np.bincount(i, a[ok].astype(float), n * n)
                an += np.bincount(i, minlength=n * n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (su / an).reshape(n, n).astype(np.float32), (an / 625).reshape(n, n).astype(np.float32)


def hoehen(ordner):
    netz = _netz()
    for tag in FLUEGE:
        aus = ordner / f"hs50_{tag}.npz"
        if aus.exists():
            continue
        url = QUELLE.format(tag)
        glieder = {re.sub(r".*\.", "", g.filename.lower()): g for g in zipfile.ZipFile(io.BufferedReader(_Fern(netz, url), 1 << 16)).infolist()}
        art = "ovr" if "ovr" in glieder else "tif"               # .ovr: verkleinerte Fassung mit 1 m
        roh = ordner / f"{tag}.{art}"
        _entpacken(netz, url, glieder[art], roh)
        if art == "ovr":
            _entpacken(netz, url, glieder["tfw"], ordner / f"{tag}.tfw")
            a = [float(v) for v in (ordner / f"{tag}.tfw").read_text().split()]
            links, oben, res = a[4] - a[0] / 2, a[5] - a[3] / 2, 2 * a[0]
        else:
            import rasterio
            with rasterio.open(roh) as r:
                links, oben, res = r.transform.c, r.transform.f, r.transform.a
        hs, an = _auf_50m(roh, links, oben, res)
        np.savez_compressed(aus, hs=hs, an=an)
        roh.unlink()
        print(f"{tag}: {(an > 0.6).sum()} Zellen, Mittel {np.nanmean(hs[an > 0.6]):.2f} m", flush=True)


# ---------------------------------------------------------------- 2. Lernziel
def winter(ordner):
    """Je Flug: vom Wind bewegter Schnee nach Herkunft (12 x 30 Grad), in cm gesetztem Schnee am Flugtag."""
    import pandas as pd
    s, D, t0 = daten.stationen(ordner / "stationen", "2016-09-01", "2026-12-31")
    Z = np.nan_to_num(daten.dem50(str(ordner / "dem50.npy")), nan=500.0).astype(np.float32)
    s, _ = daten.lage(s, Z, F.stroemung(Z))
    x, y, z = REGION[0] + 16000.0, REGION[1] - 16000.0, 2400.0
    W = F.gewichte([x], [y], [z], s.e, s.n, s.z, s.frei)
    q = F.antrieb(D["vw"])
    T = np.nan_to_num(F.transport(q, W, s.E, s.z, [z]))
    ri = F.richtung(q, D["dw"], W)[0][0]
    d = np.hypot(x - s.e, y - s.n).to_numpy() / 1000
    w = np.exp(-d / 8) * s.schneefeld.to_numpy()
    m = lambda V: (w @ np.nan_to_num(V)) / np.maximum(w @ np.isfinite(V), 1e-9)
    neu = daten.neuschnee(D["hs"])
    fr = E.reihe(m(neu)[None], (m(D["ta"] + 0.0065 * s.z.to_numpy()[:, None]) - 0.0065 * z)[None], T)["frisch"][0].astype(float)
    b = np.maximum(fr - np.r_[0, fr[:-1]] * np.exp(-1 / E.TAU_FRISCH_H), 0)
    nah = np.flatnonzero(s.schneefeld.to_numpy() & (d < 25) & (s.z.to_numpy() > 1900))
    out = []
    for f in map(pd.Timestamp, FLUEGE):
        a, e = (int((v - t0) / pd.Timedelta(hours=1)) for v in (pd.Timestamp(f.year - 1, 10, 15), f + pd.Timedelta(hours=10)))
        H = D["hs"][nah]
        da = np.isfinite(H[:, a:e]).mean(1) > 0.9
        setz = np.median((np.nanmedian(H[:, e - 12:e + 12], 1) / np.nansum(neu[nah][:, a:e], 1))[da])
        out.append(setz * np.bincount(np.round(ri[a:e] / 30).astype(int) % 12, b[a:e], 12))
        print(f"{f.date()}: bewegt {b[a:e].sum():.0f} cm, davon am Flugtag noch {setz:.2f}", flush=True)
    return np.array(out)


def _region50(ordner):
    z = np.load(ordner / "gelaende_10m.npy", mmap_mode="r")
    i, j, n = int((G.Y1 - REGION[1]) / 10), int((REGION[0] - G.X0) / 10), REGION[2] * 5
    return M.block(np.array(z[i:i + n, j:j + n]), 5).astype(float)


def ziel(ordner):
    """Was am Fleck anders ist als an gleich hohem und gleich steilem Gelände, geteilt durch den bewegten Schnee.

    Je Winter abgezogen: Höhe, Lage in der Region, Nord-Süd (Sonne) und Lee/Luv am Hang. Danach die reine Neigung:
    Hänge über 30 Grad halten weniger Schnee, aber dieser Teil nimmt mit der Höhe nicht zu wie der Wind und hängt
    schwächer an ihm (Rutsche, Lawinen). Er gehört nicht in eine Windkarte. Null = flaches Schneefeld."""
    z = _region50(ordner)
    gy, gx = np.gradient(z, 50.0)
    ost, nord = gx / M.TAN30, -gy / M.TAN30
    s = np.hypot(ost, nord)
    y, x = np.mgrid[0:REGION[2], 0:REGION[2]] / 100.0 - 3.2
    h = (z - 2300) / 500
    grund = [h, h ** 2, h ** 3, nord, nord * h, nord * h * h, nord ** 3, x, y, x * y, x * x, y * y, 1 + 0 * h]
    W = winter(ordner)
    oben, unten, n = np.zeros(z.shape), np.zeros(z.shape), np.zeros(z.shape, int)
    for tag, w in zip(FLUEGE, W):
        a = np.load(ordner / f"hs50_{tag}.npz")
        ok = (a["an"] > 0.6) & np.isfinite(z) & (z > 1900) & (z < 3000) & (s < np.tan(np.radians(45)) / M.TAN30)
        lee = sum(w[k] * np.clip(ost * np.sin(k * np.pi / 6) + nord * np.cos(k * np.pi / 6), -1, 1) for k in range(12))
        A = np.stack([v[ok] for v in [*grund, lee]], 1)
        v = a["hs"][ok].astype(float) * 100
        oben[ok] += w.sum() * (v - A @ np.linalg.lstsq(A, v, rcond=None)[0])
        unten[ok] += w.sum() ** 2
        n[ok] += 1
    t = np.where(n >= 3, oben / np.maximum(unten, 1e-9), np.nan)
    g = np.nan_to_num(np.load(ordner / "dem50.npy"), nan=500.0).astype(np.float32)
    i, j = int((G.Y1 - REGION[1]) / 50), int((REGION[0] - G.X0) / 50)
    kuppe = F.stroemung(g).mean(0)[i:i + REGION[2], j:j + REGION[2]]
    flach = (s < np.tan(np.radians(12)) / M.TAN30) & (np.abs(kuppe) < 0.06)
    t = t - np.nanmean(t[flach])
    grad = np.degrees(np.arctan(s * M.TAN30))
    steil = np.array([(g, np.nanmean(t[np.abs(grad - g) < 2])) for g in np.arange(0, 47.5, 2.5)])
    t = (t - np.interp(grad, *steil.T)).astype(np.float16)
    np.savez_compressed(ZIEL, ziel=t, winter=n.astype(np.uint8), bewegt=W.astype(np.float32), fluege=np.array(FLUEGE), region=np.array(REGION),
                        steil=steil.astype(np.float32))
    m = lambda a, b, v: float(np.nanmean(t[(v >= a) & (v < b)].astype(float)))
    print(f"Lernziel: {np.isfinite(t).sum()} Zellen, Streuung {np.nanstd(t.astype(float)):.2f}, {np.isfinite(t[flach]).sum()} flache Bezugszellen")
    print("  abgezogen je Neigung:", " ".join(f"{a:.0f}° {b:+.2f}" for a, b in steil))
    st = [-1, -0.45, -0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.35, 0.5, 0.7, 2]
    print("  je Exposition:", " ".join(f"{np.nanmean(kuppe[np.isfinite(t) & (kuppe >= a) & (kuppe < b)]):+.2f} {m(a, b, kuppe):+.2f} |" for a, b in zip(st[:-1], st[1:])), flush=True)


# ---------------------------------------------------------------- 3. Gelände
def gelaende(ordner):
    import rasterio
    from pyproj import Transformer
    netz, T = _netz(), Transformer.from_crs(2056, 4326, always_xy=True)
    grob = np.nan_to_num(daten.dem50(str(ordner / "dem50.npy")), nan=0.0).reshape(230, 20, 360, 20).max((1, 3))      # höchster Punkt je km²

    def teil(b):
        e, n = T.transform([b[0], b[2], b[0], b[2]], [b[1], b[1], b[3], b[3]])
        url, o = f"{STAC}?bbox={min(e):.5f},{min(n):.5f},{max(e):.5f},{max(n):.5f}&limit=100", []
        while url:
            j = netz.get(url, timeout=60).json()
            o += [a["href"] for f in j["features"] for a in f["assets"].values() if a["href"].endswith("_2_2056_5728.tif")]
            url = next((v["href"] for v in j.get("links", []) if v["rel"] == "next"), None)
        return o

    liste = ordner / "gelaende.json"
    if not liste.exists():
        felder = [(G.X0 + j * 1000 + 50, G.Y1 - (i + 6) * 1000 + 50, G.X0 + (j + 6) * 1000 - 50, G.Y1 - i * 1000 - 50)
                  for i in range(0, 230, 6) for j in range(0, 360, 6) if grob[i:i + 6, j:j + 6].max() >= MIND_GELAENDE]
        neu = {}
        with ThreadPoolExecutor(12) as ex:
            for u in (u for o in ex.map(teil, felder) for u in o):
                jahr, e, n = map(int, re.search(r"swissalti3d_(\d{4})_(\d{4})-(\d{4})_2_", u).groups())
                i, j = int(G.Y1 / 1000) - n - 1, e - int(G.X0 / 1000)
                if 0 <= i < 230 and 0 <= j < 360 and grob[i, j] >= MIND_GELAENDE:
                    neu[i, j] = max(neu.get((i, j), (0, "")), (jahr, u))
        liste.write_text(json.dumps([[i, j, u] for (i, j), (_, u) in sorted(neu.items())]))
    k = json.loads(liste.read_text())
    pfad, stand = ordner / "gelaende_10m.npy", ordner / "gelaende_stand.npy"
    if not stand.exists():
        np.lib.format.open_memmap(pfad, "w+", np.float32, (23000, 36000))[:] = np.nan
        np.save(stand, np.zeros(len(k), bool))
    Z, da, t0 = np.lib.format.open_memmap(pfad, "r+"), np.load(stand), time.time()

    def eine(q):
        for v in range(5):
            try:
                with rasterio.MemoryFile(netz.get(k[q][2], timeout=90).content) as m, m.open() as r:
                    a = r.read(1).astype(np.float32)
                a[(a < 100) | (a > 5000)] = np.nan
                return q, np.nanmean(a.reshape(100, 5, 100, 5), axis=(1, 3))
            except Exception:                      # noqa: BLE001  (Netz: nochmals)
                time.sleep(1 + 2 * v)
        return q, None

    offen = np.flatnonzero(~da)
    with ThreadPoolExecutor(16) as ex:
        for s in range(0, len(offen), 1000):
            for q, a in ex.map(eine, offen[s:s + 1000]):
                if a is not None:
                    i, j = k[q][0] * 100, k[q][1] * 100
                    Z[i:i + 100, j:j + 100], da[q] = a, True
            Z.flush()
            np.save(stand, da)
            print(f"Gelände: {da.sum()} von {len(k)} Kacheln, {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- 4. Karte
def _gelaende50(ordner):
    """50-m-Gelände der ganzen Schweiz; wo swissALTI3D fehlt (Ausland, Tiefland), GLO-30."""
    z, g = np.load(ordner / "gelaende_10m.npy", mmap_mode="r"), np.nan_to_num(np.load(ordner / "dem50.npy"), nan=500.0).astype(np.float32)
    f = np.concatenate([M.block(np.array(z[i:i + 1000]), 5) for i in range(0, z.shape[0], 1000)])
    return np.where(np.isfinite(f), f, g), np.isfinite(f)


def _fenster(ordner, z50, breit, i, j):
    """Formwerte des Kerns (KERN x KERN km) mit Ecke bei Kilometer (i, j) von oben links."""
    from scipy.ndimage import zoom
    r, n = int(M.RAND / 50), KERN * 20
    ii, jj = (np.clip(np.arange(a * 20 - r, a * 20 + n + r), 0, m - 1) for a, m in zip((i, j), z50.shape))
    grob = z50[np.ix_(ii, jj)]
    a, b = np.arange(i * 100 - 5 * r, i * 100 + 5 * (n + r)), np.arange(j * 100 - 5 * r, j * 100 + 5 * (n + r))
    z = np.load(ordner / "gelaende_10m.npy", mmap_mode="r")
    fein = np.full((len(a), len(b)), np.nan, np.float32)
    ia, ib = (a >= 0) & (a < z.shape[0]), (b >= 0) & (b < z.shape[1])
    fein[np.ix_(ia, ib)] = z[a[ia][0]:a[ia][-1] + 1, b[ib][0]:b[ib][-1] + 1]
    fein = np.where(np.isfinite(fein), fein, zoom(grob, 5, order=1, mode="nearest", grid_mode=True))
    X = M.formwerte(fein, {k: v[np.ix_(ii, jj)] for k, v in breit.items()})
    return {k: v[r:-r, r:-r] for k, v in X.items()}


def _lerndaten(ordner, z50, breit):
    t = np.load(ZIEL)
    x0, y1, n = (int(v) for v in t["region"])
    i, j, k = int((G.Y1 - y1) / 1000), int((x0 - G.X0) / 1000), n // 20
    teile = [[_fenster(ordner, z50, breit, i + a, j + b) for b in range(0, k, KERN)] for a in range(0, k, KERN)]
    X = {f: np.block([[v[f] for v in z] for z in teile])[:n, :n] for f in teile[0][0]}
    y = t["ziel"].astype(float)
    g = np.isfinite(y)
    b = np.arange(n) // 40
    return np.stack([v[g] for v in X.values()], 1), y[g], (b[:, None] * 100 + b[None])[g] * 7919 % 101 % 5, g


def pruefen(ordner, X, y, falte):
    p = np.zeros(len(y))
    for q in range(5):
        p[falte == q] = M.modell().fit(X[falte != q], y[falte != q]).predict(X[falte == q])
    print(f"In ausgelassenen 2-km-Blöcken: {1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum():.1%} des Musters erklärt, "
          f"r {np.corrcoef(y, p)[0, 1]:.2f}, gemessen je vorhergesagt {(y * p).sum() / (p * p).sum():.2f}", flush=True)
    return p


def karte(ordner, nur_pruefen=False):
    t0 = time.time()
    z50, _ = _gelaende50(ordner)
    breit = M.wellen(z50, 50.0, M.BAENDER_50, rand=5000.0)
    X, y, falte, _ = _lerndaten(ordner, z50, breit)
    pruefen(ordner, X, y, falte)
    if nur_pruefen:
        return
    m, aus = M.modell().fit(X, y), np.full(z50.shape, np.nan, np.float32)
    kacheln = json.loads((ordner / "gelaende.json").read_text())
    da = np.zeros((230, 360), bool)
    da[tuple(np.array([k[:2] for k in kacheln]).T)] = True
    for i in range(0, 230, KERN):
        for j in range(0, 360, KERN):
            if not da[i:i + KERN, j:j + KERN].any():
                continue
            f = _fenster(ordner, z50, breit, i, j)
            a = aus[i * 20:(i + KERN) * 20, j * 20:(j + KERN) * 20]
            ok = (z50[i * 20:(i + KERN) * 20, j * 20:(j + KERN) * 20] >= MIND_KARTE) & np.kron(da[i:i + KERN, j:j + KERN], np.ones((20, 20), bool))
            if ok.any():
                a[ok] = m.predict(np.stack([v[:a.shape[0], :a.shape[1]][ok] for v in f.values()], 1))
        print(f"Karte: Zeile {i} km, {time.time() - t0:.0f} s", flush=True)
    np.save(ordner / "fang.npy", aus)
    M.schreiben(aus)
    print(f"{M.KARTE.name}: {np.isfinite(aus).sum() / 1e6:.1f} Mio. Zellen, {M.KARTE.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ordner", type=Path, required=True)
    p.add_argument("schritte", nargs="+", choices=["hoehen", "ziel", "gelaende", "karte", "pruefen"])
    a = p.parse_args()
    a.ordner.mkdir(parents=True, exist_ok=True)
    for s in a.schritte:
        {"hoehen": hoehen, "ziel": ziel, "gelaende": gelaende, "karte": karte, "pruefen": lambda o: karte(o, True)}[s](a.ordner)
