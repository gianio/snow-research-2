#!/usr/bin/env python3
"""Öffentliche Messdaten und Gelände für die Wind-Engine laden.

  dem50()        Copernicus GLO-30 (AWS Open Data) als 50-m-Raster in LV95, Schweiz + 5 km
  laden_imis()   SLF/IMIS, Halbstundenwerte -> Stunden (Mittel; Stunde HH = Werte, die um HH:30 und HH+1:00 enden)
  laden_smn()    SwissMetNet ab 900 m (OGD), Stundenwerte; Zeitstempel ist das Ende der Stunde
  stationen()    beides als Tabelle + Felder (Station, Stunde), dazu Lage, Exposition je Achse, Freiheit

  python hindcast/wind/daten.py --ordner wind_daten --ab 2020-10-01 --bis 2026-12-31
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feld  # noqa: E402
import gelaende as G  # noqa: E402

NX, NY = 7200, 4600
IMIS = "https://measurement-data.slf.ch/imis"
SMN = "https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn"
IMIS_Q = {"vw": "VW_30MIN_MEAN", "dw": "DW_30MIN_MEAN", "hs": "HS", "ta": "TA_30MIN_MEAN"}
SMN_Q = {"vw": "fkl010h0", "dw": "dkl010h0", "ta": "tre200h0", "hs": "htoauths"}
QS = ("vw", "dw", "hs", "ta")
BYTES_JE_JAHR = 2_000_000                          # IMIS-Datei: so viel braucht ein Jahr Halbstundenwerte höchstens


def _hole(url, von_hinten=None, versuche=5, zeit=180):
    import requests
    for k in range(versuche):
        try:
            r = requests.get(url, headers={"Range": f"bytes={von_hinten}"} if von_hinten else {}, timeout=zeit)
            if r.status_code in (200, 206):
                return r.content
            if r.status_code == 416:
                von_hinten = None
                continue
            if r.status_code == 404:
                return None
        except Exception:                          # noqa: BLE001  (Netz: nochmals)
            pass
        time.sleep(3 * (k + 1))
    return None


def dem50(pfad):
    """50-m-Raster als Flächenmittel; Zeile 0 = Norden. Wird unter pfad (npy) abgelegt."""
    if os.path.exists(pfad):
        return np.load(pfad)
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject
    Z = np.full((NY, NX), np.nan, np.float32)
    T = from_origin(G.X0, G.Y1, G.RES, G.RES)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES", GDAL_HTTP_MAX_RETRY="4",
                      GDAL_HTTP_RETRY_DELAY="2"):
        for la in (45, 46, 47):
            for lo in range(5, 11):
                n = f"Copernicus_DSM_COG_10_N{la:02d}_00_E{lo:03d}_00_DEM"
                with rasterio.open(f"/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif") as s:
                    d = np.full_like(Z, np.nan)
                    reproject(s.read(1).astype(np.float32), d, src_transform=s.transform, src_crs=s.crs, dst_transform=T,
                              dst_crs="EPSG:2056", resampling=Resampling.average, dst_nodata=np.nan)
                m = np.isnan(Z) & np.isfinite(d)
                Z[m] = d[m]
    np.save(pfad, Z)
    return Z


def _mittel(k, v, n):
    m = np.isfinite(v)
    s, c = np.bincount(k[m], v[m], n), np.bincount(k[m], minlength=n)
    return np.where(c > 0, s / np.maximum(c, 1), np.nan).astype(np.float32)


def laden_imis(code, t0, n):
    url = f"{IMIS}/data/by_station/{code}.csv"
    jahre = (pd.Timestamp.now(tz="UTC").tz_localize(None) - t0) / pd.Timedelta(days=365)
    kopf, b = _hole(url, "0-1500"), _hole(url, f"-{int((jahre + 0.3) * BYTES_JE_JAHR)}")
    if not kopf or not b:
        return None
    namen = kopf.decode("utf-8", "replace").splitlines()[0].split(",")
    b = b[b.find(b"\n") + 1:]
    d = pd.read_csv(io.BytesIO(b), names=namen, header=None, low_memory=False, on_bad_lines="skip",
                    usecols=["measure_date"] + [c for c in IMIS_Q.values() if c in namen])
    t = pd.to_datetime(d["measure_date"], utc=True, errors="coerce").dt.tz_localize(None)
    k = ((t - pd.Timedelta(minutes=1) - t0) // pd.Timedelta(hours=1)).to_numpy()
    g = np.isfinite(k) & (k >= 0) & (k < n)
    k = k[g].astype(int)
    A = {}
    for q, c in IMIS_Q.items():
        v = pd.to_numeric(d[c], errors="coerce").to_numpy(float)[g] if c in d else np.full(len(k), np.nan)
        if q == "dw":
            r = np.radians(v)
            A[q] = (np.degrees(np.arctan2(_mittel(k, np.sin(r), n), _mittel(k, np.cos(r), n))) % 360).astype(np.float32)
        else:
            A[q] = _mittel(k, v, n)
    return A


def laden_smn(code, t0, n):
    A = {q: np.full(n, np.nan, np.float32) for q in SMN_Q}
    for art in ("historical_2010-2019", "historical_2020-2029", "recent", "now"):
        if art.endswith("2019") and t0.year >= 2020:
            continue
        b = _hole(f"{SMN}/{code.lower()}/ogd-smn_{code.lower()}_h_{art}.csv")
        if b is None:
            continue
        d = pd.read_csv(io.BytesIO(b), sep=";", low_memory=False)
        t = pd.to_datetime(d["reference_timestamp"], format="%d.%m.%Y %H:%M", errors="coerce")
        k = ((t - t0) / pd.Timedelta(hours=1) - 1).to_numpy()
        ok = (k >= 0) & (k < n)
        for q, c in SMN_Q.items():
            if c in d:
                v = pd.to_numeric(d[c], errors="coerce").to_numpy(float)[ok]
                f = np.isfinite(v)
                A[q][k[ok][f].astype(int)] = v[f]
    return A


def _eine(a):
    netz, code, t0, n, pfad = a
    if not os.path.exists(pfad):
        A = (laden_imis if netz == "IMIS" else laden_smn)(code, t0, n)
        if A is None:
            return code
        np.savez_compressed(pfad, **{q: v.astype(np.float16) for q, v in A.items()})
    return None


def stationen(ordner, ab, bis, prozesse=4, nur=None):
    """(Tabelle, {q: (Station, Stunde)}, Beginn). Lädt fehlende Stationen nach ordner/<Netz>_<Code>.npz."""
    ordner = Path(ordner)
    ordner.mkdir(parents=True, exist_ok=True)
    t0 = pd.Timestamp(ab)
    n = int((pd.Timestamp(bis) - t0) / pd.Timedelta(hours=1))
    liste = [("IMIS", r["station_code"], float(r["lat"]), float(r["lon"]), float(r["elevation"]), r["station_type"])
             for r in csv.DictReader(io.StringIO(_hole(f"{IMIS}/stations.csv").decode()))]
    m = pd.read_csv(io.BytesIO(_hole(f"{SMN}/ogd-smn_meta_stations.csv")), sep=";", encoding="latin-1")
    m = m[m["station_height_masl"] >= 900]
    liste += [("SMN", a.strip(), la, lo, z, "SMN") for a, la, lo, z in zip(
        m["station_abbr"], m["station_coordinates_wgs84_lat"], m["station_coordinates_wgs84_lon"], m["station_height_masl"])]
    s = pd.DataFrame(liste, columns=["netz", "code", "lat", "lon", "z", "typ"])
    if nur is not None:
        s = s[s.code.isin(nur)].reset_index(drop=True)
    s["pfad"] = [str(ordner / f"{a}_{c}.npz") for a, c in zip(s.netz, s.code)]
    with ProcessPoolExecutor(prozesse) as ex:
        fehlt = [c for c in ex.map(_eine, [(a, c, t0, n, p) for a, c, p in zip(s.netz, s.code, s.pfad)]) if c]
    if fehlt:
        print(f"ohne Daten: {len(fehlt)} Stationen", flush=True)
    s = s[[os.path.exists(p) for p in s.pfad]].reset_index(drop=True)
    D = {q: np.full((len(s), n), np.nan, np.float32) for q in QS}
    for i, p in enumerate(s.pfad):
        z = np.load(p)
        for q in QS:
            if q in z:
                D[q][i] = z[q]
    return s.drop(columns="pfad"), D, t0


def lage(s, Z, S):
    """Stationen im Gelände: LV95, Exposition je Achse, mittlerer Schutz, «frei» (steht im Wind, ab 1500 m)."""
    s = s.copy()
    s["e"], s["n"] = G.punkte_lv95(s.lon, s.lat)
    A = np.stack([G.bilinear(S[i], s.e, s.n) for i in range(4)], 1)
    s["E"] = A.mean(1)
    s["sx"] = G.sx_punkte(Z, s.e, s.n, z0=np.where(np.isfinite(s.z), s.z, np.nan), laengen=(300,))[300].mean(1)
    s["frei"] = (s.sx < -2) & (s.z > 1500) & np.isfinite(s.E)
    s["schneefeld"] = s.typ.eq("SNOW_FLAT") & (s.z > 1500)
    return s, A


def neuschnee(hs):
    """cm Neuschnee je Stunde aus der gemessenen Schneehöhe: geglättet, nur echte Zunahmen (24 h mindestens 3 cm)."""
    H = pd.DataFrame(hs.T).rolling(5, center=True, min_periods=2).median().to_numpy().T.copy()
    H[(H < 0) | (H > 700)] = np.nan
    n, t = H.shape
    leer = np.full((n, 24), np.nan)
    g24 = H - np.concatenate([leer, H[:, :-24]], 1)
    um = np.concatenate([H[:, 12:], leer[:, :12]], 1) - np.concatenate([leer[:, :12], H[:, :-12]], 1)
    d = np.diff(H, axis=1, prepend=H[:, :1])
    lauf = np.fmax(g24, um)
    return np.where(np.isfinite(H), np.where((d > 0) & (np.nan_to_num(lauf) >= 3) & (np.abs(d) < 25), d, 0.0), np.nan)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ordner", required=True)
    p.add_argument("--ab", required=True)
    p.add_argument("--bis", required=True)
    a = p.parse_args()
    t = time.time()
    s, D, _ = stationen(a.ordner, a.ab, a.bis)
    print(len(s), "Stationen, mit Wind", int((np.isfinite(D["vw"]).mean(1) > 0.2).sum()), f"{time.time() - t:.0f} s")
    Z = dem50(Path(a.ordner) / "dem50.npy")
    S = feld.stroemung(np.nan_to_num(Z, nan=500.0))
    np.save(Path(a.ordner) / "exposition.npy", S.astype(np.float16))
    print("Gelände", Z.shape, f"{time.time() - t:.0f} s")
