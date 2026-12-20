"""Daten für das Pixel-Modell: MeteoSwiss-Satellit (stündlich) und IMIS-Stationen (stündlich)."""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

UTC = timezone.utc
EPOCH = datetime(2000, 1, 1, tzinfo=UTC)
SAT = ("https://data.geo.admin.ch/ch.meteoschweiz.ogd-satellite-derived-grid/archive-ch/"
       "ogd-satellite-derived-grid-archive.msg.{p}.h_ch02.lonlat_{a}_{b}.nc")
SAT_VAR = {"sisdni-no-horizon": "SISDNI-No-Horizon", "sisdif-no-horizon": "SISDIF-No-Horizon", "sdl": "SDL",
           "lst-pmw": "LST-PMW"}
IMIS_META = "https://measurement-data.slf.ch/imis/stations.csv"
IMIS_DATA = "https://measurement-data.slf.ch/imis/data/by_station/{c}.csv"
COLS = {"ta": "TA_30MIN_MEAN", "rh": "RH_30MIN_MEAN", "vw": "VW_30MIN_MEAN", "dw": "DW_30MIN_MEAN",
        "tss": "TSS_30MIN_MEAN", "hs": "HS", "rswr": "RSWR_30MIN_MEAN"}


def _get(url, headers=None, tries=4, timeout=300):
    import requests
    for k in range(tries):
        try:
            r = requests.get(url, headers=headers or {}, timeout=timeout)
            if r.status_code in (200, 206):
                return r
            if r.status_code == 404:
                return None
        except Exception:                              # noqa: BLE001
            pass
        time.sleep(5 * (k + 1))
    return None


def hstunde(t: datetime) -> int:
    return int((t - EPOCH).total_seconds() // 3600)


# ------------------------------------------------------------------ Satellit
class Satellit:
    """Monatsdateien (stündlich, ~0.02°) laden und für ein Gebiet ausschneiden."""

    def __init__(self, cache: Path, lat_lim, lon_lim):
        self.cache = cache
        self.cache.mkdir(parents=True, exist_ok=True)
        self.lat_lim, self.lon_lim = lat_lim, lon_lim
        self.monat = {}

    def _datei(self, p, y, m):
        a = datetime(y, m, 1)
        b = (a + timedelta(days=32)).replace(day=1) - timedelta(hours=1)
        f = self.cache / f"{p}_{y}{m:02d}.npz"
        if f.exists():
            return dict(np.load(f))
        url = SAT.format(p=p, a=a.strftime("%Y%m%d%H%M%S"), b=b.strftime("%Y%m%d%H%M%S"))
        r = _get(url)
        if r is None:
            return None
        import h5py
        tmp = self.cache / f"_{p}_{y}{m:02d}.nc"
        tmp.write_bytes(r.content)
        with h5py.File(tmp, "r") as h:
            lat, lon = h["lat"][:], h["lon"][:]
            ia = np.nonzero((lat >= self.lat_lim[0] - 0.05) & (lat <= self.lat_lim[1] + 0.05))[0]
            io = np.nonzero((lon >= self.lon_lim[0] - 0.05) & (lon <= self.lon_lim[1] + 0.05))[0]
            v = h[SAT_VAR[p]][:, ia.min():ia.max() + 1, io.min():io.max() + 1].astype(np.float32)
            tm = h["time"][:]
            units = h["time"].attrs.get("units", b"").decode() if isinstance(h["time"].attrs.get("units", b""), bytes) \
                else str(h["time"].attrs.get("units", ""))
        tmp.unlink()
        t0 = datetime.strptime(units.split("since")[1].strip()[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
        scale = 3600.0 if units.startswith("hour") else (86400.0 if units.startswith("day") else 1.0)
        # Stempel = Beginn der Stunde (Mittel über die folgende Stunde) -> wie die Stationen: Stundenende
        hrs = np.array([hstunde(t0 + timedelta(seconds=float(x) * scale)) + 1 for x in tm])
        v[(v < -1e3) | (v > 1e5)] = np.nan
        d = {"lat": lat[ia.min():ia.max() + 1], "lon": lon[io.min():io.max() + 1], "h": hrs, "v": v}
        np.savez_compressed(f, **d)
        return d

    def feld(self, p, h, lat, lon):
        """Wert zur Stunde h (Stunden seit 2000) an Pixeln lat/lon (bilinear); NaN, wenn nicht vorhanden."""
        t = EPOCH + timedelta(hours=int(h))
        key = (p, t.year, t.month)
        if key not in self.monat:
            self.monat[key] = self._datei(p, t.year, t.month)
        d = self.monat[key]
        if d is None:
            return np.full(lat.shape, np.nan, np.float32)
        k = np.nonzero(d["h"] == h)[0]
        if not len(k):
            return np.full(lat.shape, np.nan, np.float32)
        g = d["v"][k[0]]
        la, lo = d["lat"], d["lon"]
        flip = la[0] > la[-1]
        if flip:
            la, g = la[::-1], g[::-1]
        fi = np.interp(lat, la, np.arange(len(la)))
        fj = np.interp(lon, lo, np.arange(len(lo)))
        i0, j0 = np.floor(fi).astype(int), np.floor(fj).astype(int)
        i1, j1 = np.minimum(i0 + 1, len(la) - 1), np.minimum(j0 + 1, len(lo) - 1)
        wi, wj = fi - i0, fj - j0
        return ((1 - wi) * (1 - wj) * g[i0, j0] + (1 - wi) * wj * g[i0, j1] + wi * (1 - wj) * g[i1, j0]
                + wi * wj * g[i1, j1]).astype(np.float32)


# ------------------------------------------------------------------ IMIS
def imis_stationen(bounds_lv95, buffer_m=15000):
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, 2056, always_xy=True)
    r = _get(IMIS_META)
    out = []
    e0, n0, e1, n1 = bounds_lv95
    import csv
    for p in list(csv.reader(r.content.decode("utf-8", "replace").splitlines()))[1:]:
        if len(p) < 8:
            continue
        E, N = tr.transform(float(p[4]), float(p[5]))
        if e0 - buffer_m <= E <= e1 + buffer_m and n0 - buffer_m <= N <= n1 + buffer_m:
            out.append({"code": p[1], "name": p[2], "lon": float(p[4]), "lat": float(p[5]), "E": E, "N": N,
                        "elev": float(p[6]), "typ": p[7]})
    return out


def imis_reihen(sts, t0: datetime, t1: datetime, cache: Path, log=print, tail=30_000_000):
    """{code: {var: Array je Stunde}} für [t0, t1)."""
    cache.mkdir(parents=True, exist_ok=True)
    h0, n = hstunde(t0), int((t1 - t0).total_seconds() // 3600)
    out = {}
    for s in sts:
        f = cache / f"p_{s['code']}_{h0}_{n}.npz"
        if f.exists():
            out[s["code"]] = dict(np.load(f))
            continue
        url = IMIS_DATA.format(c=s["code"])
        hd = _get(url, headers={"Range": "bytes=0-800"})
        r = _get(url, headers={"Range": f"bytes=-{tail}"})
        if hd is None or r is None:
            continue
        head = hd.content.decode("utf-8", "replace").splitlines()[0].split(",")
        ix = {k: head.index(c) for k, c in COLS.items() if c in head}
        it = head.index("measure_date")
        arr = {k: np.full(n, np.nan, np.float32) for k in COLS}
        for line in r.content.decode("utf-8", "replace").splitlines():
            p = line.split(",")
            if len(p) != len(head) or len(p[it]) < 16 or p[it][14:16] != "00":
                continue
            try:
                t = datetime.strptime(p[it][:16], "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
            except ValueError:
                continue
            i = hstunde(t) - h0
            if 0 <= i < n:
                for k, j in ix.items():
                    if p[j] not in ("", "NaN"):
                        try:
                            arr[k][i] = float(p[j])
                        except ValueError:
                            pass
        np.savez_compressed(f, **arr)
        out[s["code"]] = arr
    log(f"  IMIS: {len(out)} Stationen im Gebiet (+ Rand)")
    return out, h0
