#!/usr/bin/env python3
"""Gelände an jedem SLF-Profil aus dem Copernicus-DEM GLO-30 (30 m, AWS Open Data).

Für die Tests der Gelände-Vorschläge ohne Alpine3D. Pro Profil:
  hor      Horizont-Höhenwinkel (Grad) in 36 Richtungen (0 = Nord, im Uhrzeigersinn), bis 15 km,
           mit Erdkrümmung -> Schatten per MeteoIO-Filter SHADE im SNOWPACK-Lauf
  svf      Himmelsanteil (Mittel cos² des Horizontwinkels)
  sx100,
  sx300    Winstral-Sx (Grad) je Anströmrichtung (woher der Wind kommt, 36 Richtungen): grösster
           Höhenwinkel zum Gelände im Luv bis 100 bzw. 300 m, über ±10° gemittelt.
           > 0: geschützt (Lee, Ablagerung), < 0: frei angeströmt (Grat, Abtrag)
  curv     Krümmung nach Liston (2007), Längenskala 150 m, in m/m (> 0 konvex = Kuppe/Grat)
  slope,
  aspect   Neigung und Exposition aus dem DEM (90-m-Fenster)
  z        DEM-Höhe am Punkt
  sun      am Profiltag, klarer Himmel: Anteil der direkten Sonne auf der Horizontalen, den das
           Gelände wegnimmt (blocked), Stunden Schatten vor und nach Mittag (am_h, pm_h)

  python hindcast/terrain_points.py --profiles "data/profiles_*.jsonl" --out data/terrain_points.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from datetime import datetime, timedelta

import numpy as np

BASE = "https://copernicus-dem-30m.s3.amazonaws.com"
N_AZ = 36
R_EARTH = 6371000.0
ARCSEC_M = 30.87                 # Meter pro Bogensekunde Breite


def tile_url(lat, lon):
    ns, ew = ("N" if lat >= 0 else "S"), ("E" if lon >= 0 else "W")
    name = f"Copernicus_DSM_COG_10_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00_DEM"
    return f"/vsicurl/{BASE}/{name}/{name}.tif"


class Mosaic:
    """Kacheln (1°x1°, 3600x3600, Pixelmitte bei ganzen Bogensekunden) als ein int16-Feld."""

    def __init__(self, lat0, lat1, lon0, lon1):
        import rasterio
        self.lat0, self.lat1, self.lon0, self.lon1 = lat0, lat1, lon0, lon1   # ganze Grad, [lat0, lat1)
        ny, nx = (lat1 - lat0) * 3600, (lon1 - lon0) * 3600
        self.z = np.full((ny, nx), -32768, np.int16)
        for la in range(lat0, lat1):
            for lo in range(lon0, lon1):
                try:
                    with rasterio.open(tile_url(la, lo)) as src:
                        a = src.read(1)
                except Exception as e:                    # z. B. keine Kachel (Meer)
                    print(f"  Kachel {la} {lo}: {type(e).__name__}: {e}", flush=True)
                    continue
                if a.shape != (3600, 3600):
                    raise SystemExit(f"Kachel {la} {lo}: unerwartete Grösse {a.shape}")
                r0 = (lat1 - 1 - la) * 3600              # Zeile 0 = Norden
                c0 = (lo - lon0) * 3600
                self.z[r0:r0 + 3600, c0:c0 + 3600] = np.round(a).astype(np.int16)
                print(f"  Kachel N{la} E{lo:03d} gelesen", flush=True)

    def rc(self, lat, lon):
        """(Zeile, Spalte) als Gleitkomma; Pixel i hat Mitte lat1 - (i+0.5)/3600."""
        return (self.lat1 - lat) * 3600 - 0.5, (lon - self.lon0) * 3600 - 0.5

    def at(self, r, c):
        """Höhe am nächsten Pixel (r, c dürfen Felder sein); None/NaN ausserhalb oder ohne Wert."""
        ri, ci = np.rint(r).astype(int), np.rint(c).astype(int)
        ok = (ri >= 0) & (ri < self.z.shape[0]) & (ci >= 0) & (ci < self.z.shape[1])
        out = np.full(np.shape(ri), np.nan)
        v = self.z[np.where(ok, ri, 0), np.where(ok, ci, 0)].astype(float)
        out[ok] = v[ok]
        out[out <= -1000] = np.nan
        return out

    def bilinear(self, r, c):
        r0, c0 = int(math.floor(r)), int(math.floor(c))
        fr, fc = r - r0, c - c0
        q = self.z[r0:r0 + 2, c0:c0 + 2].astype(float)
        return float(q[0, 0] * (1 - fr) * (1 - fc) + q[0, 1] * (1 - fr) * fc + q[1, 0] * fr * (1 - fc) + q[1, 1] * fr * fc)


def ray(M, r0, c0, lat, az_deg, dists):
    """Höhen entlang eines Strahls in Richtung az (Grad, 0 = Nord) in den Abständen dists (m)."""
    az = math.radians(az_deg)
    dy, dx = ARCSEC_M, ARCSEC_M * math.cos(math.radians(lat))
    rr = r0 - dists * math.cos(az) / dy
    cc = c0 + dists * math.sin(az) / dx
    return M.at(rr, cc)


DIST_HOR = np.concatenate([np.arange(30, 1000, 30), np.arange(1000, 5000, 90), np.arange(5000, 15001, 250)]).astype(float)
DIST_SX100 = np.arange(15, 101, 15).astype(float)
DIST_SX300 = np.arange(15, 301, 15).astype(float)


def horizon(M, r0, c0, lat, z0):
    out = []
    for k in range(N_AZ):
        z = ray(M, r0, c0, lat, k * 360 / N_AZ, DIST_HOR)
        dz = z - z0 - DIST_HOR ** 2 / (2 * R_EARTH)
        a = np.degrees(np.arctan2(dz, DIST_HOR))
        out.append(round(float(np.nanmax(a)) if np.isfinite(a).any() else 0.0, 2))
    return out


def sx(M, r0, c0, lat, z0, dists):
    raw = []
    for k in range(N_AZ):
        z = ray(M, r0, c0, lat, k * 360 / N_AZ, dists)
        a = np.degrees(np.arctan2(z - z0, dists))
        raw.append(float(np.nanmax(a)) if np.isfinite(a).any() else 0.0)
    raw = np.array(raw)
    return [round(float((raw[(k - 1) % N_AZ] + raw[k] + raw[(k + 1) % N_AZ]) / 3), 2) for k in range(N_AZ)]


def curvature(M, r0, c0, lat, z0, eta=150.0):
    """Liston et al. (2007), Gl. 13, ohne die Normierung auf das Gebiet (macht die Auswertung)."""
    def zat(az, d):
        return float(ray(M, r0, c0, lat, az, np.array([d]))[0])
    t = 0.0
    for a1, a2, d in ((270, 90, eta), (180, 0, eta), (225, 45, eta * math.sqrt(2)), (315, 135, eta * math.sqrt(2))):
        t += (z0 - 0.5 * (zat(a1, d) + zat(a2, d))) / (2 * d)
    return round(t / 4, 4)


def slope_aspect(M, r0, c0, lat, h=90.0):
    zn, zs = (float(ray(M, r0, c0, lat, a, np.array([h]))[0]) for a in (0, 180))
    ze, zw = (float(ray(M, r0, c0, lat, a, np.array([h]))[0]) for a in (90, 270))
    gx, gy = (ze - zw) / (2 * h), (zn - zs) / (2 * h)               # Anstieg nach Ost / Nord
    sl = math.degrees(math.atan(math.hypot(gx, gy)))
    asp = (math.degrees(math.atan2(-gx, -gy)) + 360) % 360          # Richtung des Gefälles
    return round(sl, 1), round(asp, 0)


def sun_positions(day, lat, lon, step_min=10):
    """[(Stunde UTC, Höhe°, Azimut°)] für einen Tag (NOAA-Näherung)."""
    out = []
    for m in range(0, 24 * 60, step_min):
        t = datetime(day.year, day.month, day.day) + timedelta(minutes=m)
        g = 2 * math.pi / 365 * (t.timetuple().tm_yday - 1 + (t.hour - 12) / 24)
        decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
                + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
        eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g)
                        - 0.040849 * math.sin(2 * g))
        tst = m + eqt + 4 * lon
        ha = math.radians(tst / 4 - 180)
        la = math.radians(lat)
        cz = math.sin(la) * math.sin(decl) + math.cos(la) * math.cos(decl) * math.cos(ha)
        el = math.degrees(math.asin(max(-1, min(1, cz))))
        az = math.degrees(math.atan2(math.sin(ha), math.cos(ha) * math.sin(la) - math.tan(decl) * math.cos(la))) + 180
        out.append((m / 60, el, az % 360))
    return out


def sun_block(hor, day, lat, lon):
    """Anteil der direkten Sonne (klar, horizontal, ~sin(Höhe)) hinter dem Gelände; Schattenstunden vor/nach Mittag."""
    hz = np.array(hor + [hor[0]])
    azs = np.arange(0, 361, 360 / N_AZ)
    tot = blk = am = pm = 0.0
    pos = sun_positions(day, lat, lon)
    noon = sorted(pos, key=lambda x: -x[1])[0][0]
    for h, el, az in pos:
        if el <= 0:
            continue
        w = math.sin(math.radians(el))
        tot += w
        if el < float(np.interp(az, azs, hz)):
            blk += w
            if h < noon:
                am += 1 / 6
            else:
                pm += 1 / 6
    return {"blocked": round(blk / tot, 3) if tot else None, "am_h": round(am, 2), "pm_h": round(pm, 2)}


def main(a):
    profs = []
    for f in sorted(glob.glob(a.profiles)):
        for line in open(f, encoding="utf-8"):
            p = json.loads(line)
            # nur Schweiz und Rand (vertauschte oder falsche Koordinaten fallen weg)
            if p.get("lat") is not None and p.get("t") and 45.6 <= p["lat"] <= 48.0 and 5.8 <= p["lon"] <= 10.7:
                profs.append(p)
    if a.limit:
        profs = profs[:a.limit]
    lats, lons = [p["lat"] for p in profs], [p["lon"] for p in profs]
    pad = 0.2
    lat0, lat1 = int(math.floor(min(lats) - pad)), int(math.floor(max(lats) + pad)) + 1
    lon0, lon1 = int(math.floor(min(lons) - pad)), int(math.floor(max(lons) + pad)) + 1
    print(f"{len(profs)} Profile, DEM N{lat0}-{lat1} E{lon0}-{lon1}", flush=True)
    M = Mosaic(lat0, lat1, lon0, lon1)
    out, bad = {}, 0
    for i, p in enumerate(profs):
        r0, c0 = M.rc(p["lat"], p["lon"])
        try:
            z0 = M.bilinear(r0, c0)
            if not np.isfinite(z0) or z0 < -100:
                raise ValueError("keine Höhe")
            hor = horizon(M, r0, c0, p["lat"], z0)
            sl, asp = slope_aspect(M, r0, c0, p["lat"])
            day = datetime.fromisoformat(p["t"]).date()
            out[p["id"]] = {"z": round(z0, 1), "hor": hor,
                            "svf": round(float(np.mean(np.cos(np.radians(np.maximum(hor, 0))) ** 2)), 3),
                            "sx100": sx(M, r0, c0, p["lat"], z0, DIST_SX100),
                            "sx300": sx(M, r0, c0, p["lat"], z0, DIST_SX300),
                            "curv": curvature(M, r0, c0, p["lat"], z0), "slope": sl, "aspect": asp,
                            "sun": sun_block(hor, day, p["lat"], p["lon"])}
        except Exception as e:
            bad += 1
            if bad <= 5:
                print(f"  {p['id']}: {type(e).__name__}: {e}", flush=True)
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(profs)}", flush=True)
    with open(a.out, "w") as fo:
        json.dump(out, fo)
    zs = [(o["z"], p.get("elev")) for p in profs if (o := out.get(p["id"])) and p.get("elev")]
    dz = [abs(z - e) for z, e in zs]
    print(f"-> {a.out}: {len(out)} Profile, ohne Wert {bad}; |DEM - Profilhöhe| Median "
          f"{np.median(dz):.0f} m, > 100 m bei {np.mean(np.array(dz) > 100):.0%}" if dz else "", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    main(ap.parse_args())
