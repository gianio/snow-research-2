"""Wetter-Zeitreihen je Ziel für das Wetter-Netz (Vergleich: rohes Wetter + Netz gegen Physik).

Quelle: ERA5-Land / ERA5 über das Open-Meteo-Archiv (gleiche Quelle für alle Winter). Abgefragt wird ein FESTES
20-km-Raster über der ganzen Schweiz (alle Zellen, nicht nur die mit Meldungen): nach aussen geht nie, wo
Beobachter waren.

Je Ziel (Meldung × Exposition) zur Meldestunde t:
    stündlich   die 72 h bis t:   T, rF, Niederschlag, Schneefall, Wind, Wind-Richtung (sin, cos), Kurzwelle, Bewölkung
    täglich     die 30 Tage bis t: Tmax, Tmin, Niederschlag, Schneefall, Wind max, Kurzwelle
    Saison      Schneefall seit 1.9., Tage seit Schneefall >= 5 / >= 20 cm, Grad-Stunden über 0 °C (24/72/168 h),
                Frost-Tau-Tage (7 d), Regen (72 h), Stunden seit T > 0 °C
Temperaturen auf die Höhe des Ziels umgerechnet (-6.5 K/km) erst beim Training (Höhe aus der Merkmalszeile).

Schlüssel je Ziel wie in kombi.py: (Winter, Datum, Stunde, Exposition, loc-Kennung) -> Join mit dem Speicher.
Die Datei der Zeitreihen enthält die Schlüssel und wird nur verschlüsselt abgelegt.
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

URL = "https://archive-api.open-meteo.com/v1/archive"
VARS = ["temperature_2m", "relative_humidity_2m", "precipitation", "snowfall", "wind_speed_10m",
        "wind_direction_10m", "shortwave_radiation", "cloud_cover"]
H_KAN = ["T", "RH", "P", "SF", "U", "Usin", "Ucos", "SW", "CC"]           # stündliche Kanäle
D_KAN = ["Tmax", "Tmin", "P", "SF", "Umax", "SW"]                         # tägliche Kanäle
AGG = ["sf_saison", "tage_sf5", "tage_sf20", "gh24", "gh72", "gh168", "ft7", "regen72", "h_seit_tau"]
NH, ND = 72, 30
GRID_KM = 20
BBOX = (2480000, 1070000, 2840000, 1300000)
UTC = timezone.utc


def zellen():
    """Festes Raster: {(i, j): (lat, lon)} der Zellmitten (LV95 -> WGS84)."""
    from pyproj import Transformer
    tr = Transformer.from_crs(2056, 4326, always_xy=True)
    g = GRID_KM * 1000
    out = {}
    for i in range(BBOX[0] // g, BBOX[2] // g + 1):
        for j in range(BBOX[1] // g, BBOX[3] // g + 1):
            lon, lat = tr.transform((i + 0.5) * g, (j + 0.5) * g)
            out[(i, j)] = (lat, lon)
    return out


def holen(season: int, cache: Path, log=print, pause_s=2.5, budget_min=270.0):
    """Stündliche Reihen aller Rasterzellen für einen Winter (1.9. bis 30.6. oder bis vor 6 Tagen)."""
    cache.mkdir(parents=True, exist_ok=True)
    d0 = datetime(season, 9, 1).date()
    d1 = min(datetime(season + 1, 6, 30).date(), (datetime.now(UTC) - timedelta(days=6)).date())
    cells = zellen()
    n_ok = n_neu = 0
    t_start = time.time()
    for k, ((i, j), (lat, lon)) in enumerate(sorted(cells.items())):
        if (time.time() - t_start) / 60 > budget_min:
            log(f"  Zeitbudget erreicht nach {n_neu} neuen Zellen (Rest im nächsten Lauf)")
            break
        f = cache / f"{season}_{i}_{j}.json"
        laufend = d1 < datetime(season + 1, 6, 30).date()            # laufender Winter: Datei veraltet schnell
        if f.exists() and not (laufend and time.time() - f.stat().st_mtime > 2 * 86400):
            n_ok += 1
            continue
        q = urllib.parse.urlencode({"latitude": f"{lat:.4f}", "longitude": f"{lon:.4f}", "hourly": ",".join(VARS),
                                    "start_date": d0.isoformat(), "end_date": d1.isoformat(), "timezone": "UTC",
                                    "wind_speed_unit": "ms"})
        for attempt in range(6):
            try:
                with urllib.request.urlopen(f"{URL}?{q}", timeout=120) as r:
                    d = json.load(r)
                f.write_text(json.dumps({"elevation": d.get("elevation"), "hourly": d["hourly"]}))
                n_ok += 1; n_neu += 1
                break
            except urllib.error.HTTPError as e:
                body = e.read().decode(errors="replace")[:200]
                if "Daily" in body:
                    log(f"  Tageslimit erreicht nach {n_neu} neuen Zellen")
                    return n_ok, len(cells)
                time.sleep(60 if e.code == 429 else 10 * (attempt + 1))
            except Exception:                          # noqa: BLE001
                time.sleep(10 * (attempt + 1))
        time.sleep(pause_s)
        if k % 25 == 0:
            log(f"  Zellen {k + 1}/{len(cells)} (neu {n_neu})")
    return n_ok, len(cells)


def _reihe(path):
    d = json.loads(Path(path).read_text())
    h = d["hourly"]
    t = np.array([datetime.fromisoformat(x).replace(tzinfo=UTC).timestamp() / 3600 for x in h["time"]])
    def a(k):
        return np.array([np.nan if v is None else v for v in h[k]], np.float32)
    wd = np.deg2rad(a("wind_direction_10m"))
    X = np.stack([a("temperature_2m"), a("relative_humidity_2m"), a("precipitation"), a("snowfall"),
                  a("wind_speed_10m"), np.sin(wd), np.cos(wd), a("shortwave_radiation"), a("cloud_cover")], 1)
    # Lücken (selten): vorwärts füllen, Rest 0
    for c in range(X.shape[1]):
        col = X[:, c]
        m = np.isnan(col)
        if m.any() and (~m).any():
            idx = np.where(~m, np.arange(len(col)), 0)
            np.maximum.accumulate(idx, out=idx)
            col[:] = col[idx]
        col[np.isnan(col)] = 0.0
    return t, X, float(d.get("elevation") or np.nan)


def fenster(t_h, X, t_ziel):
    """(stündlich NH x 9, täglich ND x 6, Saison-Aggregate) bis t_ziel (Stunden seit 1970, UTC)."""
    e = int(np.searchsorted(t_h, t_ziel, side="right"))           # bis und mit t_ziel
    if e < NH or t_ziel > t_h[-1] + 1:                              # zu früh in der Saison / nach Datenende
        return None
    hw = X[e - NH:e]
    daily = []
    for k in range(ND):
        a, b = e - 24 * (ND - k), e - 24 * (ND - k - 1)
        if a < 0:
            daily.append([np.nan] * len(D_KAN))
            continue
        w = X[a:b]
        daily.append([w[:, 0].max(), w[:, 0].min(), w[:, 2].sum(), w[:, 3].sum(), w[:, 4].max(), w[:, 7].sum() / 1000])
    dw = np.array(daily, np.float32)
    past = X[:e]
    sf_d = np.add.reduceat(past[:, 3], np.arange(0, len(past), 24)) if len(past) else np.zeros(1)
    def tage_seit(th):
        idx = np.nonzero(sf_d[::-1] >= th)[0]
        return float(min(idx[0], 90)) if len(idx) else 90.0
    T = past[:, 0]
    tmax_d = np.maximum.reduceat(T, np.arange(0, len(T), 24))
    tmin_d = np.minimum.reduceat(T, np.arange(0, len(T), 24))
    ft = float(((tmax_d[-7:] > 0) & (tmin_d[-7:] < 0)).sum())
    pos = np.nonzero(T[::-1] > 0)[0]
    rain = np.clip(past[-72:, 2] - past[-72:, 3] / 7.0, 0, None).sum()      # Schneefall cm -> mm (~1:7)
    agg = [float(past[:, 3].sum()), tage_seit(5.0), tage_seit(20.0),
           float(np.clip(T[-24:], 0, None).sum()), float(np.clip(T[-72:], 0, None).sum()),
           float(np.clip(T[-168:], 0, None).sum()), ft, float(rain), float(min(pos[0], 720)) if len(pos) else 720.0]
    return hw.astype(np.float16), dw.astype(np.float16), np.array(agg, np.float32)


def sequenzen(season: int, cache: Path, out: Path, log=print):
    """Zeitreihen für alle SF-Ziele des Winters -> npz (Schlüssel + Arrays). Nur verschlüsselt weitergeben."""
    from pyproj import Transformer
    from . import quellen as Q
    tr = Transformer.from_crs(4326, 2056, always_xy=True)
    g = GRID_KM * 1000
    series = {}
    keys, H, D, A, Z = [], [], [], [], []
    n_skip = 0
    for z in Q.sf(season):
        E, N = tr.transform(z.lon, z.lat)
        cell = (int(E // g), int(N // g))
        if cell not in series:
            f = cache / f"{season}_{cell[0]}_{cell[1]}.json"
            series[cell] = _reihe(f) if f.exists() else None
        s = series[cell]
        if s is None:
            n_skip += 1
            continue
        t_h = z.t.timestamp() / 3600
        w = fenster(s[0], s[1], t_h)
        if w is None:
            n_skip += 1
            continue
        lid = f"{int(E // 50)}_{int(N // 50)}"
        keys.append(json.dumps([season, z.t.strftime("%Y-%m-%d"), z.t.hour, z.side,
                                hashlib.sha1(lid.encode()).hexdigest()[:10]]))
        H.append(w[0]); D.append(w[1]); A.append(w[2]); Z.append(s[2])
    np.savez_compressed(out, keys=np.array(keys), H=np.array(H), D=np.array(D), A=np.array(A),
                        Z=np.array(Z, np.float32))
    log(f"Winter {season}: {len(keys)} Ziele mit Wetter, {n_skip} ohne")
    return len(keys)


def key_von_zeile(r):
    return json.dumps([r["season"], r["date"], r["hour"], r["side"], r["loc"]])
