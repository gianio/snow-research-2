#!/usr/bin/env python3
"""B: Antrieb gegen Stationsmessungen -- stimmt, was SNOWPACK bekommt?

MeteoSchweiz SwissMetNet (Open Government Data), alle Stationen ab 1500 m, Stundenwerte:
  gre000h0 Globalstrahlung, oli000h0 langwellige Einstrahlung, tre200h0 Lufttemperatur 2 m,
  ure200h0 Feuchte, fkl010h0 Wind (Stundenmittel).
Antrieb wie in der App: Open-Meteo Historical Forecast, Modellkette meteoswiss_icon_ch1 ->
meteoswiss_icon_ch2 -> icon_d2, auf die Stationshöhe heruntergerechnet ("elevation").
Langwelle wie im Modell: ilwr_cloud (Bewölkung 100 %), ilwr_damped (Bewölkung x 0.6) und
eine Schätzung des MeteoIO-Standards (Bewölkung aus der Sonnenstrahlung, nachts fortgeschrieben).

Auswertung: Fehler je Grösse; Sonne nach Bewölkung (gemessen und laut Modell); Langwelle nach
Tag/Nacht und Bewölkung, dazu der Dämpfungsfaktor, der die Messung am besten trifft; Temperatur
nach Höhe und klaren Nächten; Wind nach Lage (Gipfel/Tal). Die Paare (Stunde, Station) gehen als
Datei an Teil C.

  python hindcast/station_check.py --seasons 2022 2023 2024 2025 --out ml
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import requests

BASE = "https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn"
HF = "https://historical-forecast-api.open-meteo.com/v1/forecast"
MODELS = ("meteoswiss_icon_ch1", "meteoswiss_icon_ch2", "icon_d2")
VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "shortwave_radiation", "cloud_cover"]
MEAS = {"tre200h0": "ta", "ure200h0": "rh", "fkl010h0": "vw", "gre000h0": "sw", "oli000h0": "lw"}
UA = {"User-Agent": "snow-research station check"}


def get(url, params=None, tries=5):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=120)
            if r.status_code == 429:
                time.sleep(60 * (k + 1))
                continue
            if r.status_code == 400:
                return r
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            print(f"  {url}: {e} (Versuch {k + 1})", file=sys.stderr)
            time.sleep(10 * (k + 1))
    return None


def stations(min_h):
    t = get(f"{BASE}/ogd-smn_meta_stations.csv").content.decode("latin1")
    out = []
    for r in csv.DictReader(io.StringIO(t), delimiter=";"):
        h = float(r["station_height_masl"] or 0)
        if h >= min_h:
            out.append({"abbr": r["station_abbr"].lower(), "name": r["station_name"], "h": h,
                        "lat": float(r["station_coordinates_wgs84_lat"]), "lon": float(r["station_coordinates_wgs84_lon"]),
                        "expo": r["station_exposition_de"]})
    return out


def measured(abbr):
    """{Zeit (naiv UTC, Beginn der Stunde laut Zeitstempel): {ta, rh, vw, sw, lw}}"""
    out = {}
    for f in (f"ogd-smn_{abbr}_h_historical_2020-2029.csv", f"ogd-smn_{abbr}_h_recent.csv"):
        r = get(f"{BASE}/{abbr}/{f}")
        if r is None or r.status_code != 200:
            continue
        for row in csv.DictReader(io.StringIO(r.content.decode("latin1")), delimiter=";"):
            t = datetime.strptime(row["reference_timestamp"], "%d.%m.%Y %H:%M")
            v = {}
            for k, n in MEAS.items():
                x = row.get(k)
                v[n] = float(x) if x not in (None, "", "-") else None
            out[t] = v
    return out


def forcing(st, start, end):
    """Stundenwerte wie in der App: feinstes Modell zuerst, Lücken aus dem nächsten."""
    h = {}
    used = defaultdict(int)
    for m in MODELS:
        p = {"latitude": f"{st['lat']:.5f}", "longitude": f"{st['lon']:.5f}", "elevation": f"{st['h']:.0f}",
             "hourly": ",".join(VARS), "wind_speed_unit": "ms", "timezone": "UTC",
             "start_date": start, "end_date": end, "models": m}
        r = get(HF, p)
        time.sleep(1.0)
        if r is None or r.status_code != 200:
            continue
        hh = r.json().get("hourly") or {}
        for i, ts in enumerate(hh.get("time") or []):
            t = datetime.fromisoformat(ts)
            row = {v: (hh.get(v) or [None] * (i + 1))[i] for v in VARS}
            if row["temperature_2m"] is None:
                continue
            if t not in h:
                h[t] = row
                used[m] += 1
            else:
                for v in VARS:
                    if h[t][v] is None and row[v] is not None:
                        h[t][v] = row[v]
    return h, dict(used)


# ---------------------------------------------------------------- Langwelle wie im Modell
def ilwr(ta_c, rh_pct, cc_frac):
    if ta_c is None or cc_frac is None:
        return None
    T = ta_c + 273.15
    rh = 0.7 if rh_pct is None else max(0.01, min(1.0, rh_pct / 100))
    e0 = rh * 0.6112 * math.exp(17.62 * ta_c / (243.12 + ta_c))
    w = 4650.0 * e0 / T
    clr = 59.38 + 113.7 * (T / 273.16) ** 6 + 96.96 * math.sqrt(w / 25.0)
    sb = 5.670374e-8 * T ** 4
    c = min(1.0, max(0.0, cc_frac))
    return ((1.0 - 0.84 * c) * (clr / sb) + 0.84 * c) * sb


def cos_zenith(lat, lon, t):
    doy = t.timetuple().tm_yday
    d = math.radians(23.44) * math.sin(2 * math.pi * (284 + doy) / 365)
    hr = t.hour + t.minute / 60 - 0.5 + lon / 15          # Stundenmitte, Sonnenzeit grob
    h = math.radians(15 * (hr - 12))
    la = math.radians(lat)
    return math.sin(la) * math.sin(d) + math.cos(la) * math.cos(d) * math.cos(h)


def clear_sw(lat, lon, t):
    cz = cos_zenith(lat, lon, t)
    return 1098 * cz * math.exp(-0.057 / cz) if cz > 0.05 else 0.0


def meteoio_like_cloud(sw_series, cs_series):
    """Bewölkung aus der Sonnenstrahlung (1 − Strahlung/klar), nachts letzter Tageswert fortgeschrieben."""
    out, last = [], 0.5
    for sw, cs in zip(sw_series, cs_series):
        if cs > 50 and sw is not None:
            last = min(1.0, max(0.0, 1 - sw / cs))
        out.append(last)
    return out


# ---------------------------------------------------------------- Auswertung
def stat(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    k = ~(np.isnan(a) | np.isnan(b))
    if k.sum() < 10:
        return None
    d = a[k] - b[k]
    r = np.corrcoef(a[k], b[k])[0, 1] if a[k].std() > 0 and b[k].std() > 0 else float("nan")
    return {"n": int(k.sum()), "bias": float(d.mean()), "mae": float(np.abs(d).mean()), "r": float(r),
            "mod": float(a[k].mean()), "obs": float(b[k].mean())}


def fmt(s, unit="", ratio=False):
    if not s:
        return "–"
    t = f"{s['bias']:+.1f}{unit} (MAE {s['mae']:.1f}, r {s['r']:.2f}, n {s['n']})"
    if ratio and s["obs"]:
        t = f"Verh. {s['mod'] / s['obs']:.2f}, " + t
    return t


def main(a):
    t0 = time.time()
    ST = stations(a.min_h)
    if a.only:
        ST = [s for s in ST if s["abbr"] in a.only]
    print(f"{len(ST)} Stationen >= {a.min_h} m", file=sys.stderr)
    rows = []
    used_all = defaultdict(int)
    for st in ST:
        M = measured(st["abbr"])
        if not M:
            print(f"  {st['abbr']}: keine Messdaten", file=sys.stderr)
            continue
        for s in a.seasons:
            start, end = f"{s}-11-01", f"{s + 1}-04-30"
            if datetime.fromisoformat(end) > datetime.utcnow() - timedelta(days=2):
                end = (datetime.utcnow() - timedelta(days=2)).date().isoformat()
            if start >= end:
                continue
            F, used = forcing(st, start, end)
            for k, v in used.items():
                used_all[k] += v
            for t, f in F.items():
                rows.append({"st": st["abbr"], "season": s, "t": t, "f": f, "lat": st["lat"], "lon": st["lon"]})
            print(f"  {st['abbr']} {s}: {len(F)} Stunden Antrieb {used} ({time.time() - t0:.0f}s)", file=sys.stderr)
        st["M"] = M
    S = {st["abbr"]: st for st in ST if "M" in st}
    # Zeitstempel-Abgleich: welcher Versatz der Messung passt am besten zur Modell-Strahlung?
    best_lag, best_r = 0, -1
    for lag in (-1, 0, 1):
        a_, b_ = [], []
        for r in rows[::7]:
            m = S[r["st"]]["M"].get(r["t"] + timedelta(hours=lag))
            if m and m["sw"] is not None and r["f"]["shortwave_radiation"] is not None:
                a_.append(r["f"]["shortwave_radiation"])
                b_.append(m["sw"])
        if len(a_) > 100:
            c = np.corrcoef(a_, b_)[0, 1]
            if c > best_r:
                best_lag, best_r = lag, c
    # Paare bauen
    P = defaultdict(list)
    by_st = defaultdict(list)
    for r in rows:
        m = S[r["st"]]["M"].get(r["t"] + timedelta(hours=best_lag))
        if not m:
            continue
        by_st[(r["st"], r["season"])].append((r, m))
    for key, lst in by_st.items():
        lst.sort(key=lambda x: x[0]["t"])
        st = S[key[0]]
        cs = [clear_sw(st["lat"], st["lon"], r["t"]) for r, _ in lst]
        cm = meteoio_like_cloud([r["f"]["shortwave_radiation"] for r, _ in lst], cs)
        for (r, m), c_s, c_m in zip(lst, cs, cm):
            f = r["f"]
            cc = None if f["cloud_cover"] is None else f["cloud_cover"] / 100
            P["st"].append(key[0])
            P["season"].append(key[1])
            P["t"].append(r["t"].isoformat())
            P["hour"].append(r["t"].hour)
            P["month"].append(r["t"].month)
            P["elev"].append(st["h"])
            P["summit"].append(("Gipfel" in st["expo"]) or ("Pass" in st["expo"]))
            P["cs"].append(c_s)
            P["cc"].append(np.nan if cc is None else cc)
            for v, k in (("ta", "temperature_2m"), ("rh", "relative_humidity_2m"), ("vw", "wind_speed_10m"),
                         ("sw", "shortwave_radiation")):
                P["f_" + v].append(np.nan if f[k] is None else f[k])
                P["m_" + v].append(np.nan if m[v] is None else m[v])
            P["m_lw"].append(np.nan if m["lw"] is None else m["lw"])
            for name, c in (("lw_cloud", cc), ("lw_damped", None if cc is None else 0.6 * cc), ("lw_meteoio", c_m)):
                v = ilwr(f["temperature_2m"], f["relative_humidity_2m"], c)
                P["f_" + name].append(np.nan if v is None else v)
    for k in list(P):
        P[k] = np.array(P[k])
    n = len(P["st"])
    print(f"{n} Stunden-Paare, Versatz {best_lag} h (r {best_r:.3f})", file=sys.stderr)

    L = ["# B: Antrieb gegen Stationsmessungen (MeteoSchweiz, Stationen ab "
         f"{a.min_h} m)", "",
         f"{len(S)} Stationen, Winter (Nov–Apr) {', '.join(f'{s}/{(s + 1) % 100:02d}' for s in a.seasons)}, "
         f"{n} Stunden-Paare. Antrieb wie in der App (Open-Meteo Historical Forecast, {' → '.join(MODELS)}, "
         f"auf Stationshöhe), Stunden je Modell: {dict(used_all)}. Zeitstempel der Messung um {best_lag:+d} h "
         f"verschoben (beste Übereinstimmung der Sonnenstrahlung, r {best_r:.2f}).", "",
         "Vorzeichen: Modell − Messung.", ""]

    # ---- 1. Überblick
    day = P["cs"] > 50
    L += ["## 1. Überblick", "", "| Grösse | Modell − Messung |", "|---|---|",
          f"| Lufttemperatur [°C] | {fmt(stat(P['f_ta'], P['m_ta']))} |",
          f"| Feuchte [%] | {fmt(stat(P['f_rh'], P['m_rh']))} |",
          f"| Wind [m/s] | {fmt(stat(P['f_vw'], P['m_vw']), ratio=True)} |",
          f"| Sonne, Tagstunden [W/m²] | {fmt(stat(P['f_sw'][day], P['m_sw'][day]), ratio=True)} |"]
    for nm, k in (("Langwelle ilwr_cloud", "f_lw_cloud"), ("Langwelle ilwr_damped (heute)", "f_lw_damped"),
                  ("Langwelle MeteoIO-Standard (geschätzt)", "f_lw_meteoio")):
        L.append(f"| {nm} [W/m²] | {fmt(stat(P[k], P['m_lw']))} |")
    L.append("")

    # ---- 2. Sonne nach Bewölkung (Tagessummen)
    daily = defaultdict(lambda: [0.0, 0.0, 0.0, [], 0])
    for i in np.where(day)[0]:
        if np.isnan(P["f_sw"][i]) or np.isnan(P["m_sw"][i]):
            continue
        d = daily[(P["st"][i], P["t"][i][:10])]
        d[0] += P["f_sw"][i]
        d[1] += P["m_sw"][i]
        d[2] += P["cs"][i]
        if not np.isnan(P["cc"][i]):
            d[3].append(P["cc"][i])
        d[4] += 1
    D = [(v[0], v[1], v[2], np.mean(v[3]) if v[3] else np.nan) for v in daily.values() if v[4] >= 6 and v[2] > 0]
    D = np.array(D)
    kt_m, kt_f = D[:, 1] / D[:, 2], D[:, 0] / D[:, 2]
    cls = lambda kt: np.where(kt >= 0.65, 2, np.where(kt >= 0.35, 1, 0))
    cm_, cf_ = cls(kt_m), cls(kt_f)
    names = ["trüb", "teils", "klar"]
    L += ["## 2. Sonne nach Bewölkung (Tagessummen)", "",
          "Klarheit = Tagessumme / Tagessumme bei wolkenlosem Himmel. Gemessen: trüb < 0.35 ≤ teils < 0.65 ≤ klar.", "",
          "| gemessen | Tage | Modell / Messung | Modell-Klarheit | gemessene Klarheit |", "|---|---|---|---|---|"]
    for c in (0, 1, 2):
        k = cm_ == c
        if k.sum():
            L.append(f"| {names[c]} | {k.sum()} | {D[k, 0].sum() / D[k, 1].sum():.2f} | {kt_f[k].mean():.2f} | {kt_m[k].mean():.2f} |")
    L += ["", "**Trifft das Modell den Himmel?** (Zeilen: gemessen, Spalten: Modell, Anteil der Tage)", "",
          "| gemessen \\ Modell | trüb | teils | klar |", "|---|---|---|---|"]
    for c in (0, 1, 2):
        k = cm_ == c
        if k.sum():
            L.append(f"| {names[c]} | " + " | ".join(f"{(cf_[k] == d).mean():.0%}" for d in (0, 1, 2)) + " |")
    L += ["", "**Nach der Bewölkung im Modell (cloud_cover, Tagesmittel)**", "",
          "| Modell-Bewölkung | Tage | Modell / Messung |", "|---|---|---|"]
    for lo, hi in ((0, .2), (.2, .5), (.5, .8), (.8, 1.01)):
        k = (D[:, 3] >= lo) & (D[:, 3] < hi)
        if k.sum():
            L.append(f"| {lo:.0%}–{min(hi, 1):.0%} | {k.sum()} | {D[k, 0].sum() / D[k, 1].sum():.2f} |")
    L.append("")

    # ---- 3. Langwelle
    lw = ~np.isnan(P["m_lw"])
    if lw.sum() > 100:
        L += ["## 3. Langwellige Einstrahlung", "",
              f"{lw.sum()} Stunden an {len(set(P['st'][lw]))} Stationen mit Messung ({', '.join(sorted(set(P['st'][lw])))}).", "",
              "| Fall | n | ilwr_cloud | ilwr_damped (heute) | MeteoIO-Standard (geschätzt) |", "|---|---|---|---|---|"]
        night = P["cs"] <= 0
        cc = P["cc"]
        cases = [("Nacht", lw & night), ("Tag", lw & ~night),
                 ("Nacht, Modell klar (< 20 %)", lw & night & (cc < .2)),
                 ("Nacht, Modell bedeckt (> 80 %)", lw & night & (cc > .8)),
                 ("Tag, Modell klar", lw & ~night & (cc < .2)), ("Tag, Modell bedeckt", lw & ~night & (cc > .8))]
        for nm, k in cases:
            cells = []
            for col in ("f_lw_cloud", "f_lw_damped", "f_lw_meteoio"):
                s = stat(P[col][k], P["m_lw"][k])
                cells.append("–" if not s else f"{s['bias']:+.0f} (MAE {s['mae']:.0f})")
            L.append(f"| {nm} | {k.sum()} | " + " | ".join(cells) + " |")
        # bester Dämpfungsfaktor
        fac = np.round(np.arange(0.0, 1.21, 0.1), 2)
        res = []
        for fk in fac:
            v = np.array([np.nan if np.isnan(c) else ilwr(t, r, fk * c) for t, r, c in
                          zip(P["f_ta"][lw], P["f_rh"][lw], P["cc"][lw])], float)
            s = stat(v, P["m_lw"][lw])
            if s:
                res.append((fk, s["bias"], s["mae"]))
        if res:
            bb = min(res, key=lambda x: abs(x[1]))
            bm = min(res, key=lambda x: x[2])
            L += ["", "**Dämpfungsfaktor der Wolkenwirkung** (heute 0.6): " +
                  " · ".join(f"{fk:.1f}: {b:+.0f}/{m:.0f}" for fk, b, m in res) + " (Bias/MAE in W/m²)", "",
                  f"Kein Bias bei Faktor {bb[0]:.1f}, kleinster MAE bei {bm[0]:.1f}. "
                  "Achtung: Stationen sind keine Hänge; die Langwelle hängt am Hang zusätzlich an Sichtfeld und Gelände.", ""]

    # ---- 4. Temperatur
    L += ["## 4. Lufttemperatur", "", "| Fall | Modell − Messung [°C] |", "|---|---|"]
    night = P["cs"] <= 0
    for nm, k in (("alle", np.ones(n, bool)), ("1500–2000 m", P["elev"] < 2000), ("2000–2500 m", (P["elev"] >= 2000) & (P["elev"] < 2500)),
                  ("über 2500 m", P["elev"] >= 2500), ("Nacht", night), ("Tag", ~night),
                  ("klare Nacht (Modell < 20 %)", night & (P["cc"] < .2)), ("bedeckte Nacht (> 80 %)", night & (P["cc"] > .8)),
                  ("Gipfel/Pass", P["summit"]), ("Tal/Hang/Ebene", ~P["summit"])):
        L.append(f"| {nm} | {fmt(stat(P['f_ta'][k], P['m_ta'][k]))} |")
    L.append("")

    # ---- 5. Wind
    L += ["## 5. Wind", "", "| Fall | Modell / Messung, Modell − Messung [m/s] |", "|---|---|"]
    for nm, k in (("Gipfel/Pass", P["summit"]), ("Tal/Hang/Ebene", ~P["summit"]),
                  ("gemessen > 10 m/s", P["m_vw"] > 10), ("gemessen 5–10 m/s", (P["m_vw"] >= 5) & (P["m_vw"] <= 10)),
                  ("gemessen < 5 m/s", P["m_vw"] < 5)):
        L.append(f"| {nm} | {fmt(stat(P['f_vw'][k], P['m_vw'][k]), ratio=True)} |")
    L.append("")

    # ---- 6. je Station
    L += ["## 6. Je Station", "", "| Station | Höhe | Lage | T [°C] | Wind Verh. | Sonne Verh. (Tag) | Langwelle damped [W/m²] |",
          "|---|---|---|---|---|---|---|"]
    for ab, st in sorted(S.items(), key=lambda x: x[1]["h"]):
        k = P["st"] == ab
        if not k.any():
            continue
        t_ = stat(P["f_ta"][k], P["m_ta"][k])
        w_ = stat(P["f_vw"][k], P["m_vw"][k])
        s_ = stat(P["f_sw"][k & day], P["m_sw"][k & day])
        l_ = stat(P["f_lw_damped"][k], P["m_lw"][k])
        L.append(f"| {st['name']} | {st['h']:.0f} | {st['expo'][:14]} | {t_['bias']:+.1f} | "
                 f"{(w_['mod'] / w_['obs']) if w_ and w_['obs'] else float('nan'):.2f} | "
                 f"{(s_['mod'] / s_['obs']) if s_ and s_['obs'] else float('nan'):.2f} | "
                 f"{l_['bias'] if l_ else float('nan'):+.0f} |".replace("nan", "–"))
    L += ["", f"Laufzeit {time.time() - t0:.0f} s", ""]
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "station_check.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    with gzip.open(o / "station_pairs.jsonl.gz", "wt") as f:
        for i in range(n):
            f.write(json.dumps({k: (None if isinstance(P[k][i], float) and np.isnan(P[k][i]) else
                                    (P[k][i].item() if hasattr(P[k][i], "item") else P[k][i])) for k in P}) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", nargs="+", type=int, default=[2022, 2023, 2024, 2025])
    ap.add_argument("--min-h", type=float, default=1500)
    ap.add_argument("--only", nargs="*", help="nur diese Stationen (Kürzel, klein)")
    ap.add_argument("--out", default="ml")
    main(ap.parse_args())
