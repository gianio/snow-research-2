"""Windverfrachtung: die letzten 7 Tage gemessen gegen das Modell, und ein Test an den SF-Meldungen.

Verfrachtung wie in der App (variant_a/wind.py): Transport ~ max(0, U - 5 m/s)^3, über 24 h summiert,
Index = T / (T + 24·3³) in 0..1 (0.5 = ein Tag mit 8 m/s); ab 0.45 gilt ein Hang in der App als windbeeinflusst.
Last (Triebschnee, der noch liegt): die letzten 96 h, jede Stunde mit exp(-Alter / 36 h) gewichtet.

1. Letzte 7 Tage (öffentlich): IMIS-Windstationen (Grate) und Schneestationen, gemessener Wind, daraus der Index
   je Tag; daneben derselbe Index aus dem Wettermodell (Open-Meteo, MeteoSwiss ICON-CH1, 10 m) an denselben
   Orten. Neuschnee aus der gemessenen Schneehöhe (ist überhaupt Schnee zum Verfrachten da?).
2. Test an SF (nur Kennzahlen): Melden Beobachter häufiger «unregelmässig (Wind)», wenn die nächste IMIS-
   Windstation (≤ 30 km) in den 24 h davor viel Transport gemessen hat? Und hart / brüchig?

Ausgabe: wind_test.png und wind_test.md (keine Orte von Meldungen, nur Stationen und Anteile).
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

STATIONS = "https://measurement-data.slf.ch/imis/stations.csv"
API = "https://measurement-api.slf.ch/public/api/imis/station/{c}/measurements?period_in_days=7"
HIST = "https://measurement-data.slf.ch/imis/data/by_station/{c}.csv"
OM = "https://api.open-meteo.com/v1/forecast"
U_T, T_HALF = 5.0, 24 * 3.0 ** 3
WIND_MIN = 0.45
LOAD_TAU_H, LOAD_H = 36.0, 96
TAIL = 16_000_000
UTC = timezone.utc
EPOCH = datetime(2000, 1, 1, tzinfo=UTC)


def _get(url, headers=None, tries=4, timeout=120):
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
        time.sleep(4 * (k + 1))
    return None


def stationen(types=("WIND", "FLOWCAPT", "SNOW_FLAT"), nur_aktiv=True):
    r = _get(STATIONS)
    out = []
    import csv
    for p in list(csv.reader(r.content.decode("utf-8", "replace").splitlines()))[1:]:
        if len(p) >= 8 and p[7] in types and (p[3] == "True" or not nur_aktiv):
            out.append({"code": p[1], "name": p[2], "lon": float(p[4]), "lat": float(p[5]),
                        "elev": float(p[6]), "typ": p[7]})
    return out


def _f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def index(u, window=24):
    """Transport-Index je Stunde (letzte `window` h) und Last (96 h, abklingend)."""
    q = np.maximum(np.nan_to_num(u) - U_T, 0.0) ** 3
    T = np.convolve(q, np.ones(window), mode="full")[:len(q)]
    w = np.exp(-np.arange(LOAD_H) / LOAD_TAU_H)
    Lw = np.convolve(q, w, mode="full")[:len(q)]
    return T / (T + T_HALF), Lw / (Lw + T_HALF)


# ------------------------------------------------------------------ 1. letzte 7 Tage
def letzte_tage(sts, log=print):
    def one(s):
        r = _get(API.format(c=s["code"]), timeout=60)
        if r is None:
            return s["code"], None
        try:
            rows = r.json()
        except Exception:                              # noqa: BLE001
            return s["code"], None
        h = {}
        for x in rows:
            d = x.get("measure_date", "")
            if d[14:16] != "00":
                continue
            t = datetime.strptime(d[:13], "%Y-%m-%dT%H").replace(tzinfo=UTC)
            h[t] = (_f(x.get("VW_30MIN_MEAN")), _f(x.get("DW_30MIN_MEAN")), _f(x.get("HS")))
        return s["code"], h
    with ThreadPoolExecutor(8) as ex:
        res = dict(ex.map(one, sts))
    t1 = max((max(v) for v in res.values() if v), default=datetime.now(UTC)).replace(minute=0)
    hours = [t1 - timedelta(hours=k) for k in range(7 * 24 - 1, -1, -1)]
    out = {}
    for s in sts:
        h = res.get(s["code"])
        if not h:
            continue
        a = np.array([h.get(t, (np.nan,) * 3) for t in hours], float)
        if np.isfinite(a[:, 0]).sum() < 48:
            continue
        out[s["code"]] = {"s": s, "u": a[:, 0], "d": a[:, 1], "hs": a[:, 2]}
    log(f"  letzte 7 Tage: {len(out)} Stationen mit Wind")
    return hours, out


def modell_wind(sts, hours, log=print):
    """10-m-Wind des Wettermodells (Open-Meteo) an den Stationen; None, wenn nicht erreichbar."""
    out = {}
    for k in range(0, len(sts), 40):
        part = sts[k:k + 40]
        q = {"latitude": ",".join(f"{s['lat']:.4f}" for s in part),
             "longitude": ",".join(f"{s['lon']:.4f}" for s in part),
             "elevation": ",".join(f"{s['elev']:.0f}" for s in part),
             "hourly": "wind_speed_10m,wind_direction_10m", "wind_speed_unit": "ms", "timezone": "UTC",
             "past_days": 8, "forecast_days": 1, "models": "meteoswiss_icon_ch1"}
        import requests
        try:
            r = requests.get(OM, params=q, timeout=120)
            d = r.json()
        except Exception:                              # noqa: BLE001
            d = None
        if not d or (isinstance(d, dict) and d.get("error")):
            log(f"  Wettermodell nicht verfügbar ({(d or {}).get('reason', 'Fehler') if isinstance(d, dict) else 'Fehler'})")
            return None
        for s, x in zip(part, d if isinstance(d, list) else [d]):
            hh = x.get("hourly") or {}
            m = {datetime.fromisoformat(t).replace(tzinfo=UTC): (u, dd)
                 for t, u, dd in zip(hh.get("time", []), hh.get("wind_speed_10m", []), hh.get("wind_direction_10m", []))}
            out[s["code"]] = np.array([[_f(m.get(t, (None, None))[0]), _f(m.get(t, (None, None))[1])] for t in hours])
        time.sleep(1)
    return out


# ------------------------------------------------------------------ 2. Test an SF
def sf_test(log=print, cache=Path("data/wind")):
    """Anteil «unregelmässig (Wind)» (und hart, brüchig) je gemessenem Transport-Index der nächsten Windstation."""
    import surf_obs as SO
    from pyproj import Transformer
    from scipy.spatial import cKDTree
    obs = SO.load()
    seasons = sorted({int(o["t"][:4]) if int(o["t"][5:7]) >= 9 else int(o["t"][:4]) - 1 for o in obs})
    t0 = datetime(seasons[0], 9, 1, tzinfo=UTC)
    t1 = datetime(seasons[-1] + 1, 7, 1, tzinfo=UTC)
    h0 = int((t0 - EPOCH).total_seconds() // 3600)
    n = int((t1 - t0).total_seconds() // 3600)
    sts = stationen(("WIND", "FLOWCAPT"), nur_aktiv=False)
    cache.mkdir(parents=True, exist_ok=True)
    U = {}

    def one(s):
        f = cache / f"{s['code']}_{h0}_{n}.npy"
        if f.exists():
            return s["code"], np.load(f)
        r = _get(HIST.format(c=s["code"]), headers={"Range": f"bytes=-{TAIL}"})
        if r is None:
            return s["code"], None
        lines = r.content.decode("utf-8", "replace").splitlines()
        hd = _get(HIST.format(c=s["code"]), headers={"Range": "bytes=0-400"})
        head = hd.content.decode("utf-8", "replace").splitlines()[0].split(",") if hd else []
        if "VW_30MIN_MEAN" not in head:
            return s["code"], None
        iu, it = head.index("VW_30MIN_MEAN"), head.index("measure_date")
        u = np.full(n, np.nan, np.float32)
        for line in lines[1:]:
            p = line.split(",")
            if len(p) != len(head) or p[it][14:16] != "00":
                continue
            try:
                t = datetime.strptime(p[it][:16], "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
                i = int((t - EPOCH).total_seconds() // 3600) - h0
                if 0 <= i < n and p[iu] != "":
                    u[i] = float(p[iu])
            except ValueError:
                continue
        np.save(f, u)
        return s["code"], u
    with ThreadPoolExecutor(6) as ex:
        for c, u in ex.map(one, sts):
            if u is not None and np.isfinite(u).sum() > 24 * 60:
                U[c] = u
    log(f"  Windstationen mit Verlauf: {len(U)}")
    codes = sorted(U)
    tr = Transformer.from_crs(4326, 2056, always_xy=True)
    meta = {s["code"]: s for s in sts}
    XY = np.array([tr.transform(meta[c]["lon"], meta[c]["lat"]) for c in codes])
    IDX = {c: index(U[c])[0] for c in codes}
    tree = cKDTree(XY)
    rec = []
    for o in obs:
        E, N = tr.transform(o["lon"], o["lat"])
        d, j = tree.query([E, N], k=1)
        if d > 30000:
            continue
        t = datetime.fromisoformat(o["t"][:16]).replace(tzinfo=UTC)
        i = int((t - EPOCH).total_seconds() // 3600) - h0
        v = IDX[codes[j]][i] if 0 <= i < n else np.nan
        if not np.isfinite(v) or not np.isfinite(U[codes[j]][max(0, i - 23):i + 1]).any():
            continue
        for side in ("north", "south", "flat"):
            if o.get(side):
                rec.append((v, o[side], side))
    log(f"  SF-Ziele mit Windstation ≤ 30 km: {len(rec)}")
    return rec


BINS = [0.0, 0.05, 0.15, 0.30, 0.45, 0.65, 1.01]
CATS = {"UNEVEN": "unregelmässig (Wind)", "HARD": "tragfähig", "BREAKABLE": "brüchig", "LOOSE_NEW_SNOW": "locker (Neuschnee)"}


def sf_tabelle(rec):
    v = np.array([r[0] for r in rec])
    c = np.array([r[1] for r in rec], dtype=object)
    rows = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (v >= lo) & (v < hi)
        rows.append((lo, hi, int(m.sum()), {k: float((c[m] == k).mean()) if m.sum() else np.nan for k in CATS}))
    pos = c == "UNEVEN"
    pred = v >= WIND_MIN
    hit = float(pred[pos].mean()) if pos.any() else np.nan
    fa = float(pred[~pos].mean()) if (~pos).any() else np.nan
    base = {k: float((c == k).mean()) for k in CATS}
    return rows, hit, fa, base


# ------------------------------------------------------------------ Bild
def _basemap(ax, lon0, lon1, lat0, lat1, z=8):
    """Graue swisstopo-Karte (Web-Mercator-Kacheln) als Hintergrund; Achsen in Mercator-Metern."""
    from io import BytesIO
    from PIL import Image
    def m(lon, lat):
        x = lon * 20037508.34 / 180
        y = math.log(math.tan((90 + lat) * math.pi / 360)) / (math.pi / 180) * 20037508.34 / 180
        return x, y
    def tile(lon, lat):
        n = 2 ** z
        return int((lon + 180) / 360 * n), int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    x0, y0 = tile(lon0, lat1)
    x1, y1 = tile(lon1, lat0)
    W = 20037508.34 * 2 / 2 ** z
    for tx in range(x0, x1 + 1):
        for ty in range(y0, y1 + 1):
            r = _get(f"https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.pixelkarte-grau/default/current/3857/{z}/{tx}/{ty}.jpeg",
                     tries=2, timeout=30)
            if r is None:
                continue
            img = Image.open(BytesIO(r.content))
            ax.imshow(img, extent=(-20037508.34 + tx * W, -20037508.34 + (tx + 1) * W,
                                   20037508.34 - (ty + 1) * W, 20037508.34 - ty * W), zorder=0, alpha=0.6)
    a, b = m(lon0, lat0)
    c, d = m(lon1, lat1)
    ax.set_xlim(a, c)
    ax.set_ylim(b, d)
    ax.set_xticks([]); ax.set_yticks([])
    return m


def bild(hours, mess, modell, rec, out_png: Path, md_lines: list):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    days = sorted({t.date() for t in hours})[-7:]
    fig = plt.figure(figsize=(16, 11), dpi=110)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1])
    ax = fig.add_subplot(gs[0, :2])
    m = _basemap(ax, 5.9, 10.6, 45.8, 47.85)
    wind = {c: v for c, v in mess.items() if v["s"]["typ"] in ("WIND", "FLOWCAPT")}
    cmap = matplotlib.colormaps["plasma_r"]
    for c, v in wind.items():
        idx24, load = index(v["u"])
        mx = float(np.nanmax(idx24))
        q = np.maximum(np.nan_to_num(v["u"]) - U_T, 0) ** 3
        dd = np.radians(np.nan_to_num(v["d"]))
        if q.sum() > 0:
            to = (math.degrees(math.atan2((q * np.sin(dd)).sum(), (q * np.cos(dd)).sum())) + 180) % 360
        else:
            to = None
        x, y = m(v["s"]["lon"], v["s"]["lat"])
        ax.scatter(x, y, s=40 + 260 * mx, color=cmap(mx), edgecolor="k", lw=0.5, zorder=3)
        if to is not None and mx >= 0.15:
            L = 9000 + 22000 * mx
            ax.annotate("", xy=(x + L * math.sin(math.radians(to)), y + L * math.cos(math.radians(to))), xytext=(x, y),
                        arrowprops=dict(arrowstyle="-|>", color="k", lw=1.0), zorder=4)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("höchster Transport-Index (24 h) der 7 Tage")
    ax.set_title(f"Gemessene Verfrachtung an den IMIS-Windstationen, {days[0]:%d.%m.} – {days[-1]:%d.%m.%Y}\n"
                 "Kreis: stärkster Tag · Pfeil: wohin der Schnee geweht wurde (Lee-Seite)", fontsize=11)
    # Tage: Anteil Stationen mit Index >= 0.45, gemessen und Modell; Neuschnee
    ax2 = fig.add_subplot(gs[0, 2])
    def je_tag(serien):
        out = []
        for dday in days:
            ii = [k for k, t in enumerate(hours) if t.date() == dday]
            vals = [np.nanmax(index(u)[0][ii]) for u in serien if np.isfinite(u[ii]).any()]
            out.append(np.mean(np.array(vals) >= WIND_MIN) if vals else np.nan)
        return out
    a_mess = je_tag([v["u"] for v in wind.values()])
    xs = np.arange(len(days))
    ax2.bar(xs - 0.2, a_mess, 0.4, label="gemessen", color="#6a3d9a")
    if modell:
        a_mod = je_tag([modell[c][:, 0] for c in wind if c in modell])
        ax2.bar(xs + 0.2, a_mod, 0.4, label="Wettermodell (ICON-CH1, 10 m)", color="#fdae61")
    snow = [v for v in mess.values() if v["s"]["typ"] == "SNOW_FLAT"]
    neu = []
    for dday in days:
        ii = [k for k, t in enumerate(hours) if t.date() == dday]
        g = [np.nanmax(v["hs"][ii]) - np.nanmin(v["hs"][ii[:3]]) for v in snow if np.isfinite(v["hs"][ii]).sum() > 3]
        neu.append(np.nanmedian(np.clip(g, 0, None)) if g else np.nan)
    ax2b = ax2.twinx()
    ax2b.plot(xs, neu, "o-", color="#1f78b4", label="Neuschnee (Median Schneestationen)")
    ax2b.set_ylabel("Neuschnee am Tag, cm", color="#1f78b4")
    wt = ["Mo", "Di", "Mi", "Do", "Fr", "Sa", "So"]
    ax2.set_xticks(xs, [f"{wt[d.weekday()]} {d:%d.}" for d in days], rotation=45, fontsize=8)
    ax2.set_ylabel("Anteil Windstationen mit Index ≥ 0.45")
    ax2.set_ylim(0, 1)
    ax2.legend(loc="upper left", fontsize=8)
    ax2.set_title("Wie viele Grate hatten Verfrachtungs-Wind?", fontsize=11)
    # Modell gegen Messung
    ax3 = fig.add_subplot(gs[1, 0])
    if modell:
        xm, ym = [], []
        for c, v in wind.items():
            if c not in modell:
                continue
            im, _ = index(v["u"])
            io_, _ = index(modell[c][:, 0])
            for dday in days:
                ii = [k for k, t in enumerate(hours) if t.date() == dday]
                if np.isfinite(v["u"][ii]).sum() > 12:
                    xm.append(np.nanmax(im[ii])); ym.append(np.nanmax(io_[ii]))
        xm, ym = np.array(xm), np.array(ym)
        ax3.scatter(xm, ym, s=10, alpha=0.5, color="#33a02c")
        ax3.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax3.axvline(WIND_MIN, color="grey", lw=0.6)
        ax3.axhline(WIND_MIN, color="grey", lw=0.6)
        both = np.mean((xm >= WIND_MIN) == (ym >= WIND_MIN)) if len(xm) else np.nan
        r = np.corrcoef(xm, ym)[0, 1] if len(xm) > 2 else np.nan
        ax3.set_title(f"Station-Tage: Modell gegen Messung\nr = {r:.2f}, gleiche Ja/Nein-Antrieb (≥ 0.45): {100 * both:.0f} %",
                      fontsize=10)
        md_lines.append(f"- Modell (ICON-CH1, 10 m) gegen gemessenen Grat-Wind, Station-Tage: r = {r:.2f}; "
                        f"gleiche Antwort «Verfrachtung ja/nein»: {100 * both:.0f} % (n = {len(xm)}). "
                        f"Modell im Mittel {np.mean(ym) - np.mean(xm):+.2f} gegenüber Messung.")
    else:
        ax3.text(0.5, 0.5, "Wettermodell nicht erreichbar", ha="center", va="center")
    ax3.set_xlabel("gemessen (Index 24 h, Tagesmaximum)")
    ax3.set_ylabel("Wettermodell")
    ax3.set_xlim(0, 1); ax3.set_ylim(0, 1)
    # SF-Test
    ax4 = fig.add_subplot(gs[1, 1:])
    if rec:
        rows, hit, fa, base = sf_tabelle(rec)
        xs = np.arange(len(rows))
        for k, (cat, lab) in enumerate(CATS.items()):
            ax4.plot(xs, [r[3][cat] * 100 for r in rows], "o-", label=lab,
                     color=["#6a3d9a", "#33a02c", "#e31a1c", "#1f78b4"][k], lw=2 if cat == "UNEVEN" else 1)
        ax4.set_xticks(xs, [f"{lo:.2f}–{min(hi, 1):.2f}\n(n={n})" for lo, hi, n, _ in rows], fontsize=8)
        ax4.set_xlabel("gemessener Transport-Index der nächsten Windstation (24 h vor der Meldung)")
        ax4.set_ylabel("Anteil der SF-Meldungen, %")
        ax4.legend(fontsize=8)
        ax4.set_title(f"Test: melden Beobachter mehr Wind-Oberflächen, wenn es verfrachtet hat?  "
                      f"Regel Index ≥ 0.45 → «Wind»: Treffer {100 * hit:.0f} %, Fehlalarm {100 * fa:.0f} %", fontsize=10)
        md_lines += ["", "| Index (24 h) | Meldungen | " + " | ".join(CATS.values()) + " |",
                     "|---|---:|" + "---:|" * len(CATS)]
        for lo, hi, n, sh in rows:
            md_lines.append(f"| {lo:.2f}–{min(hi, 1):.2f} | {n} | " + " | ".join(f"{100 * sh[k]:.0f} %" for k in CATS) + " |")
        md_lines += ["", "Alle: " + ", ".join(f"{CATS[k]} {100 * v:.0f} %" for k, v in base.items()) +
                     f". Regel der App (Index ≥ 0.45 = windbeeinflusst) für «unregelmässig (Wind)»: Treffer "
                     f"{100 * hit:.0f} %, Fehlalarm {100 * fa:.0f} %, Treffer − Fehlalarm {hit - fa:+.2f}."]
    else:
        ax4.text(0.5, 0.5, "keine SF-Daten (Secrets) in diesem Lauf", ha="center", va="center")
    fig.text(0.01, 0.005, "Daten: SLF IMIS (CC BY 4.0), MeteoSwiss ICON-CH1 über Open-Meteo, Karte © swisstopo. "
             "SF-Meldungen nur als Anteile.", fontsize=8, color="grey")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main(out: Path, log=print, mit_sf=True):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sts = stationen()
    hours, mess = letzte_tage(sts, log)
    modell = modell_wind([v["s"] for v in mess.values() if v["s"]["typ"] in ("WIND", "FLOWCAPT")], hours, log)
    rec = []
    if mit_sf:
        try:
            rec = sf_test(log)
        except SystemExit:
            log("  keine SF-Secrets: Test an SF ausgelassen")
    md = ["# Windverfrachtung: letzte 7 Tage und Test an SF-Meldungen", "",
          "Nur Stationen und Anteile. Index wie in der App (variant_a/wind.py): 0 = kein Transport, "
          "≥ 0.45 = windbeeinflusst.", ""]
    wind = [v for v in mess.values() if v["s"]["typ"] in ("WIND", "FLOWCAPT")]
    top = sorted(((float(np.nanmax(index(v["u"])[0])), v["s"]["name"], v["s"]["elev"]) for v in wind), reverse=True)[:8]
    md.append(f"- Windstationen mit Daten: {len(wind)}; stärkste Verfrachtung der 7 Tage: "
              + ", ".join(f"{n} ({e:.0f} m) {x:.2f}" for x, n, e in top))
    png = out / "wind_test.png"
    bild(hours, mess, modell, rec, png, md)
    (out / "wind_test.md").write_text("\n".join(md) + "\n\n![Windverfrachtung](wind_test.png)\n", encoding="utf-8")
    return png
