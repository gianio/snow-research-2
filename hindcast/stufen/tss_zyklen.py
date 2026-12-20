"""Oberflächentemperatur-Verlauf (IMIS) -> Frost-Tau-Zyklen, Prozess-Regeln, Temperatur-Netz, Vergleich.

Schritt 1  Kurven-Kennwerte je Ziel aus der nächsten IMIS-Schneestation (≤ 40 km, ≤ 800 m Höhenunterschied):
           Tauen, Frost-Tau-Zyklen, Kältesumme seit dem letzten Tauen, Amplitude, Abkühlung, klare Nächte,
           Oberflächenreif-Bedingung, Temperaturgefälle in der oberen Schneedecke, Neuschnee aus der Schneehöhe.
Schritt 2  Übertragung auf den Hang der Meldung (Nord / Süd 35°, flach): nachts gilt die Station (Abstrahlung kaum
           von der Exposition abhängig), tagsüber kommt der Unterschied der absorbierten Kurzwelle dazu:
               TSS_Hang = min(0, TSS_flach + k · (1 - α) · SW_flach · (f - 1))
           f = Klarhimmel-Einstrahlung Hang / flach (Sonnenstand), SW_flach aus der gemessenen reflektierten
           Kurzwelle (RSWR / α). k wird an den IMIS-Hangstationen (Lumpegna Süd/Nord, Costa, Solco) geeicht.
Schritt 3  Prozess-Regeln (Startwerte aus der Literatur, nur wenige Grössen in physikalischen Grenzen geeicht):
           - Gefriertiefe nach Stefan: z_f = sqrt(2 λ F / (ρ_w θ L)), F = Kältesumme seit dem letzten Tauen (K·s),
             λ Wärmeleitfähigkeit des Schnees (Sturm et al. 1997, ρ = 350 kg/m³), θ Wassergehalt, L Schmelzwärme
           - Tiefe der Durchnässung: z_w = E / (ρ_w θ L), E = absorbierte Kurzwelle während des Tauens
           - Kruste trägt, wenn durchgefroren (z_f ≥ z_w) und dick genug (z_f ≥ z_b); sonst brüchig
           - Sulz / feucht: Oberfläche taut jetzt seit ≥ h_nass Stunden
           - kantig: Gefälle > 10 K/m (kinetisches Wachstum) über ≥ h_grad Stunden, oder Oberflächenreif-Stunden
           - Neuschnee: Zuwachs der Schneehöhe ≥ n_neu cm in 72 h; gesetzt nach ≥ t_ges Tagen ohne Neuschnee
Schritt 4  Temperatur-Netz: 1D-Faltungsnetz auf 72 h stündlich + 14 Tage täglich + Kennwerte + Gelände.
Schritt 5  Vergleich auf denselben Zielen (alle mit Station, und nur stationsnah ≤ 3 km / ≤ 300 m).
Zusatz     Prüfung an SLF-Profilen nahe an Stationen: Gefriertiefe gegen beobachtete Krustendicke.

Quelle Messungen: SLF IMIS (CC BY 4.0). Berichte nur mit Kennzahlen.
"""
from __future__ import annotations

import math
import time
from collections import Counter
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np

META = "https://measurement-data.slf.ch/imis/stations.csv"
DATA = "https://measurement-data.slf.ch/imis/data/by_station/{c}.csv"
TAIL = 30_000_000
EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)
COLS = {"tss": "TSS_30MIN_MEAN", "ta": "TA_30MIN_MEAN", "rh": "RH_30MIN_MEAN", "vw": "VW_30MIN_MEAN",
        "hs": "HS", "ts25": "TS25_30MIN_MEAN", "ts50": "TS50_30MIN_MEAN", "ts100": "TS100_30MIN_MEAN",
        "rswr": "RSWR_30MIN_MEAN"}
# Hangstationen: Exposition (° von Nord) und Neigung; Lumpegna nach Namen, die anderen grob aus dem Höhenmodell
HANG = {"LUM2": (180.0, 30.0), "LUM3": (0.0, 30.0), "FRA3": (176.0, 31.0), "CAM3": (53.0, 32.0)}
SIDE = {"north": (0.0, 35.0), "south": (180.0, 35.0), "flat": (0.0, 0.0)}
LAPSE = -0.0065
ALB = 0.8                       # Albedo Schnee (reflektierte -> einfallende Kurzwelle)
L_F, RHO_W = 334_000.0, 1000.0
RHO_S = 350.0
LAMBDA = 0.138 - 1.01 * RHO_S / 1000 + 3.233 * (RHO_S / 1000) ** 2      # Sturm et al. 1997, W/(m K)
NH, ND = 72, 14

# Startwerte (Literatur / Physik) und Bereiche für die Eichung auf dem Training
P0 = {"theta": 0.03, "z_b": 0.05, "h_nass": 1, "h_grad": 24, "n_neu": 10.0, "t_ges": 4.0}
GRID = {"theta": (0.02, 0.03, 0.05), "z_b": (0.03, 0.05, 0.08), "h_nass": (1, 2), "h_grad": (12, 24, 48),
        "n_neu": (5.0, 10.0, 20.0), "t_ges": (2.0, 4.0, 7.0)}
HERKUNFT = {"theta": "Wassergehalt nasser Schnee, typ. 2–6 Vol-% (Colbeck)",
            "z_b": "Mindestdicke einer tragenden Kruste (Annahme, 3–8 cm)",
            "h_nass": "Stunden bei 0 °C bis die Oberfläche weich ist",
            "h_grad": "Stunden mit > 10 K/m in 72 h (Schwelle kinetisches Wachstum, Akitaya / Colbeck)",
            "n_neu": "Neuschnee in 72 h, ab dem die Oberfläche «locker neu» ist",
            "t_ges": "Tage ohne Neuschnee bis zur gesetzten Oberfläche"}


# ------------------------------------------------------------------ Daten
def _get(url, headers=None, tries=4, timeout=180):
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


def stationen(cache: Path | None = None):
    """Stationsliste (SNOW_FLAT, SNOW_SLOPE). Mit `cache` einmal gespeichert: viele parallele Jobs fragen
    den Server sonst gleichzeitig an, und eine verlorene Antwort hiesse «Lauf ohne SNOWPACK»."""
    f = Path(cache) / "stationen.csv" if cache is not None else None
    if f is not None and f.exists() and f.stat().st_size > 1000:
        text = f.read_text(encoding="utf-8")
    else:
        r = _get(META, tries=8)
        if r is None:
            raise RuntimeError("IMIS-Stationsliste nicht erreichbar")
        text = r.content.decode("utf-8", "replace")
        if f is not None:
            f.write_text(text, encoding="utf-8")
    out = []
    import csv
    for p in list(csv.reader(text.splitlines()))[1:]:
        if len(p) >= 8 and p[7] in ("SNOW_FLAT", "SNOW_SLOPE"):
            out.append({"code": p[1], "name": p[2], "lon": float(p[4]), "lat": float(p[5]),
                        "elev": float(p[6]), "typ": p[7]})
    return out


def _parse(text, head, h0, n):
    arr = {k: np.full(n, np.nan, np.float32) for k in COLS}
    ix = {k: head.index(c) for k, c in COLS.items() if c in head}
    it = head.index("measure_date")
    for line in text.splitlines():
        p = line.split(",")
        if len(p) != len(head) or len(p[it]) < 16 or p[it][14:16] != "00":
            continue
        try:
            t = datetime.strptime(p[it][:16], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        i = int((t - EPOCH).total_seconds() // 3600) - h0
        if not 0 <= i < n:
            continue
        for k, j in ix.items():
            v = p[j]
            if v not in ("", "NaN", "nan"):
                try:
                    arr[k][i] = float(v)
                except ValueError:
                    pass
    return arr


def lade(cache: Path, t0: datetime, t1: datetime, log=print):
    cache.mkdir(parents=True, exist_ok=True)
    h0 = int((t0 - EPOCH).total_seconds() // 3600)
    n = int((t1 - t0).total_seconds() // 3600)
    out = {}
    sts = stationen(cache)
    for k, s in enumerate(sts):
        f = cache / f"z_{s['code']}_{h0}_{n}.npz"
        if f.exists():
            arr = dict(np.load(f))
        else:
            url = DATA.format(c=s["code"])
            hd = _get(url, headers={"Range": "bytes=0-800"})
            r = _get(url, headers={"Range": f"bytes=-{TAIL}"})
            if hd is None or r is None:
                continue
            head = hd.content.decode("utf-8", "replace").splitlines()[0].split(",")
            arr = _parse(r.content.decode("utf-8", "replace"), head, h0, n)
            np.savez_compressed(f, **arr)
        if np.isfinite(arr["tss"]).sum() > 24 * 30:
            out[s["code"]] = {"s": s, **arr}
        if k % 25 == 0:
            log(f"  IMIS {k + 1}/{len(sts)} Stationen, mit TSS: {len(out)}")
    return out, h0


# ------------------------------------------------------------------ Sonne, Hang
def sonne(th, lat, lon):
    """cos(Zenit), Azimut (° von Nord) zur Stundenmitte; th = Stunden seit 2000-01-01 00 UTC (Stundenende)."""
    d = (np.asarray(th, float) - 0.5) / 24.0 - 0.5
    g = np.radians(357.529 + 0.98560028 * d)
    q = 280.459 + 0.98564736 * d
    lam = np.radians(q + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g))
    eps = np.radians(23.439 - 0.00000036 * d)
    ra = np.arctan2(np.cos(eps) * np.sin(lam), np.cos(lam))
    dec = np.arcsin(np.sin(eps) * np.sin(lam))
    gmst = (18.697374558 + 24.06570982441908 * d) % 24
    ha = np.radians(gmst * 15 + lon) - ra
    la = math.radians(lat)
    cz = np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha)
    az = (np.degrees(np.arctan2(-np.sin(ha), np.tan(dec) * np.cos(la) - np.sin(la) * np.cos(ha))) + 360) % 360
    return cz, az


def klar(cz, az, aspect, slope):
    """Klarhimmel-Einstrahlung flach und auf dem Hang (W/m²)."""
    cz = np.asarray(cz, float)
    up = cz > 0.05
    am = np.where(up, 1 / np.maximum(cz, 0.05), 20)
    dni = np.where(up, 1361 * 0.7 ** (am ** 0.678), 0.0)
    dif = np.where(up, 0.1 * 1361 * cz, 0.0)
    b, a = math.radians(slope), np.radians(aspect)
    sz = np.sqrt(np.clip(1 - cz ** 2, 0, 1))
    ci = cz * math.cos(b) + sz * math.sin(b) * np.cos(np.radians(az) - a)
    g_flat = dni * np.clip(cz, 0, None) + dif
    g_hang = dni * np.clip(ci, 0, None) + dif * (1 + math.cos(b)) / 2
    return g_flat, g_hang


def sw_hang(st, idx, th, aspect, slope):
    """Absorbierte Kurzwelle flach und am Hang für Stunden idx (gemessen RSWR, sonst 60 % Klarhimmel)."""
    cz, az = sonne(th, st["s"]["lat"], st["s"]["lon"])
    gf, gh = klar(cz, az, aspect, slope)
    sw = st["rswr"][idx] / ALB
    sw = np.where(np.isfinite(sw), np.clip(sw, 0, 1.2 * gf + 50), 0.6 * gf)
    f = np.where(gf > 30, gh / np.maximum(gf, 1e-6), 1.0)
    return (1 - ALB) * sw, (1 - ALB) * sw * f


C_HANG = 1.0     # Hang nachts wärmer als Flachfeld (weniger Himmel, keine Kaltluftmulde), an den Hangstationen geeicht


def tss_hang(tss_flat, swa_flat, swa_hang, k, c=None):
    c = C_HANG if c is None else c
    return np.minimum(0.0, tss_flat + c + k * (swa_hang - swa_flat))


def eiche_k(data, h0, log=print):
    """k an den Hangstationen: TSS_Hang gegen nahe Flachstation (≤ 25 km, ≤ 500 m), Tagstunden mit Schnee."""
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, 2056, always_xy=True)
    flat = {c: v for c, v in data.items() if v["s"]["typ"] == "SNOW_FLAT"}
    fxy = {c: tr.transform(v["s"]["lon"], v["s"]["lat"]) for c, v in flat.items()}
    pairs = []
    for c, (asp, sl) in HANG.items():
        if c not in data:
            continue
        hs = data[c]
        x, y = tr.transform(hs["s"]["lon"], hs["s"]["lat"])
        cand = [(math.hypot(x - fx, y - fy), fc) for fc, (fx, fy) in fxy.items()
                if abs(flat[fc]["s"]["elev"] - hs["s"]["elev"]) <= 500]
        if not cand:
            continue
        d, fc = min(cand)
        if d > 25000:
            continue
        fl = flat[fc]
        idx = np.arange(len(hs["tss"]))
        th = idx + h0
        m = np.isfinite(hs["tss"]) & np.isfinite(fl["tss"]) & (np.nan_to_num(fl["hs"]) > 20) & \
            (np.nan_to_num(hs["hs"]) > 20)
        if m.sum() < 500:
            continue
        sf, sh = sw_hang(fl, idx, th, asp, sl)
        tf = fl["tss"] + LAPSE * (hs["s"]["elev"] - fl["s"]["elev"])
        pairs.append((c, fc, d, m, tf, sf, sh, hs["tss"]))
    if not pairs:
        log("  keine Hangstation mit Flachstation in der Nähe: Startwerte")
        return 0.03, ["Keine Hangstation nutzbar; k = 0.03 K/(W/m²), c = +1.0 °C (Startwerte)."]
    ks, cs = np.arange(0.0, 0.16, 0.01), np.arange(0.0, 2.01, 0.25)
    best, kb, cb = 9e9, 0.0, 0.0
    for k in ks:
        for c in cs:
            e = float(np.mean(np.concatenate([np.abs(tss_hang(tf[m], sf[m], sh[m], k, c) - tt[m])
                                              for _, _, _, m, tf, sf, sh, tt in pairs])))
            if e < best:
                best, kb, cb = e, float(k), float(c)
    global C_HANG
    C_HANG = cb
    lines = [f"Geeicht über alle Stunden mit Schnee: Hang nachts um c = {cb:+.2f} °C wärmer als das Flachfeld, "
             f"tagsüber zusätzlich k = {kb:.2f} K pro W/m² absorbierter Mehr-Einstrahlung.", "",
             "| Hangstation | Exposition | Flachstation | Distanz | Fehler flach übernommen | mit Hang-Übertragung | "
             "Median Hang − flach nachts / mittags | Tauen gleich erkannt (flach / Hang) |",
             "|---|---:|---|---:|---:|---:|---:|---:|"]
    for c_, fc, d, m, tf, sf, sh, tt in pairs:
        e0 = np.mean(np.abs(np.minimum(0, tf[m]) - tt[m]))
        p1 = tss_hang(tf[m], sf[m], sh[m], kb, cb)
        e1 = np.mean(np.abs(p1 - tt[m]))
        obs = tt[m] >= -0.5
        a0 = np.mean((np.minimum(0, tf[m]) >= -0.5) == obs)
        a1 = np.mean((p1 >= -0.5) == obs)
        hh = (np.nonzero(m)[0] + h0) % 24
        dd = (tt - tf)[m]
        nacht = np.nanmedian(dd[(hh >= 21) | (hh <= 4)])
        mittag = np.nanmedian(dd[(hh >= 10) & (hh <= 13)])
        lines.append(f"| {data[c_]['s']['name']} | {HANG[c_][0]:.0f}° | {flat[fc]['s']['name']} | {d / 1000:.1f} km | "
                     f"{e0:.1f} °C | {e1:.1f} °C | {nacht:+.1f} / {mittag:+.1f} °C | {100 * a0:.0f} % / {100 * a1:.0f} % |")
    lines += ["", "Grosse Restfehler kommen von Tagen mit wenig Schnee am Hang und von Wolken; die Mediane zeigen den "
              "systematischen Teil. Exposition der Hangstationen ausser Lumpegna grob aus dem 250-m-Höhenmodell."]
    log(f"  k = {kb:.2f}, c = {cb:+.2f}")
    return kb, lines


# ------------------------------------------------------------------ Kennwerte
def taupunkt(ta, rh):
    """Taupunkt / Reifpunkt über Eis (Magnus), °C."""
    a, b = 22.46, 272.62
    g = np.log(np.clip(rh, 1, 100) / 100) + a * ta / (b + ta)
    return b * g / (a - g)


def kennwerte(st, e, h0, side, k):
    """Kennwerte und Sequenzen bis Stunde e (Index im Stationsarray) für die Exposition `side`."""
    w = 24 * ND
    if e < w or e >= len(st["tss"]):
        return None
    sl = slice(e - w + 1, e + 1)
    idx = np.arange(e - w + 1, e + 1)
    th = idx + h0
    asp, slp = SIDE[side]
    tf = st["tss"][sl].astype(float)
    if np.isfinite(tf[-72:]).sum() < 48:
        return None
    tf = _fuellen(tf)
    sf, sh = sw_hang(st, idx, th, asp, slp)
    x = tss_hang(tf, sf, sh, k) if slp > 0 else np.minimum(tf, 0.0)
    ta = _fuellen(st["ta"][sl].astype(float))
    rh = _fuellen(st["rh"][sl].astype(float), 80.0)
    vw = _fuellen(st["vw"][sl].astype(float), 2.0)
    hs = _fuellen(st["hs"][sl].astype(float), 0.0)
    td = taupunkt(ta, rh)
    tau = x >= -0.5
    f = {}
    # Tauen
    f["tau_h_24"], f["tau_h_72"] = float(tau[-24:].sum()), float(tau[-72:].sum())
    run = 0
    for v in tau[::-1]:
        if not v:
            break
        run += 1
    f["tau_jetzt_h"] = float(run)
    last = np.nonzero(tau)[0]
    f["h_seit_tau"] = float(len(x) - 1 - last[-1]) if len(last) else float(w)
    # Kältesumme seit dem letzten Tauen (Stefan) und Schmelzenergie der letzten Tau-Episode
    if len(last) and run == 0:
        nach = x[last[-1] + 1:]
        F = float(np.sum(np.clip(-nach, 0, None)) * 3600.0)
        j = last[-1]
        while j > 0 and tau[j - 1]:
            j -= 1
        E = float(np.sum(sh[j:last[-1] + 1]) * 3600.0)
    elif run > 0:                                       # taut gerade: keine Kruste, keine Kältesumme
        F, E = 0.0, float(np.sum(sh[len(x) - run:]) * 3600.0)
    else:                                               # in 14 Tagen nie getaut
        F, E = float(np.sum(np.clip(-x, 0, None)) * 3600.0), 0.0
    f["kaelte_Ks"], f["schmelz_J"] = F, E
    # Zyklen: Tau-Episode, danach gefroren unter -2 °C
    cyc, state = 0, 0
    zyk = np.zeros(len(x))
    for i, v in enumerate(x):
        if v >= -0.5:
            state = 1
        elif v < -2.0 and state == 1:
            cyc += 1
            state = 0
        zyk[i] = cyc
    f["zyklen_3d"] = float(zyk[-1] - zyk[-72])
    f["zyklen_7d"] = float(zyk[-1] - zyk[-168])
    f["zyklen_14d"] = float(zyk[-1])
    # Kurve
    f["tss_jetzt"], f["tss_min_18h"], f["tss_max_24h"] = float(x[-1]), float(x[-18:].min()), float(x[-24:].max())
    days = x.reshape(ND, 24)
    amp = days.max(1) - days.min(1)
    f["amp_1d"], f["amp_3d"], f["amp_7d"] = float(amp[-1]), float(amp[-3:].mean()), float(amp[-7:].mean())
    f["abkuehl_3h"] = float(np.max(x[-27:-3] - x[-24:])) if len(x) >= 27 else np.nan
    f["tss_ta_min_24h"] = float(np.min(tf[-24:] - ta[-24:]))
    f["klar_h_24"] = float(np.sum((tf[-24:] - ta[-24:]) < -5))
    reif = (tf < td) & (vw < 3.0) & ((tf - ta) < -3)
    f["reif_h_24"], f["reif_h_72"] = float(reif[-24:].sum()), float(reif[-72:].sum())
    # Gefälle obere Schneedecke: höchster Fühler mit >= 10 cm Schnee darüber
    grad = np.full(len(x), np.nan)
    for hh, key in ((100, "ts100"), (50, "ts50"), (25, "ts25")):
        ts = st[key][sl].astype(float)
        ok = np.isnan(grad) & (hs - hh >= 10) & np.isfinite(ts)
        grad[ok] = (tf[ok] - ts[ok]) / ((hs[ok] - hh) / 100.0)
    g72 = np.abs(grad[-72:])
    f["grad_h10_72"] = float(np.nansum(g72 > 10)) if np.isfinite(g72).any() else np.nan
    f["grad_mittel_72"] = float(np.nanmean(g72)) if np.isfinite(g72).any() else np.nan
    # Schnee
    f["hs_jetzt"] = float(hs[-1])
    for n_, key in ((24, "neu_24"), (72, "neu_72"), (168, "neu_168")):
        f[key] = float(max(0.0, hs[-1] - np.min(hs[-n_:])))
    gain = np.array([max(0.0, hs[i] - hs[max(0, i - 24)]) for i in range(len(hs))])
    neu = np.nonzero(gain >= 5)[0]
    f["tage_seit_neu"] = float((len(hs) - 1 - neu[-1]) / 24.0) if len(neu) else float(ND)
    # Sequenzen fürs Netz
    H = np.stack([x[-NH:], tf[-NH:], ta[-NH:], (tf - td)[-NH:], vw[-NH:], sh[-NH:] / 100.0,
                  np.nan_to_num(grad[-NH:]) / 10.0, (hs[-NH:] - hs[-1]) / 10.0], 1)
    D = np.stack([days.max(1), days.min(1), tau.reshape(ND, 24).sum(1),
                  np.nan_to_num(_nanmean_rows(np.abs(grad.reshape(ND, 24)))) / 10.0,
                  np.r_[0, np.diff(hs.reshape(ND, 24)[:, -1])], sh.reshape(ND, 24).max(1) / 100.0], 1)
    return f, H.astype(np.float32), D.astype(np.float32)


def _nanmean_rows(a):
    n = np.isfinite(a).sum(1)
    return np.where(n > 0, np.nansum(a, 1) / np.maximum(n, 1), np.nan)


def _fuellen(a, default=0.0):
    a = np.asarray(a, float).copy()
    m = np.isnan(a)
    if m.all():
        a[:] = default
        return a
    if m.any():
        i = np.where(~m, np.arange(len(a)), 0)
        np.maximum.accumulate(i, out=i)
        a = a[i]
        first = np.argmax(~m)
        a[:first] = a[first]
    return a


def zuordnen(rows, xy, data, h0, k, log=print):
    """Je Zeile: Kennwerte (zy.*), Sequenzen, Distanz / Höhe zur Station; None ohne passende Station."""
    from pyproj import Transformer
    from scipy.spatial import cKDTree
    from .auswertung import _hours
    tr = Transformer.from_crs(4326, 2056, always_xy=True)
    codes = [c for c, v in data.items() if v["s"]["typ"] == "SNOW_FLAT"]
    S = np.array([tr.transform(data[c]["s"]["lon"], data[c]["s"]["lat"]) for c in codes])
    Z = np.array([data[c]["s"]["elev"] for c in codes])
    tree = cKDTree(S)
    out = []
    for i, r in enumerate(rows):
        res = None
        if np.isfinite(xy[i, 0]):
            z = float(r["terrain"]["elev"])
            dd, jj = tree.query(xy[i], k=min(6, len(codes)), distance_upper_bound=40_000)
            for d, j in zip(np.atleast_1d(dd), np.atleast_1d(jj)):
                if not np.isfinite(d) or abs(z - Z[j]) > 800:
                    continue
                st = data[codes[j]]
                e = int(_hours(r)) - h0
                kw = kennwerte(st, e, h0, r["side"], k)
                if kw is None:
                    continue
                f, H, D = kw
                lap = LAPSE * (z - Z[j])
                for key in ("tss_jetzt", "tss_min_18h", "tss_max_24h"):
                    f[key] = min(0.0, f[key] + lap)
                H[:, :3] += lap
                D[:, :2] += lap
                f["dist_km"], f["dz_m"] = float(d / 1000), float(z - Z[j])
                res = (f, H, D, d <= 3000 and abs(z - Z[j]) <= 300)
                break
        out.append(res)
        if i % 20000 == 0:
            log(f"  Kennwerte {i}/{len(rows)}")
    log(f"  mit Station: {sum(o is not None for o in out)} von {len(rows)}; stationsnah: "
        f"{sum(1 for o in out if o and o[3])}")
    return out


# ------------------------------------------------------------------ Prozess-Regeln
def regeln(F, p):
    """F: dict name -> Array. Gibt Grobklassen-Array zurück (Reihenfolge = Vorrang der Prozesse)."""
    n = len(F["tss_jetzt"])
    lat = RHO_W * p["theta"] * L_F
    z_f = np.sqrt(2 * LAMBDA * F["kaelte_Ks"] / lat)
    z_w = np.minimum(F["schmelz_J"] / lat, 0.5)
    out = np.array(["tragfaehig"] * n, dtype=object)
    gesetzt = F["tage_seit_neu"] >= p["t_ges"]
    out[~gesetzt] = "locker_neu"
    kant = (np.nan_to_num(F["grad_h10_72"]) >= p["h_grad"]) | (F["reif_h_72"] >= 6)
    out[kant & (F["tau_h_72"] == 0)] = "locker_kantig"
    out[F["neu_72"] >= p["n_neu"]] = "locker_neu"
    kruste = (F["h_seit_tau"] <= 72) & (F["tau_jetzt_h"] == 0) & (F["neu_72"] < p["n_neu"])
    traegt = (z_f >= z_w) & (z_f >= p["z_b"])
    out[kruste & traegt] = "tragfaehig"
    out[kruste & ~traegt] = "bruechig"
    out[F["tau_jetzt_h"] >= p["h_nass"]] = "feucht"
    return out


def eiche_regeln(F, y, log=print):
    from . import pruefung as P
    best, bp = -9.0, dict(P0)
    for vals in product(*GRID.values()):
        p = dict(zip(GRID, vals))
        j = P.scores(list(y), list(regeln(F, p)))["_j"]
        if j > best:
            best, bp = j, p
    return bp


def _F(feats):
    keys = feats[0].keys()
    return {k: np.array([f.get(k, np.nan) for f in feats], float) for k in keys}


# ------------------------------------------------------------------ Vergleich
TITEL = {"stufen": "Stufenmodell (heute)", "stufen_tss": "Stufenmodell + einfache TSS",
         "stufen_zyk": "Stufenmodell + Zyklus-Kennwerte", "regeln": "Prozess-Regeln allein",
         "regeln0": "Prozess-Regeln mit Literatur-Startwerten (ungeeicht)",
         "netz": "Temperatur-Netz allein", "netz_stufen": "Mittel Temperatur-Netz + Stufenmodell + Zyklen",
         "app": "App heute (ski6 mit RF)"}


def vergleich(rows, Hs, Ds, nah, log=print, budget_min=200.0):
    from . import modell as MD
    from . import pruefung as P
    from . import schema as S
    from . import wetternetz as WN
    t0 = time.time()
    WN.LOG_KAN_H, WN.LOG_KAN_D = [], []                 # Temperatur-Kanäle nicht logarithmieren
    y = np.array([r["grob"] for r in rows], dtype=object)
    yi = np.array([S.LERN.index(v) for v in y])
    F_all = _F([r["zyklen"] for r in rows])
    A = np.stack([np.nan_to_num(F_all[k]) for k in sorted(F_all)], 1).astype(np.float32)
    St = WN._static(rows)
    pos = {id(r): i for i, r in enumerate(rows)}
    plan = [("zeit", f, tr, te) for f, tr, te in P.aufteilungen(rows)["zeit"]] + \
           [("winter", f, tr, te) for f, tr, te in P.aufteilungen(rows).get("winter", [])]
    res, gew, weg = {}, {}, []
    for name, fn, tr, te in plan:
        el = (time.time() - t0) / 60
        if res and el + el / len(res) > budget_min:
            weg.append(f"{name} {fn}")
            continue
        itr = np.array([pos[id(r)] for r in tr if MD.trainierbar(r)])
        ite = np.array([pos[id(r)] for r in te if r.get("grob") in S.LERN])
        if len(itr) < 500 or len(ite) < 100:
            continue
        trr, ter = [rows[i] for i in itr], [rows[i] for i in ite]
        Pd = {}
        for key, ohne in (("stufen", ("im.", "zy.")), ("stufen_tss", ("zy.",)), ("stufen_zyk", ("im.",))):
            m = MD.trainiere(trr, ohne=ohne)
            Pd[key] = MD.wahrscheinlichkeiten(m, ter)
        Ftr = {k: v[itr] for k, v in F_all.items()}
        Fte = {k: v[ite] for k, v in F_all.items()}
        p = eiche_regeln(Ftr, y[itr])
        gew[(name, fn)] = p
        Pd["regeln"] = np.eye(len(S.LERN))[[S.LERN.index(c) for c in regeln(Fte, p)]]
        Pd["regeln0"] = np.eye(len(S.LERN))[[S.LERN.index(c) for c in regeln(Fte, P0)]]
        blocks = sorted({(r["season"], P._block(r)[0]) for r in trr})
        rank = {b: i for i, b in enumerate(blocks)}
        vm = np.array([rank[(r["season"], P._block(r)[0])] % 5 == 4 for r in trr])
        if vm.sum() < 50:
            vm = np.random.default_rng(0).random(len(trr)) < 0.15
        Pd["netz"], info = WN._netz_proba((Hs[itr], Ds[itr], A[itr], St[itr], yi[itr]),
                                          (Hs[ite], Ds[ite], A[ite], St[ite]), vm, log)
        g = Pd["stufen_zyk"] / Pd["stufen_zyk"].sum(1, keepdims=True)
        Pd["netz_stufen"] = (g + Pd["netz"]) / 2
        mp, ov = P.fit_mapping(trr, "ski6")
        Pd["app"] = np.eye(len(S.LERN))[[S.LERN.index(mp.get(r.get("ski6"), ov)) for r in ter]]
        lab = np.array(S.LERN, dtype=object)
        yt = y[ite]
        nm = nah[ite]
        res[(name, fn)] = {"n": len(ite), "n_nah": int(nm.sum()), "_netz": info}
        for kk, v in Pd.items():
            pr = lab[v.argmax(1)]
            res[(name, fn)][kk] = P.scores(list(yt), list(pr))
            res[(name, fn)][kk + "_nah"] = P.scores(list(yt[nm]), list(pr[nm])) if nm.sum() >= 50 else None
        if name == "zeit":
            ref = list(lab[Pd["stufen"].argmax(1)])
            res[(name, fn)]["_ci"] = {kk: P.bootstrap(ter, ref, list(lab[v.argmax(1)]), n=300)
                                      for kk, v in Pd.items() if kk != "stufen"}
        log(f"  {name} {fn}: " + ", ".join(f"{kk} {res[(name, fn)][kk]['_j']:+.3f}" for kk in Pd))
    return res, gew, weg


def bericht(res, gew, weg, k_lines, n_rows, n_nah, profil_lines, out: Path):
    from . import pruefung as P
    from . import schema as S
    L = ["# Oberflächentemperatur-Verlauf: Frost-Tau-Zyklen, Prozess-Regeln, Temperatur-Netz", "",
         "Nur Kennzahlen. Ziele mit IMIS-Schneestation ≤ 40 km / ≤ 800 m: " f"{n_rows}; davon stationsnah "
         f"(≤ 3 km, ≤ 300 m): {n_nah}. Treffer − Fehlalarm, Mittel über die Klassen.", "",
         "## Übersicht", "", "| Lerner | Zeit | Winter | Winter: schlechtester | stationsnah (Zeit) | "
         "Unterschied zum Stufenmodell (Zeit A, B) |", "|---|---:|---:|---:|---:|---:|"]
    for kk, t in TITEL.items():
        z = [v[kk]["_j"] for (n, _), v in res.items() if n == "zeit" and kk in v]
        w = [v[kk]["_j"] for (n, _), v in res.items() if n == "winter" and kk in v]
        zn = [v[kk + "_nah"]["_j"] for (n, _), v in res.items() if n == "zeit" and v.get(kk + "_nah")]
        ci = [v["_ci"][kk] for (n, _), v in res.items() if n == "zeit" and kk in v.get("_ci", {})]
        L.append(f"| {t} | {P._s(np.mean(z) if z else np.nan)} | {P._s(np.mean(w) if w else np.nan)} | "
                 f"{P._s(min(w) if w else np.nan)} | {P._s(np.mean(zn) if zn else np.nan)} | "
                 + (", ".join(f"[{P._s(a)}, {P._s(b)}]" for a, b in ci) or "–") + " |")
    L += ["", "## Je Klasse (Zeit-Folds, Mittel)", "", "| Lerner | " + " | ".join(S.GROB_DE[c] for c in S.LERN) + " |",
          "|---|" + "---:|" * len(S.LERN)]
    for kk, t in TITEL.items():
        vals = [np.nanmean([v[kk][c]["j"] for (n, _), v in res.items() if n == "zeit" and kk in v]) for c in S.LERN]
        L.append(f"| {t} | " + " | ".join(P._s(x) for x in vals) + " |")
    L += ["", "## Je Fold", "", "| Fold | Test | stationsnah | " + " | ".join(TITEL.values()) + " |",
          "|---|---:|---:|" + "---:|" * len(TITEL)]
    for (n, f), v in res.items():
        L.append(f"| {n} {f} | {v['n']} | {v['n_nah']} | " + " | ".join(P._s(v[k]["_j"]) if k in v else "–" for k in TITEL) + " |")
    L += ["", "## Prozess-Regeln: Literatur-Startwerte und geeichte Werte (nur Training)", "",
          "| Grösse | Bedeutung | Startwert | geeicht (je Fold) |", "|---|---|---:|---|"]
    for k_ in P0:
        L.append(f"| {k_} | {HERKUNFT[k_]} | {P0[k_]} | " + ", ".join(f"{f}: {g[k_]}" for (_, f), g in gew.items()) + " |")
    L += ["", f"Wärmeleitfähigkeit λ = {LAMBDA:.2f} W/(m K) (Sturm et al. 1997, ρ = {RHO_S:.0f} kg/m³), "
          f"Schmelzwärme {L_F / 1000:.0f} kJ/kg.", "", "## Übertragung Flachfeld -> Hang (Schritt 2)", ""] + k_lines
    if profil_lines:
        L += ["", "## Prüfung an SLF-Profilen nahe an Stationen", ""] + profil_lines
    if weg:
        L += ["", "Ausgelassen (Zeitbudget): " + ", ".join(weg)]
    nets = sorted({v["_netz"] for v in res.values()})
    L += ["", "Temperatur-Netz: " + "; ".join(nets[:3]), "", "Quelle Messungen: SLF IMIS, CC BY 4.0.", ""]
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "stufen_tss_zyklen.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ Profile
def profil_pruefung(paths, data, h0, k, p, log=print):
    """Profile ≤ 3 km / ≤ 300 m von einer Station: Gefriertiefe (Stefan) und Regel-Klasse gegen Profil."""
    import glob
    import json
    from pyproj import Transformer
    from scipy.spatial import cKDTree
    from . import schema as S
    files = sorted({f for pat in paths for f in glob.glob(pat)})
    if not files:
        return []
    tr = Transformer.from_crs(4326, 2056, always_xy=True)
    codes = [c for c, v in data.items() if v["s"]["typ"] == "SNOW_FLAT"]
    St = np.array([tr.transform(data[c]["s"]["lon"], data[c]["s"]["lat"]) for c in codes])
    Z = np.array([data[c]["s"]["elev"] for c in codes])
    tree = cKDTree(St)
    rec = []
    for f in files:
        for line in open(f, encoding="utf-8"):
            pr = json.loads(line)
            if not pr.get("t") or pr.get("lat") is None or not pr.get("layers"):
                continue
            E, N = tr.transform(pr["lon"], pr["lat"])
            d, j = tree.query([E, N], k=1)
            if d > 3000 or pr.get("elev") is None or abs(pr["elev"] - Z[j]) > 300:
                continue
            t = datetime.fromisoformat(pr["t"][:16]).replace(tzinfo=timezone.utc)
            e = int((t - EPOCH).total_seconds() // 3600) - h0
            side = "flat" if (pr.get("slope") or 0) < 10 else ("north" if (pr.get("aspect") or 0) % 360 >= 270
                                                               or (pr.get("aspect") or 0) % 360 < 90 else "south")
            kw = kennwerte(data[codes[j]], e, h0, side, k)
            if kw is None:
                continue
            g_obs, _ = S.profil_grob(pr["layers"], pr.get("hs"))
            L = list(reversed(pr["layers"]))
            crust = 0.0
            for x in L[:4]:
                if S._hard(x):
                    crust += S._thick(x)
                elif crust > 0:
                    break
            rec.append((kw[0], g_obs, crust))
    if not rec:
        return ["Keine Profile nahe an Stationen gefunden."]
    F = _F([r[0] for r in rec])
    lat = RHO_W * p["theta"] * L_F
    z_f = np.sqrt(2 * LAMBDA * F["kaelte_Ks"] / lat) * 100
    pred = regeln(F, p)
    obs = np.array([r[1] for r in rec], dtype=object)
    crust = np.array([r[2] for r in rec])
    kr = (F["h_seit_tau"] <= 72) & (F["tau_jetzt_h"] == 0)
    L_ = [f"Profile ≤ 3 km / ≤ 300 m von einer Schneestation: {len(rec)}.", ""]
    if kr.sum() >= 10:
        c_ = crust[kr]
        r_ = np.corrcoef(z_f[kr], c_)[0, 1] if np.std(c_) > 0 else np.nan
        L_ += [f"- Nach Tauen in den letzten 72 h ({int(kr.sum())} Profile): Gefriertiefe nach Stefan im Median "
               f"{np.median(z_f[kr]):.0f} cm, beobachtete Kruste oben im Median {np.median(c_):.0f} cm, "
               f"Korrelation {r_:.2f}."]
    ok = np.isin(obs, S.LERN)
    if ok.sum():
        L_.append(f"- Klasse der Prozess-Regeln = Profil-Klasse: {100 * np.mean(pred[ok] == obs[ok]):.0f} % "
                  f"(n = {int(ok.sum())}); Verteilung Profil: "
                  + ", ".join(f"{S.GROB_DE[c]} {n}" for c, n in Counter(obs[ok]).most_common()))
        for c in ("tragfaehig", "bruechig", "feucht"):
            m = obs[ok] == c
            if m.sum() >= 5:
                L_.append(f"  - {S.GROB_DE[c]}: {100 * np.mean(pred[ok][m] == c):.0f} % getroffen (n = {int(m.sum())})")
    return L_


# ------------------------------------------------------------------ Einstieg
def test(rows, out: Path, cache: Path, profile=(), log=print, budget_min=200.0):
    from . import schema as S
    from .auswertung import koordinaten
    from .imis_tss import zuordnen as zuordnen_tss
    rows = [r for r in rows if r.get("grob") in S.LERN]
    seasons = sorted({r["season"] for r in rows})
    t0 = datetime(seasons[0], 8, 1, tzinfo=timezone.utc)
    t1 = datetime(seasons[-1] + 1, 7, 1, tzinfo=timezone.utc)
    data, h0 = lade(cache, t0, t1, log)
    k, k_lines = eiche_k(data, h0, log)
    xy = koordinaten(rows, log)
    zz = zuordnen(rows, xy, data, h0, k, log)
    keep = [i for i, z in enumerate(zz) if z is not None]
    rows = [dict(rows[i], zyklen=zz[i][0]) for i in keep]
    Hs = np.stack([zz[i][1] for i in keep])
    Ds = np.stack([zz[i][2] for i in keep])
    nah = np.array([bool(zz[i][3]) for i in keep])
    # einfache TSS-Merkmale wie im ersten Test (für den Vergleich), aus denselben Stationsdaten
    d2 = {c: (v["s"], v["tss"], v["ta"]) for c, v in data.items() if v["s"]["typ"] == "SNOW_FLAT"}
    for r, f in zip(rows, zuordnen_tss(rows, xy[keep], d2, h0, log)):
        if f is not None:
            r["imis"] = f
    res, gew, weg = vergleich(rows, Hs, Ds, nah, log, budget_min)
    p_med = {k_: sorted(g[k_] for g in gew.values())[len(gew) // 2] for k_ in P0} if gew else P0
    profil_lines = profil_pruefung(profile, data, h0, k, p_med, log) if profile else []
    bericht(res, gew, weg, k_lines, len(rows), int(nah.sum()), profil_lines, out)
