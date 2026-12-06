#!/usr/bin/env python3
"""SLF-Beobachterprofile eines Zeitraums holen und Schicht für Schicht lesen.

Nutzt den Parser des Modells (snow-mapper-v17: variant_a/slf_profiles.py) und liest
zusätzlich pro Schicht, was jener nicht braucht: Korngrösse E (mm), gemessene Dichte
rho (kg/m³) und die Schwachstellen-Sterne (Nieten); dazu die mittlere Dichte und das
SWE aus dem Kopf.

Quelle: WSL-Institut für Schnee- und Lawinenforschung SLF (Schneeprofile der
SLF-Beobachter, snow-maps-sds.slf.ch). Die PDFs und die gelesenen Profile bleiben im
Cache bzw. lokal; veröffentlicht werden nur abgeleitete Kennzahlen.

  python hindcast/sds_profiles.py --model-dir ../snow-mapper-v17 \
      --start 2025-09-01 --end 2026-07-01 --cache data/sds --out data/profiles_2025.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

BASE = "https://snow-maps-sds.slf.ch/public/sds"
UA = "snow-mapper-research/1.0 (+https://github.com/gianio/snow-research-2)"
DELAY_S = 1.0          # zwischen zwei Requests; öffentlicher Dienst


def _sp(model_dir):
    sys.path.insert(0, str(Path(model_dir).resolve()))
    from variant_a import slf_profiles
    return slf_profiles


def _range_mm(s):
    """'0.5 - 1' -> 0.75, '2' -> 2.0, sonst None."""
    v = [float(x.replace(",", ".")) for x in re.findall(r"\d+(?:[.,]\d+)?", s or "")]
    return round(sum(v) / len(v), 3) if v and len(v) <= 2 else None


def extras(sp, texts):
    """Pro Tabellenzeile (unten -> oben, wie parse_layers): E, rho, Nieten; plus Kopf."""
    head = {}
    for t in sorted((t for t in texts if not t[5] and t[4] in ("θ", "F", "E", "R", "ρ")),
                    key=lambda t: (-t[1], t[0])):
        head.setdefault(t[4], ((t[0] + t[2]) / 2, (t[1] + t[3]) / 2))
    out = {"rows": [], "mean_density": None, "swe": None}
    for t in texts:
        m = re.search(r"Mittl\. Dichte:\s*([\d.]+)", t[4] or "")
        if m:
            out["mean_density"] = float(m.group(1))
        m = re.search(r"SWE:\s*([\d.]+)", t[4] or "")
        if m:
            out["swe"] = float(m.group(1))
    if "R" not in head:
        return out
    top_y = head["R"][1] - 4
    rows = sorted([t for t in texts if t[5] and t[3] < top_y], key=lambda t: t[1])
    x_r = head["R"][0]
    for t in rows:
        yc = (t[1] + t[3]) / 2

        def near(cx, width, pred):
            c = [u for u in texts if not u[5] and abs((u[0] + u[2]) / 2 - cx) <= width
                 and abs((u[1] + u[3]) / 2 - yc) <= 5 and u[1] < top_y and pred(u[4])]
            return min(c, key=lambda u: abs((u[1] + u[3]) / 2 - yc)) if c else None

        e = near(head["E"][0], 30, lambda s: re.search(r"\d", s or "")) if "E" in head else None
        rho = near(head["ρ"][0], 14, lambda s: re.fullmatch(r"\d{2,3}", s or "")) if "ρ" in head else None
        # Sterne rechts der R-Spalte, auf Höhe der Zeile (leicht darunter gezeichnet)
        stars = [u for u in texts if not u[5] and u[0] > x_r + 10 and set((u[4] or "").replace(" ", "")) == {"*"}
                 and -8 <= yc - (u[1] + u[3]) / 2 <= 6]
        out["rows"].append({
            "e_mm": _range_mm(e[4]) if e else None,
            "rho": float(rho[4]) if rho else None,
            "nieten": sum(u[4].count("*") for u in stars) if stars else 0,
        })
    return out


def obs_temps(sp, texts, polys):
    import numpy as np
    """Gemessene Schneetemperaturen [(Höhe cm, °C)] aus den gefüllten Punkten über der
    Temperaturachse (Beschriftung -20 ... 0 unter der Grafik). [] wenn nicht lesbar."""
    ax = sp._axis(texts)
    if not ax:
        return []
    lab = [((t[0] + t[2]) / 2, (t[1] + t[3]) / 2, float(t[4])) for t in texts
           if not t[5] and re.fullmatch(r"-?\d{1,2}", (t[4] or "").strip())]
    rows = {}
    for x, y, v in lab:
        rows.setdefault(round(y / 3), []).append((x, v))
    best = None
    for k, r in rows.items():
        vs = [v for _, v in r]
        if len(r) >= 4 and 0.0 in vs and min(vs) < 0 and max(vs) <= 0:
            if best is None or len(r) > len(best[1]):
                best = (k, r)
    if not best:
        return []
    xs, vs = np.array([x for x, _ in best[1]]), np.array([v for _, v in best[1]])
    a_t, b_t = np.polyfit(xs, vs, 1)
    if np.max(np.abs(a_t * xs + b_t - vs)) > 0.3:
        return []
    x_lo, x_hi = xs.min() - 4, xs.max() + 4
    a, b = ax
    out = []
    for filled, pts in polys:
        if not filled or len(pts) < 8:
            continue
        px, py = [p[0] for p in pts], [p[1] for p in pts]
        if max(px) - min(px) > 5 or max(py) - min(py) > 5:
            continue
        cx, cy = (max(px) + min(px)) / 2, (max(py) + min(py)) / 2
        if not (x_lo <= cx <= x_hi):
            continue
        out.append((round(a * cy + b, 1), round(float(a_t * cx + b_t), 1)))
    out = sorted(set(out))
    return out


def header_obs(texts):
    """Lufttemperatur [°C] und Bewölkung (Text) aus dem Kopf, sofern eingetragen."""
    air, cloud = None, None
    for t in texts:
        s_ = (t[4] or "").strip()
        m = re.match(r"Lufttemp\.?:\s*(-?\d+(?:[.,]\d+)?)", s_)
        if m:
            air = float(m.group(1).replace(",", "."))
        m = re.match(r"Bewölkung:\s*(\S.*)", s_)
        if m:
            cloud = m.group(1).strip()
    return air, cloud


def read_profile(sp, data, pid, meta=None):
    p = sp.parse_pdf(data, pid, meta)
    texts, polys = sp.pdf_items(data)
    ex = extras(sp, texts)
    try:
        temps = obs_temps(sp, texts, polys)
    except Exception:                                   # Temperaturen sind Zusatz, nie ein Abbruchgrund
        temps = []
    air_t, cloud_obs = header_obs(texts)
    layers = []
    for i, L in enumerate(p.layers):
        x = ex["rows"][i] if i < len(ex["rows"]) and len(ex["rows"]) == len(p.layers) else {}
        layers.append({"bottom": L.bottom, "top": L.top, "form": L.form, "form2": L.form2,
                       "crust": L.crust, "hardness": L.hardness, "wet": L.wet,
                       "e_mm": x.get("e_mm"), "rho": x.get("rho"), "nieten": x.get("nieten")})
    cat, pw = sp.observed(p) if p.layers or p.hs is not None else (None, None)
    return {"id": pid, "t": p.t.isoformat() if p.t else None, "lat": p.lat, "lon": p.lon,
            "elev": p.elev, "aspect": p.aspect, "slope": p.slope, "hs": p.hs, "place": p.place,
            "kind": p.kind, "scaled": p.scaled, "mean_density": ex["mean_density"],
            "swe": ex["swe"], "surface": cat, "powder_cm": pw, "layers": layers,
            "temps": temps, "air_t": air_t, "cloud_obs": cloud_obs}


LAYER_COLS = ["id", "t", "lat", "lon", "elev", "aspect", "slope", "hs", "kind", "place", "scaled",
              "mean_density", "swe", "surface", "layer", "bottom", "top", "form", "form2", "crust",
              "hardness", "wet", "e_mm", "rho", "nieten"]


def write_layers_csv(recs, path):
    """Eine Zeile pro Schicht (unten -> oben), Kopfdaten des Profils wiederholt."""
    import csv
    with open(path, "w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=LAYER_COLS)
        w.writeheader()
        for r in recs:
            head = {k: r.get(k) for k in LAYER_COLS if k in r}
            for i, L in enumerate(r["layers"] or [{}]):
                w.writerow({**head, "layer": i if r["layers"] else None, **L})


def stats(recs, n_listed, n_bad, n_new):
    from collections import Counter
    n = len(recs)
    return {"listed": n_listed, "read": n, "failed": n_bad, "pdf_downloaded": n_new,
            "with_layers": sum(bool(r["layers"]) for r in recs),
            "heights_from_drawing": sum(bool(r["scaled"]) for r in recs),
            "with_layer_density": sum(any(L.get("rho") for L in r["layers"]) for r in recs),
            "with_mean_density": sum(r.get("mean_density") is not None for r in recs),
            "with_grain_size": sum(any(L.get("e_mm") for L in r["layers"]) for r in recs),
            "with_aspect": sum(r.get("aspect") is not None for r in recs),
            "layers_total": sum(len(r["layers"]) for r in recs),
            "kind": dict(Counter(r.get("kind") or "?" for r in recs)),
            "surface": dict(Counter(r.get("surface") or "?" for r in recs)),
            "month": dict(sorted(Counter((r.get("t") or "?")[:7] for r in recs).items()))}


def fetch_all(start, end, cache: Path, out: Path, model_dir, max_n=None, layers_csv=None, stats_out=None):
    import requests
    sp = _sp(model_dir)
    cache.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.headers["User-Agent"] = UA
    # Metadaten: der Endpunkt liefert 7 Tage bis Datum -> in 7-Tage-Schritten
    meta, d = {}, end
    while d >= start:
        f = cache / f"meta_{d:%Y-%m-%d}.json"
        if f.exists():
            feats = json.loads(f.read_text())
        else:
            r = s.get(f"{BASE}/map/SDS7D/v2/{d:%Y-%m-%d}/geojson", timeout=60)
            r.raise_for_status()
            feats = r.json().get("features", [])
            f.write_text(json.dumps(feats))
            time.sleep(DELAY_S)
        for ft in feats:
            p = ft.get("properties") or {}
            c = (ft.get("geometry") or {}).get("coordinates") or [None, None]
            if p.get("id") and c[0] is not None:
                meta[p["id"]] = {"t": p.get("obsDate"), "lon": c[0], "lat": c[1], "kind": p.get("type")}
        d -= timedelta(days=7)
    ids = sorted(meta, key=lambda k: meta[k]["t"] or "")
    ids = [k for k in ids if start.isoformat() <= (meta[k]["t"] or "")[:10] <= end.isoformat()]
    if max_n:
        ids = ids[:max_n]
    print(f"{len(ids)} Profile {start}..{end}", file=sys.stderr)
    n_new = n_bad = n_down = 0
    recs = []
    with open(out, "w", encoding="utf-8") as fo:
        for k, pid in enumerate(ids, 1):
            f = cache / f"{pid}.pdf"
            if not (f.exists() and f.stat().st_size > 1000):
                if n_down >= 5:                          # Server nicht erreichbar: nur noch Cache
                    n_bad += 1
                    continue
                r = None
                for attempt in range(3):                 # Zeitüberschreitung: nochmals, dann überspringen
                    try:
                        r = s.get(f"{BASE}/profile/v2/{pid}/de/pdf", timeout=90)
                        break
                    except requests.RequestException as e:
                        print(f"  {pid}: {type(e).__name__} (Versuch {attempt + 1})", file=sys.stderr)
                        time.sleep(10 * (attempt + 1))
                time.sleep(DELAY_S)
                if r is None:
                    n_down += 1
                    n_bad += 1
                    if n_down == 5:
                        print("  SLF-Server antwortet nicht: ab hier nur Profile aus dem Cache", file=sys.stderr)
                    continue
                n_down = 0
                if not r.ok or not r.content.startswith(b"%PDF"):
                    n_bad += 1
                    continue
                f.write_bytes(r.content)
                n_new += 1
            m = meta[pid]
            try:
                t = datetime.fromisoformat(m["t"].replace("Z", "+00:00")).replace(tzinfo=None)
                rec = read_profile(sp, f.read_bytes(), pid,
                                   {"t": t, "lat": m["lat"], "lon": m["lon"], "kind": m["kind"]})
            except Exception as e:                       # ein kaputtes PDF stoppt nicht alles
                print(f"  {pid}: {type(e).__name__}: {e}", file=sys.stderr)
                n_bad += 1
                continue
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            recs.append(rec)
            if k % 100 == 0:
                print(f"  {k}/{len(ids)} ({n_new} neu geladen)", file=sys.stderr)
    print(f"fertig: {len(ids) - n_bad} gelesen, {n_bad} fehlerhaft, {n_new} PDFs neu", file=sys.stderr)
    if layers_csv:
        write_layers_csv(recs, layers_csv)
    if stats_out:
        Path(stats_out).write_text(json.dumps(stats(recs, len(ids), n_bad, n_new), indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="Checkout von snow-mapper-v17")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--cache", default="data/sds")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max", type=int, help="höchstens so viele Profile (Test)")
    ap.add_argument("--layers-csv", help="zusätzlich eine Zeile pro Schicht als CSV")
    ap.add_argument("--stats", help="Kontrollzahlen als JSON")
    a = ap.parse_args()
    fetch_all(datetime.strptime(a.start, "%Y-%m-%d").date(), datetime.strptime(a.end, "%Y-%m-%d").date(),
              Path(a.cache), Path(a.out), a.model_dir, a.max, a.layers_csv, a.stats)
