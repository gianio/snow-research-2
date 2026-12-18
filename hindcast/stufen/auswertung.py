"""Auswertungen zum Stufenmodell: Abdeckung, Forcing-Test (Meldungen nachführen), weitere Einsichten.

Alle Vorhersagen sind «out of fold»: jede Zeile wird von einem Modell vorhergesagt, das ihren 2-Wochen-Block
nicht gesehen hat (Zeit-Aufteilung wie in pruefung.py).

Öffentlich (Markdown): nur Anzahlen und Kennzahlen je Region (16 grosse Regionen), Höhe, Exposition, Monat,
Winter, Klasse. Die Karte (10-km-Zellen) nur als HTML, das der Workflow verschlüsselt.

Orte: Die Zeilen enthalten keine Koordinaten, nur eine Kennung der 50-m-Zelle. Die Koordinaten kommen im
Rechenschritt aus den SF-Secrets (gleiche Kennung wie kombi.py) und verlassen ihn nur verschlüsselt.

Forcing-Test (Stufe 4, Vorschlag): Für jedes Ziel werden die Meldungen davor (bis 72 h, bis 30 km) gesammelt,
nicht aber die eigene Meldung und nicht die gleiche 50-m-Zelle. Jede Meldung zählt mit
    w = exp(-Distanz/D) · exp(-|Höhenunterschied|/Z) · exp(-Alter/T) · (1, wenn gleiche Exposition, sonst s)
und verschiebt die Wahrscheinlichkeiten des Modells:  log P'(k) = log P(k) + a · Σ w [Meldung = k].
D, Z, T, s, a werden auf der einen Hälfte (Fold) gewählt und auf der anderen geprüft.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np

from . import merkmale as M
from . import modell as MD
from . import pruefung as P
from . import schema as S

K = len(S.LERN)
LERN = np.array(S.LERN, dtype=object)
MAX_KM, MAX_H = 30.0, 72.0
GRID = {"D": (2.0, 5.0, 10.0, 20.0), "Z": (150.0, 300.0, 600.0, 1200.0), "T": (6.0, 24.0, 48.0),
        "s": (0.3, 1.0), "a": (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)}
GRUPPEN = {"va.": "SNOWPACK (Variante A)", "st.": "snowclass-Zustand", "fo.": "Geländeformen",
           "ge.": "Gelände der Zelle", "kx.": "Exposition, Monat, Stunde", "kl.": "Klassen der alten Modelle"}


# ------------------------------------------------------------------ Grundlagen
def _hours(r):
    d = datetime.strptime(r["date"], "%Y-%m-%d")
    return (d - datetime(2000, 1, 1)).days * 24.0 + float(r.get("hour") or 0)


def koordinaten(rows, log=print):
    """(n, 2) LV95-Mitte der 50-m-Zelle je Zeile aus den SF-Secrets; Testzeilen können _E/_N mitbringen."""
    out = {}
    try:
        from pyproj import Transformer
        from . import quellen as Q
        tr = Transformer.from_crs(4326, 2056, always_xy=True)
        for z in Q.sf(None):
            E, N = tr.transform(z.lon, z.lat)
            lid = f"{int(E // 50)}_{int(N // 50)}"
            out[hashlib.sha1(lid.encode()).hexdigest()[:10]] = ((int(E // 50) + 0.5) * 50, (int(N // 50) + 0.5) * 50)
    except SystemExit:
        log("  keine SF-Secrets: Koordinaten nur aus den Zeilen")
    except Exception as e:                             # noqa: BLE001
        log(f"  Koordinaten nicht lesbar ({type(e).__name__})")
    xy = np.full((len(rows), 2), np.nan)
    for i, r in enumerate(rows):
        if r.get("_E") is not None:
            xy[i] = (r["_E"], r["_N"])
        elif r.get("loc") in out:
            xy[i] = out[r["loc"]]
    return xy


def oof(rows, ohne=(), log=print):
    """Out of fold über die Zeit-Aufteilung: Wahrscheinlichkeiten (n, K), App-Vorhersage, Fold je Zeile."""
    idx = {id(r): i for i, r in enumerate(rows)}
    Pm = np.full((len(rows), K), np.nan)
    app = np.array([None] * len(rows), dtype=object)
    fold = np.array([""] * len(rows), dtype=object)
    for fname, tr, te in P.aufteilungen(rows)["zeit"]:
        te = [r for r in te if r.get("grob") in S.LERN]
        model = MD.trainiere(tr, ohne=ohne)
        ii = [idx[id(r)] for r in te]
        Pm[ii] = MD.wahrscheinlichkeiten(model, te)
        mp, ov = P.fit_mapping(tr, "ski6")
        app[ii] = [mp.get(r.get("ski6"), ov) for r in te]
        fold[ii] = fname
        log(f"  OOF {fname}{' ohne ' + ','.join(ohne) if ohne else ''}: {len(te)} Testzeilen")
    return Pm, app, fold


def _pred(Pm):
    return LERN[np.nanargmax(np.nan_to_num(Pm, nan=-1.0), axis=1)]


def _j(y, p):
    return P.scores(list(y), list(p))["_j"]


# ------------------------------------------------------------------ Abdeckung
def _band(z):
    for lo, hi in ((0, 1500), (1500, 2000), (2000, 2500), (2500, 3000)):
        if z < hi:
            return f"{lo}–{hi} m"
    return "> 3000 m"


def _tab_gruppen(rows, y, pst, papp, key_fn, titel, mind=30):
    g = defaultdict(list)
    for i, r in enumerate(rows):
        g[key_fn(r)].append(i)
    L = [f"### {titel}", "", "| | Ziele | Stufenmodell | App | " + " | ".join(S.GROB_DE[c] for c in S.LERN) + " |",
         "|---|---:|---:|---:|" + "---:|" * K]
    for k in sorted(g):
        ii = np.array(g[k])
        yy = y[ii]
        cnt = Counter(yy)
        if len(ii) < mind:
            L.append(f"| {k} | {len(ii)} | (zu wenig) | | " + " | ".join(str(cnt.get(c, 0)) for c in S.LERN) + " |")
            continue
        cells = []
        for c in S.LERN:
            m = yy == c
            cells.append(f"{cnt.get(c, 0)} · {100 * float((pst[ii][m] == c).mean()):.0f} %" if m.sum() >= 10
                         else f"{cnt.get(c, 0)}")
        L.append(f"| {k} | {len(ii)} | {P._s(_j(yy, pst[ii]))} | {P._s(_j(yy, papp[ii]))} | " + " | ".join(cells) + " |")
    L += ["", "Spalten je Klasse: Anzahl Meldungen · davon vom Stufenmodell getroffen. Stufenmodell / App: "
          "Treffer − Fehlalarm.", ""]
    return L


def _lv95_to_wgs(E, N):
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(2056, 4326, always_xy=True).transform(E, N)
    return lat, lon


def _relevante_zellen(km=10):
    """10-km-Zellen der Schweiz mit Gelände über 1500 m (DEM der App, 250 m, Zeile 0 = Norden)."""
    try:
        from variant_a import subregions
        ng = subregions.load_national_grid()
        z = ng.elevation
        ny, nx = z.shape
        step = max(1, int(km * 1000 / ng.cs))
        rel = set()
        for y0 in range(0, ny, step):
            for x0 in range(0, nx, step):
                blk = z[y0:y0 + step, x0:x0 + step]
                if np.isfinite(blk).any() and np.nanmax(blk) >= 1500:
                    E = ng.xll + 2_000_000 + (x0 + step / 2) * ng.cs
                    N = ng.yll + 1_000_000 + (ny - y0 - step / 2) * ng.cs
                    rel.add((int(E // (km * 1000)), int(N // (km * 1000))))
        return rel
    except Exception:                                  # noqa: BLE001
        return None


def abdeckung(rows, xy, y, pst, papp):
    ok = ~np.isnan(xy[:, 0])
    L = ["## Abdeckung: wo die Meldungen liegen und wie gut das Modell dort ist", "",
         f"Ziele (Meldung × Exposition) mit allen Karten: {len(rows)}; mit Ort: {int(ok.sum())}; "
         f"Orte (50-m-Zellen): {len({r['loc'] for r in rows})}; Meldetage: "
         f"{len({(r['season'], r['date']) for r in rows})}.", "",
         "Gesamt: Stufenmodell " + P._s(_j(y, pst)) + ", App " + P._s(_j(y, papp)) + " (Treffer − Fehlalarm).", ""]
    cells = Counter((int(xy[i, 0] // 10000), int(xy[i, 1] // 10000)) for i in np.nonzero(ok)[0])
    rel = _relevante_zellen()
    if cells:
        L += ["### 10-km-Zellen", "", "| Ziele je Zelle | Zellen |", "|---|---:|"]
        for lo, hi in ((1, 10), (10, 50), (50, 200), (200, 10 ** 9)):
            L.append(f"| {lo}–{hi - 1 if hi < 10 ** 9 else '…'} | {sum(1 for v in cells.values() if lo <= v < hi)} |")
        if rel:
            cov = len(set(cells) & rel)
            cov10 = len({c for c, v in cells.items() if v >= 10} & rel)
            L += ["", f"Alpine 10-km-Zellen der Schweiz (Gelände über 1500 m): {len(rel)}; davon mit mind. 1 Ziel: "
                  f"{cov} ({100 * cov / len(rel):.0f} %), mit mind. 10 Zielen: {cov10} ({100 * cov10 / len(rel):.0f} %)."]
        L.append("")
    reg = defaultdict(list)
    for i, r in enumerate(rows):
        if r.get("region") is not None and ok[i]:
            reg[r["region"]].append(i)
    centers = {}
    for g, ii in reg.items():
        lat, lon = _lv95_to_wgs(float(np.mean(xy[ii, 0])), float(np.mean(xy[ii, 1])))
        centers[g] = f"{lat:.1f}° N {lon:.1f}° E"
    L += _tab_gruppen(rows, y, pst, papp, lambda r: f"Region {int(r.get('region', -1)):02d} ({centers.get(r.get('region'), '?')})",
                      "Je Region (16 Regionen der Wetterpunkte; Schwerpunkt gerundet)")
    L += _tab_gruppen(rows, y, pst, papp, lambda r: _band(r["terrain"]["elev"]), "Je Höhe (Zelle)")
    L += _tab_gruppen(rows, y, pst, papp, lambda r: {"north": "Nord", "south": "Süd", "flat": "flach"}[r["side"]],
                      "Je Exposition der Meldung")
    L += _tab_gruppen(rows, y, pst, papp, lambda r: f"{r['month']:02d}", "Je Monat")
    L += _tab_gruppen(rows, y, pst, papp, lambda r: f"{r['season']}/{(r['season'] + 1) % 100:02d}", "Je Winter")
    return L


def karte_html(rows, xy, y, pst, papp, out: Path):
    """10-km-Zellen: Anzahl, Klassen, Treffer Stufenmodell / App (nur verschlüsselt veröffentlichen)."""
    from pyproj import Transformer
    tr = Transformer.from_crs(2056, 4326, always_xy=True)
    g = defaultdict(list)
    for i in np.nonzero(~np.isnan(xy[:, 0]))[0]:
        g[(int(xy[i, 0] // 10000), int(xy[i, 1] // 10000))].append(i)
    feats = []
    for (ex, ny), ii in g.items():
        (lo0, la0), (lo1, la1) = tr.transform(ex * 1e4, ny * 1e4), tr.transform((ex + 1) * 1e4, (ny + 1) * 1e4)
        yy = y[ii]
        feats.append({"b": [[la0, lo0], [la1, lo1]], "n": len(ii), "orte": len({rows[i]["loc"] for i in ii}),
                      "tage": len({(rows[i]["season"], rows[i]["date"]) for i in ii}),
                      "k": {c: int((yy == c).sum()) for c in S.LERN},
                      "st": float((pst[ii] == yy).mean()), "app": float((papp[ii] == yy).mean())})
    html = KARTE.replace("__DATA__", json.dumps(feats)).replace("__KL__", json.dumps(S.GROB_DE, ensure_ascii=False))
    (out / "abdeckung_karte.html").write_text(html, encoding="utf-8")


KARTE = """<!DOCTYPE html><html lang="de"><head><meta charset="utf-8"><title>Abdeckung SF-Meldungen</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>body{margin:0;font:14px system-ui}#m{position:absolute;top:44px;bottom:0;width:100%}
#bar{height:44px;display:flex;gap:8px;align-items:center;padding:0 10px;background:#f6f6f6}
.lg{position:absolute;bottom:20px;left:10px;z-index:999;background:#fff;padding:6px 8px;border-radius:6px;font-size:12px}</style>
</head><body><div id="bar"><b>Abdeckung SF (10-km-Zellen, vertraulich)</b>
<select id="ly"><option value="n">Anzahl Ziele</option><option value="st">Treffer Stufenmodell</option>
<option value="d">Stufenmodell minus App</option><option value="locker_neu">Anteil locker (Neuschnee)</option>
<option value="locker_kantig">Anteil locker (kantig)</option><option value="feucht">Anteil feucht</option>
<option value="tragfaehig">Anteil tragfähig</option><option value="bruechig">Anteil brüchig</option></select></div>
<div id="m"></div><div class="lg" id="lg"></div>
<script>
const D=__DATA__, KL=__KL__;
const map=L.map('m').setView([46.75,8.3],8);
L.tileLayer('https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.pixelkarte-grau/default/current/3857/{z}/{x}/{y}.jpeg',
 {maxZoom:16,attribution:'© swisstopo'}).addTo(map);
const grp=L.layerGroup().addTo(map);
function col(t){t=Math.max(0,Math.min(1,t));return `rgb(${Math.round(230*(1-t))},${Math.round(70+150*t)},80)`}
function val(f,ly){if(ly=='n')return Math.log10(f.n)/3; if(ly=='st')return f.st; if(ly=='d')return 0.5+(f.st-f.app)*2;
 return f.k[ly]/f.n}
function txt(f){return `<b>${f.n} Ziele</b>, ${f.orte} Orte, ${f.tage} Tage<br>`+Object.keys(f.k).map(k=>`${KL[k]}: ${f.k[k]}`).join('<br>')+
 `<br>Treffer Stufenmodell ${(100*f.st).toFixed(0)} %, App ${(100*f.app).toFixed(0)} %`}
function draw(){grp.clearLayers();const ly=document.getElementById('ly').value;
 D.forEach(f=>{L.rectangle(f.b,{weight:0.5,color:'#333',fillColor:col(val(f,ly)),fillOpacity:0.6}).bindPopup(txt(f)).addTo(grp)});
 document.getElementById('lg').innerHTML={n:'rot = wenige (1), grün = viele (1000+)',st:'Anteil richtig: rot 0 %, grün 100 %',
  d:'rot = App besser, grün = Stufenmodell besser (±25 Prozentpunkte)'}[ly]||'Anteil der Klasse: rot 0 %, grün 100 %'}
document.getElementById('ly').onchange=draw;draw();
</script></body></html>"""


# ------------------------------------------------------------------ Forcing
MODI = {"ohne_ort": "frühere Meldungen (auch gleicher Tag), nicht dieselbe 50-m-Zelle",
        "mit_ort": "frühere Meldungen, auch dieselbe 50-m-Zelle (nur echt früher, nie die eigene Meldung)",
        "vortage": "nur Meldungen der Vortage, auch dieselbe Zelle (wie Phase 2)"}


def _nachbarn(rows, xy, modus="ohne_ort"):
    """Paare (Ziel i, Meldung j): j höchstens MAX_H vor i, bis MAX_KM. Welche Meldungen zählen, sagt `modus`
    (MODI). Die eigene Meldung (gleiche Zelle, gleiche Stunde, andere Exposition) zählt nie.
    Tag für Tag, nur die Meldungen der Tage davor."""
    from scipy.spatial import cKDTree
    th = np.array([_hours(r) for r in rows])
    z = np.array([float(r["terrain"]["elev"]) for r in rows])
    side = np.array([r["side"] for r in rows], dtype=object)
    loc = np.array([r["loc"] for r in rows], dtype=object)
    ok = ~np.isnan(xy[:, 0])
    day = np.floor(th / 24.0).astype(int)
    by_day = defaultdict(list)
    for i in np.nonzero(ok)[0]:
        by_day[day[i]].append(i)
    back = int(np.ceil(MAX_H / 24.0))
    I, J = [], []
    for d, tgt in by_day.items():
        ev = np.array([j for dd in range(d - back, d + 1) for j in by_day.get(dd, [])], int)
        if not len(ev):
            continue
        tree = cKDTree(xy[ev])
        tgt = np.array(tgt, int)
        for a, nb in zip(tgt, tree.query_ball_point(xy[tgt], MAX_KM * 1000)):
            js = ev[np.asarray(nb, int)]
            dt = th[a] - th[js]
            anders = loc[js] != loc[a]
            if modus == "ohne_ort":
                ok_ = (dt >= 0) & anders
            elif modus == "mit_ort":
                ok_ = (dt > 0) | ((dt >= 0) & anders)
            elif modus == "vortage":
                ok_ = np.floor(th[js] / 24.0) < np.floor(th[a] / 24.0)
            else:
                raise ValueError(modus)
            js = js[ok_ & (dt <= MAX_H)]
            if len(js):
                I.append(np.full(len(js), a)); J.append(js)
    I = np.concatenate(I).astype(int) if I else np.zeros(0, int)
    J = np.concatenate(J).astype(int) if J else np.zeros(0, int)
    return {"I": I, "J": J, "d": (np.hypot(*(xy[I] - xy[J]).T) / 1000.0).astype(np.float32),
            "dz": np.abs(z[I] - z[J]).astype(np.float32), "dt": (th[I] - th[J]).astype(np.float32),
            "same": side[I] == side[J]}


def _forcing(Pm, yc, nb, p, maske_j=None):
    """Nachgeführte log-Wahrscheinlichkeiten und Evidenz je Klasse. yc: Klasse jeder Meldung (Index, -1 = keine)."""
    I, J = nb["I"], nb["J"]
    w = np.exp(-nb["d"] / p["D"] - nb["dz"] / p["Z"] - nb["dt"] / p["T"]) * np.where(nb["same"], 1.0, p["s"])
    if maske_j is not None:
        w = w * maske_j[J]
    c = yc[J]
    v = c >= 0
    E = np.zeros_like(Pm)
    np.add.at(E, (I[v], c[v]), w[v])
    return np.log(np.clip(Pm, 1e-6, 1.0)) + p["a"] * E, E


def forcing_test(rows, Pm, y, fold, xy, log=print, seed=0, modus="ohne_ort"):
    yc = np.array([S.LERN.index(v) if v in S.LERN else -1 for v in y])
    nb = _nachbarn(rows, xy, modus)
    log(f"  Forcing: {len(nb['I'])} Paare Ziel-Meldung")
    L = [f"## Forcing-Test, Variante «{modus}»: {MODI[modus]}", "",
         "Für jedes Ziel zählen frühere Meldungen bis 72 h und 30 km. Die Parameter werden auf der einen Hälfte "
         "gewählt und auf der anderen geprüft.", ""]
    base = _pred(Pm)
    res, chosen = {}, {}
    for fit, test in (("A", "B"), ("B", "A")):
        mfit, mtest = fold == fit, fold == test
        best, bp = -9.0, None
        for vals in product(*GRID.values()):
            p = dict(zip(GRID, vals))
            lp, _ = _forcing(Pm, yc, nb, p)
            j = _j(y[mfit], LERN[lp[mfit].argmax(1)])
            if j > best:
                best, bp = j, p
        chosen[test] = bp
        lp, E = _forcing(Pm, yc, nb, bp)
        pr = LERN[lp.argmax(1)]
        only = np.where(E.sum(1) > 0, LERN[E.argmax(1)], base)      # nur Meldungen; ohne Meldung: Modell
        res[test] = {"m": mtest, "pr": pr, "only": only}
        log(f"  Forcing Test {test}: Parameter {bp}")
    L += ["Gewählte Parameter: " + "; ".join(f"Test {k}: D {v['D']:.0f} km, Z {v['Z']:.0f} m, T {v['T']:.0f} h, "
                                            f"andere Exposition × {v['s']}, Stärke {v['a']}" for k, v in chosen.items()),
          "", "| Test | Ziele | Modell allein | Modell + Meldungen | nur Meldungen (sonst Modell) |",
          "|---|---:|---:|---:|---:|"]
    for k, v in res.items():
        m = v["m"]
        L.append(f"| {k} | {int(m.sum())} | {P._s(_j(y[m], base[m]))} | **{P._s(_j(y[m], v['pr'][m]))}** | "
                 f"{P._s(_j(y[m], v['only'][m]))} |")
    pr_all = base.copy()
    for v in res.values():
        pr_all[v["m"]] = v["pr"][v["m"]]
    n10 = np.zeros(len(rows))
    near = np.full(len(rows), np.inf)
    age = np.full(len(rows), np.inf)
    sel = (nb["d"] <= 10) & (nb["dt"] <= 24)
    np.add.at(n10, nb["I"][sel], 1)
    np.minimum.at(near, nb["I"], nb["d"])
    np.minimum.at(age, nb["I"], np.where(nb["d"] <= 10, nb["dt"], np.inf))

    def zeile(name, m):
        if m.sum() < 30:
            return f"| {name} | {int(m.sum())} | | | |"
        jb, jf = _j(y[m], base[m]), _j(y[m], pr_all[m])
        return f"| {name} | {int(m.sum())} | {P._s(jb)} | {P._s(jf)} | {P._s(jf - jb)} |"
    L += ["", "### Nach Anzahl früherer Meldungen im Umkreis von 10 km (24 h)", "",
          "| Meldungen | Ziele | Modell | mit Meldungen | Gewinn |", "|---|---:|---:|---:|---:|"]
    for lo, hi in ((0, 1), (1, 3), (3, 6), (6, 15), (15, 10 ** 9)):
        name = f"{lo}+" if hi >= 10 ** 9 else (str(lo) if hi - 1 == lo else f"{lo}–{hi - 1}")
        L.append(zeile(name, (n10 >= lo) & (n10 < hi)))
    L += ["", "### Nach Distanz der nächsten früheren Meldung (bis 72 h)", "",
          "| Distanz | Ziele | Modell | mit Meldungen | Gewinn |", "|---|---:|---:|---:|---:|"]
    for lo, hi in ((0, 1), (1, 3), (3, 10), (10, 30), (30, np.inf)):
        L.append(zeile(f"{lo}–{hi:.0f} km" if hi < np.inf else "keine", (near >= lo) & (near < hi)))
    L += ["", "### Nach Alter der jüngsten Meldung im Umkreis von 10 km", "",
          "| Alter | Ziele | Modell | mit Meldungen | Gewinn |", "|---|---:|---:|---:|---:|"]
    for lo, hi in ((0, 3), (3, 12), (12, 24), (24, 72), (72, np.inf)):
        L.append(zeile(f"{lo}–{hi:.0f} h" if hi < np.inf else "keine", (age >= lo) & (age < hi)))
    rng = np.random.default_rng(seed)
    L += ["", "### Wenn nur ein Teil der Meldungen da wäre (z. B. App mit weniger Meldern)", "",
          "| Anteil der Meldungen | Modell | mit Meldungen | Gewinn |", "|---|---:|---:|---:|"]
    for share in (0.05, 0.1, 0.25, 0.5, 1.0):
        jbs, jfs = [], []
        for k, v in res.items():
            mask = (rng.random(len(rows)) < share).astype(float)
            lp, _ = _forcing(Pm, yc, nb, chosen[k], maske_j=mask)
            m = v["m"]
            jbs.append(_j(y[m], base[m])); jfs.append(_j(y[m], LERN[lp[m].argmax(1)]))
        L.append(f"| {int(share * 100)} % | {P._s(np.mean(jbs))} | {P._s(np.mean(jfs))} | "
                 f"{P._s(np.mean(jfs) - np.mean(jbs))} |")
    L += ["", "Mass: Treffer − Fehlalarm, Mittel über die Klassen. «Gewinn» = mit Meldungen minus Modell allein.", ""]
    forcing_test.letzte = {"modell": float(np.mean([_j(y[v["m"]], base[v["m"]]) for v in res.values()])),
                           "forcing": float(np.mean([_j(y[v["m"]], v["pr"][v["m"]]) for v in res.values()])),
                           "nur": float(np.mean([_j(y[v["m"]], v["only"][v["m"]]) for v in res.values()])),
                           "paare": int(len(nb["I"])), "mit_meldung": float((n10 > 0).mean()),
                           "param": chosen}
    return L


# ------------------------------------------------------------------ weitere Einsichten
def einsichten(rows, Pm, y, log=print):
    L = ["## Weitere Einsichten", ""]
    pst = _pred(Pm)
    L += ["### Verwechslungen (Zeile: gemeldet, Spalte: vorhergesagt, Anteil der Zeile)", "",
          "| gemeldet \\ vorhergesagt | " + " | ".join(S.GROB_DE[c] for c in S.LERN) + " |", "|---|" + "---:|" * K]
    for c in S.LERN:
        m = y == c
        if m.sum():
            L.append(f"| {S.GROB_DE[c]} ({int(m.sum())}) | "
                     + " | ".join(f"{100 * float((pst[m] == d).mean()):.0f} %" for d in S.LERN) + " |")
    pmax = np.nanmax(Pm, axis=1)
    hit = pst == y
    L += ["", "### Wie sicher ist das Modell? (höchste Wahrscheinlichkeit gegen Anteil richtig)", "",
          "| Wahrscheinlichkeit | Ziele | Anteil richtig |", "|---|---:|---:|"]
    for lo, hi in ((0, .3), (.3, .4), (.4, .5), (.5, .6), (.6, .7), (.7, .8), (.8, 1.01)):
        m = (pmax >= lo) & (pmax < hi)
        if m.sum():
            L.append(f"| {lo:.1f}–{min(hi, 1):.1f} | {int(m.sum())} | {100 * float(hit[m].mean()):.0f} % |")
    L += ["", "Liegt «Anteil richtig» deutlich unter der Wahrscheinlichkeit, ist das Modell zu sicher "
          "(Folge des Klassen-Ausgleichs im Training); deutlich darüber: zu vorsichtig.", ""]
    L += ["### Wichtigkeit der Merkmalsgruppen (Verlust, wenn die Gruppe zufällig vertauscht wird; Zeit-Fold B)", "",
          "| Gruppe | Verlust Treffer − Fehlalarm |", "|---|---:|"]
    _, tr, te = P.aufteilungen(rows)["zeit"][1]
    te = [r for r in te if r.get("grob") in S.LERN]
    model = MD.trainiere(tr)
    X = M.matrix(te, model["namen"])
    yt = np.array([r["grob"] for r in te], dtype=object)
    j0 = _j(yt, model["gbm"].predict(X))
    rng = np.random.default_rng(1)
    for pre, name in GRUPPEN.items():
        cols = [i for i, n in enumerate(model["namen"]) if n.startswith(pre)]
        if not cols:
            continue
        Xp = X.copy()
        Xp[:, cols] = X[rng.permutation(len(X))][:, cols]
        L.append(f"| {name} ({len(cols)} Merkmale) | {P._s(_j(yt, model['gbm'].predict(Xp)) - j0)} |")
    Pm2, _, _ = oof(rows, ohne=("kx.mon", "kx.hour"), log=log)
    m = ~np.isnan(Pm2[:, 0])
    L += ["", "### Ohne Monat und Stunde als Merkmal", "",
          f"Treffer − Fehlalarm mit Monat und Stunde: {P._s(_j(y[m], pst[m]))}, ohne: {P._s(_j(y[m], _pred(Pm2[m])))}. "
          "Kaum Unterschied = das Modell lernt den Schnee, nicht den Kalender der Beobachter.", ""]
    return L


# ------------------------------------------------------------------ Einstieg
def main(rows, out: Path, log=print, vergleich_budget_min=150.0):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in rows if r.get("grob") in S.LERN]
    log(f"Auswertung: {len(rows)} Zeilen")
    Pm, app, fold = oof(rows, log=log)
    keep = ~np.isnan(Pm[:, 0])
    rows = [r for r, k in zip(rows, keep) if k]
    Pm, app, fold = Pm[keep], app[keep], fold[keep]
    y = np.array([r["grob"] for r in rows], dtype=object)
    pst = _pred(Pm)
    xy = koordinaten(rows, log)
    n_xy = int((~np.isnan(xy[:, 0])).sum())
    log(f"  mit Ort: {n_xy} von {len(rows)}")
    kopf = ["# Stufenmodell: Abdeckung, Forcing-Test, Einsichten", "",
            "Nur zusammengefasste Zahlen. Vorhersagen out of fold (Zeit-Aufteilung, 2-Wochen-Blöcke).", ""]
    (out / "stufen_abdeckung.md").write_text("\n".join(kopf + abdeckung(rows, xy, y, pst, app)) + "\n", encoding="utf-8")
    log("  Abdeckung fertig")
    if n_xy >= 100:
        karte_html(rows, xy, y, pst, app, out)
        L2 = forcing_test(rows, Pm, y, fold, xy, log)
    else:
        L2 = ["## Forcing-Test", "", "Ohne Orte (SF-Secrets) nicht möglich.", ""]
    (out / "stufen_forcing.md").write_text("\n".join(kopf + L2) + "\n", encoding="utf-8")
    log("  Forcing fertig")
    (out / "stufen_einsichten.md").write_text("\n".join(kopf + einsichten(rows, Pm, y, log)) + "\n", encoding="utf-8")
    log("  Einsichten fertig")
    from . import vergleich as V
    try:
        L4 = V.vergleich(rows, budget_min=vergleich_budget_min, log=log)
    except Exception as e:                             # noqa: BLE001
        L4 = ["## Modellvergleich", "", f"Abgebrochen ({type(e).__name__})."]
    (out / "stufen_modellvergleich.md").write_text("\n".join(kopf + L4) + "\n", encoding="utf-8")
    log("Auswertung fertig")


def forcing_varianten(rows, out: Path, log=print):
    """Forcing-Test in allen Varianten (MODI) auf denselben Out-of-fold-Vorhersagen."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in rows if r.get("grob") in S.LERN]
    Pm, _, fold = oof(rows, log=log)
    keep = ~np.isnan(Pm[:, 0])
    rows = [r for r, k in zip(rows, keep) if k]
    Pm, fold = Pm[keep], fold[keep]
    y = np.array([r["grob"] for r in rows], dtype=object)
    xy = koordinaten(rows, log)
    teile, zus = [], []
    for modus in MODI:
        teile += forcing_test(rows, Pm, y, fold, xy, log, modus=modus)
        e = forcing_test.letzte
        zus.append(f"| {modus} | {MODI[modus]} | {P._s(e['modell'])} | **{P._s(e['forcing'])}** | "
                   f"{P._s(e['forcing'] - e['modell'])} | {P._s(e['nur'])} | {100 * e['mit_meldung']:.0f} % |")
        log(f"  Forcing {modus}: {e['modell']:+.3f} -> {e['forcing']:+.3f}")
    kopf = ["# Forcing-Test: drei Varianten", "",
            "Nur Kennzahlen. Gleiche Out-of-fold-Vorhersagen (Zeit-Blöcke) für alle Varianten; Parameter je Variante "
            "auf der einen Hälfte gewählt, auf der anderen geprüft.", "",
            "| Variante | welche Meldungen zählen | Modell allein | Modell + Meldungen | Gewinn | nur Meldungen | "
            "Ziele mit Meldung ≤ 10 km / 24 h |", "|---|---|---:|---:|---:|---:|---:|"] + zus + [""]
    (out / "stufen_forcing_varianten.md").write_text("\n".join(kopf + teile) + "\n", encoding="utf-8")
