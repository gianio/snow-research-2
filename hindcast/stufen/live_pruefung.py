"""Stufenmodell für die App: nur mit Merkmalen, die die App pro Hang live hat (live.py), prüfen und exportieren.

Vergleich auf denselben Zielen und Aufteilungen (Zeit, Ort+Zeit, Winter):
    voll        Stufenmodell mit allen Merkmalen (wie geprüft, Referenz)
    live        nur live: SNOWPACK des Hangs, Gelände (Höhe, Neigung, Exposition), Seite/Monat/Stunde, App-Klassen
    live+zy     dazu Frost-Tau-Zyklen aus der IMIS-Oberflächentemperatur (live.Stationen, wie in der App)
    app         heutige App-Klasse (ski6 mit Random Forest)
Dazu die Nachführung mit früheren Meldungen der Umgebung (Forcing «mit_ort») auf den Zeit-Out-of-fold-Werten
von live+zy; die Parameter für die App auf allen Out-of-fold-Werten gewählt.

Ausgabe: Bericht (nur Kennzahlen) und das Modell als JSON-Bäume (live.exportiere), auf allen Trainingszeilen.
"""
from __future__ import annotations

import gzip
import json
import time
from collections import Counter
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np

from . import auswertung as A
from . import live as L
from . import merkmale as M
from . import modell as MD
from . import pruefung as P
from . import schema as S

VARIANTEN = {"voll": "Stufenmodell, alle Merkmale (Referenz)", "live": "Live-Merkmale",
             "live_zy": "Live-Merkmale + Frost-Tau-Zyklen", "app": "App heute (ski6 mit RF)"}


def _idx(lst, v):
    return lst.index(v) if v in lst else None


def live_merkmale(rows, xy, data, h0, log=print):
    """r['_live'] (ohne zy) und r['_zy'] je Zeile."""
    from pyproj import Transformer
    ski6, ski18 = M._codes()
    tr = Transformer.from_crs(2056, 4326, always_xy=True)
    st = [{"lat": v["s"]["lat"], "lon": v["s"]["lon"], "elev": v["s"]["elev"], "tss": v["tss"], "ta": v["ta"],
           "rh": v["rh"], "vw": v["vw"], "hs": v["hs"], "rswr": v["rswr"]}
          for v in data.values() if v["s"]["typ"] == "SNOW_FLAT"]
    stat = L.Stationen(st, h0)
    n_zy = 0
    t0 = time.time()
    for i, r in enumerate(rows):
        tz = r.get("terrain") or {}
        r["_live"] = L.merkmale(r.get("va") or {}, tz.get("elev"), tz.get("slope"), tz.get("aspect"),
                                r.get("month"), r.get("hour"), r.get("side"),
                                _idx(ski6, r.get("ski6")), _idx(ski18, r.get("ski18")))
        zy = None
        if np.isfinite(xy[i, 0]) and tz.get("elev") is not None:
            lon, lat = tr.transform(xy[i, 0], xy[i, 1])
            zy = stat.zyklen(lat, lon, float(tz["elev"]), int(A._hours(r)), r["side"])
        r["_zy"] = zy
        n_zy += zy is not None
        if i % 20000 == 0:
            log(f"  Live-Merkmale {i}/{len(rows)} ({time.time() - t0:.0f} s), mit Zyklen {n_zy}")
    log(f"  Live-Merkmale fertig: {len(rows)} Ziele, mit Zyklen {n_zy}")
    return n_zy


def _f(r, zy):
    f = dict(r["_live"])
    if zy and r.get("_zy"):
        for k, v in r["_zy"].items():
            if k in L.ZY_NAMEN:
                f["zy." + k] = L._num(v)
    return f


def trainiere_live(rows, zy=True):
    from sklearn import __version__ as skv
    from sklearn.ensemble import HistGradientBoostingClassifier
    tr = [r for r in rows if MD.trainierbar(r)]
    F = [_f(r, zy) for r in tr]
    names = sorted({k for f in F for k in f})
    X = _matrix(F, names)
    y = np.array([r["grob"] for r in tr])
    cat = np.array([n in L.KATEGORISCH for n in names])
    gbm = HistGradientBoostingClassifier(categorical_features=cat if cat.any() else None, **MD.GBM)
    gbm.fit(X, y, sample_weight=MD.gewichte(tr))
    return {"gbm": gbm, "namen": names, "zy": zy, "sklearn": skv, "n": len(tr),
            "klassen": dict(Counter(r["grob"] for r in tr)),
            "winter": {str(k): v for k, v in sorted(Counter(r["season"] for r in tr).items())}}


def _matrix(F, names):
    ix = {n: i for i, n in enumerate(names)}
    X = np.full((len(F), len(names)), np.nan)
    for j, f in enumerate(F):
        for k, v in f.items():
            i = ix.get(k)
            if i is not None:
                X[j, i] = v
    return X


def proba_live(m, rows):
    P_ = m["gbm"].predict_proba(_matrix([_f(r, m["zy"]) for r in rows], m["namen"]))
    out = np.zeros((len(rows), len(S.LERN)))
    for j, c in enumerate(m["gbm"].classes_):
        out[:, S.LERN.index(c)] = P_[:, j]
    return out


def pruefe(rows, log=print):
    """Alle Folds, alle Varianten. Gibt (Ergebnisse, OOF-Wahrscheinlichkeiten live+zy (Zeit), Fold je Zeile)."""
    idx = {id(r): i for i, r in enumerate(rows)}
    Pm = np.full((len(rows), len(S.LERN)), np.nan)
    fold = np.array([""] * len(rows), dtype=object)
    erg = {}
    auf = P.aufteilungen(rows)
    for name in ("zeit", "ort_zeit", "winter"):
        for fn, tr, te in auf.get(name, []):
            te = [r for r in te if r.get("grob") in S.LERN]
            if len(te) < 100:
                continue
            y = [r["grob"] for r in te]
            pr = {}
            mv = MD.trainiere(tr)
            pr["voll"] = [S.LERN[int(k)] for k in MD.wahrscheinlichkeiten(mv, te).argmax(1)]
            m0 = trainiere_live(tr, zy=False)
            pr["live"] = [S.LERN[int(k)] for k in proba_live(m0, te).argmax(1)]
            m1 = trainiere_live(tr, zy=True)
            p1 = proba_live(m1, te)
            pr["live_zy"] = [S.LERN[int(k)] for k in p1.argmax(1)]
            mp, ov = P.fit_mapping(tr, "ski6")
            pr["app"] = [mp.get(r.get("ski6"), ov) for r in te]
            sc = {k: P.scores(y, v) for k, v in pr.items()}
            if name == "zeit":
                ii = [idx[id(r)] for r in te]
                Pm[ii] = p1
                fold[ii] = fn
                sc["_ci"] = {"live_zy-voll": P.bootstrap(te, pr["voll"], pr["live_zy"], n=300),
                             "live_zy-app": P.bootstrap(te, pr["app"], pr["live_zy"], n=300),
                             "live_zy-live": P.bootstrap(te, pr["live"], pr["live_zy"], n=300)}
            sc["_n"] = len(te)
            erg[(name, fn)] = sc
            log(f"  {name} {fn}: " + ", ".join(f"{k} {v['_j']:+.3f}" for k, v in sc.items() if not k.startswith("_")))
    return erg, Pm, fold


def forcing_parameter(rows, Pm, xy, log=print):
    """Parameter der Nachführung auf allen Out-of-fold-Werten (für die App) und Ergebnis auf den Hälften."""
    keep = ~np.isnan(Pm[:, 0])
    rr = [r for r, k in zip(rows, keep) if k]
    Pk, xyk = Pm[keep], xy[keep]
    y = np.array([r["grob"] for r in rr], dtype=object)
    yc = np.array([S.LERN.index(v) for v in y])
    nb = A._nachbarn(rr, xyk, "mit_ort")
    log(f"  Forcing: {len(nb['I'])} Paare")
    best, bp = -9.0, None
    for vals in product(*A.GRID.values()):
        p = dict(zip(A.GRID, vals))
        lp, _ = A._forcing(Pk, yc, nb, p)
        j = A._j(y, A.LERN[lp.argmax(1)])
        if j > best:
            best, bp = j, p
    base = A._j(y, A.LERN[Pk.argmax(1)])
    log(f"  Forcing für die App: {bp}, {base:+.3f} -> {best:+.3f}")
    return bp, base, best


def main(rows, cache, out, modell_out, log=print, mit_forcing=True):
    from .tss_zyklen import lade
    rows = [r for r in rows if r.get("grob") in S.LERN and r.get("va")]
    seasons = sorted({r["season"] for r in rows})
    data, h0 = lade(Path(cache), datetime(seasons[0], 8, 1, tzinfo=timezone.utc),
                    datetime(seasons[-1] + 1, 7, 1, tzinfo=timezone.utc), log)
    xy = A.koordinaten(rows, log)
    n_zy = live_merkmale(rows, xy, data, h0, log)
    erg, Pm, fold = pruefe(rows, log)
    # Nachführung: Prüfung auf den Hälften (wie stufen_forcing_varianten), Parameter für die App auf allem
    forc_lines, fp = [], None
    if mit_forcing:
        keep = ~np.isnan(Pm[:, 0])
        rr = [r for r, k in zip(rows, keep) if k]
        forc_lines = A.forcing_test(rr, Pm[keep], np.array([r["grob"] for r in rr], dtype=object), fold[keep],
                                    xy[keep], log, modus="mit_ort")
        e = A.forcing_test.letzte
        fp, base, best = forcing_parameter(rows, Pm, xy, log)
    # Modell für die App: alle Trainingszeilen
    mf = trainiere_live(rows, zy=True)
    info = {"trainiert": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "sklearn": mf["sklearn"],
            "daten": {"n": mf["n"], "klassen": mf["klassen"], "winter": mf["winter"]},
            "ski6": M._codes()[0], "ski18": M._codes()[1], "gbm": dict(MD.GBM),
            "forcing": dict(fp or {}, max_km=L.FORCING_MAX_KM, max_h=L.FORCING_MAX_H, quelle_gewicht_app=0.5),
            "pruefung": {f"{n} {f}": {k: round(v["_j"], 4) for k, v in sc.items() if not k.startswith("_")}
                         for (n, f), sc in erg.items()}}
    js = L.exportiere(mf["gbm"], mf["namen"], info)
    # Gegenprobe: JSON-Bäume = scikit-learn auf 2000 Zeilen
    js_chk = json.loads(json.dumps(js))
    js_chk["_ix"] = {n: i for i, n in enumerate(js_chk["namen"])}
    probe = rows[:: max(1, len(rows) // 2000)][:2000]
    Psk = proba_live(mf, probe)
    Pjs = np.array([[L.wahrscheinlichkeiten(js_chk, _f(r, True)).get(c, 0.0) for c in S.LERN] for r in probe])
    diff = float(np.abs(Psk - Pjs).max())
    log(f"  Gegenprobe JSON-Bäume gegen scikit-learn: max. Abweichung {diff:.2e}")
    if diff > 1e-9:
        raise SystemExit("JSON-Bäume weichen von scikit-learn ab")
    Path(modell_out).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(modell_out, "wt", encoding="utf-8") as fh:
        json.dump(js, fh, separators=(",", ":"))
    bericht(rows, erg, n_zy, forc_lines, fp, mf, diff, Path(out))


def bericht(rows, erg, n_zy, forc_lines, fp, mf, diff, out: Path):
    def mittel(name, key):
        v = [sc[key]["_j"] for (n, _), sc in erg.items() if n == name]
        return float(np.mean(v)) if v else float("nan")
    L_ = ["# Stufenmodell für die App: nur Live-Merkmale", "",
          "Nur Kennzahlen (Treffer − Fehlalarm, Mittel der 5 Klassen). Gleiche Ziele und Aufteilungen für alle Varianten.",
          f"Ziele: {len(rows)}, davon mit IMIS-Station (≤ 40 km, ± 800 m) für die Frost-Tau-Zyklen: {n_zy}.", "",
          "| Variante | Zeit | Ort + Zeit | Winter |", "|---|---:|---:|---:|"]
    for k, t in VARIANTEN.items():
        L_.append(f"| {t} | {P._s(mittel('zeit', k))} | {P._s(mittel('ort_zeit', k))} | {P._s(mittel('winter', k))} |")
    L_ += ["", "95 %-Intervalle (Zeit A, B; über Testtage gezogen):", ""]
    for (n, f), sc in erg.items():
        if n == "zeit":
            L_.append(f"- Zeit {f}: " + "; ".join(f"{k} [{P._s(a)}, {P._s(b)}]" for k, (a, b) in sc["_ci"].items()))
    L_ += ["", "## Je Klasse (Zeit, Mittel A/B)", "", "| | " + " | ".join(S.GROB_DE[c] for c in S.LERN) + " |",
           "|---|" + "---:|" * len(S.LERN)]
    for k, t in VARIANTEN.items():
        L_.append(f"| {t} | " + " | ".join(
            P._s(float(np.nanmean([sc[k][c]["j"] for (n, _), sc in erg.items() if n == "zeit"]))) for c in S.LERN) + " |")
    L_ += ["", "## Je Winter (ein Winter Test, die anderen Training)", "", "| Winter | Test | " +
           " | ".join(VARIANTEN.values()) + " |", "|---|---:|" + "---:|" * len(VARIANTEN)]
    for (n, f), sc in erg.items():
        if n == "winter":
            L_.append(f"| {f}/{(int(f) + 1) % 100:02d} | {sc['_n']} | " + " | ".join(P._s(sc[k]["_j"]) for k in VARIANTEN) + " |")
    if fp:
        L_ += ["", "## Nachführung mit früheren Meldungen der Umgebung (für die App)", "",
               f"Parameter auf allen Out-of-fold-Werten gewählt: D {fp['D']:.0f} km, Z {fp['Z']:.0f} m, T {fp['T']:.0f} h, "
               f"andere Seite × {fp['s']}, Stärke {fp['a']}. In der App zählen Meldungen der Nutzer mit halbem Gewicht "
               "(Quelle App, schema.QUELLEN), bis eine Prüfung mit App-Meldungen anderes zeigt.", ""] + \
              [x for x in forc_lines if not x.startswith("## ")]
    L_ += ["", "## Modell für die App", "",
           f"Trainiert auf {mf['n']} Zielen ({', '.join(f'{k}: {v}' for k, v in mf['winter'].items())}); "
           f"{len(mf['namen'])} Merkmale; scikit-learn {mf['sklearn']}, als JSON-Bäume exportiert "
           f"(Gegenprobe gegen scikit-learn: max. Abweichung {diff:.1e}).",
           "Merkmale: " + ", ".join(sorted({n.split('.')[0] + '.*' for n in mf['namen']})) + ".", ""]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L_) + "\n", encoding="utf-8")
