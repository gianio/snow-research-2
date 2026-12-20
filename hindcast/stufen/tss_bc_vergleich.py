"""Vergleich: SNOWPACK wie heute gegen SNOWPACK mit gemessener IMIS-Oberflächentemperatur (imis_snowpack.py).

Gleiche Ziele (Schlüssel Winter, Datum, Stunde, Exposition, Ort), gleiche Aufteilungen wie das Stufenmodell.
Verglichen: App-Klasse (ski6 mit RF), reine SNOWPACK-Klassen (ski18) und das Stufenmodell, jeweils mit den
SNOWPACK-Werten von heute und mit TSS-Randbedingung. Nur Kennzahlen.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

from . import modell as MD
from . import pruefung as P
from . import schema as S


def _key(r):
    return (r["season"], r["date"], r["hour"], r["side"], r["loc"])


def main(store, neu_glob, out, log=print):
    alt = {}
    for line in open(store, encoding="utf-8"):
        r = json.loads(line)
        if r.get("va") is not None and r.get("rules") is not None and r.get("grob") in S.LERN:
            alt[_key(r)] = r
    neu = {}
    for f in sorted(glob.glob(neu_glob)):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r.get("va") is not None and r.get("grob") in S.LERN:
                neu[_key(r)] = r
    keys = sorted(set(alt) & set(neu))
    log(f"  gemeinsame Ziele: {len(keys)} (alt {len(alt)}, neu {len(neu)})")
    # Diagnose (nur Anzahlen): welches Schlüsselfeld passt nicht?
    for name, f in (("Ort", lambda k: k[4]), ("Winter+Datum", lambda k: (k[0], k[1])),
                    ("Winter+Datum+Ort", lambda k: (k[0], k[1], k[4])), ("ohne Stunde", lambda k: (k[0], k[1], k[3], k[4]))):
        a_ = {f(k) for k in alt}
        log(f"    passend nach {name}: {sum(1 for k in neu if f(k) in a_)} von {len(neu)}")
    alle = {}
    for line in open(store, encoding="utf-8"):
        r = json.loads(line)
        alle[_key(r)] = r
    hit = [alle[k] for k in neu if k in alle]
    log(f"    im Speicher ohne Filter: {len(hit)}; davon ohne SNOWPACK {sum(1 for r in hit if r.get('va') is None)}, "
        f"ohne snowclass {sum(1 for r in hit if r.get('rules') is None)}")
    if len(keys) < 200:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(f"# Vergleich nicht möglich\n\nGemeinsame Ziele: {len(keys)}\n", encoding="utf-8")
        return
    R0 = [alt[k] for k in keys]
    R1 = []
    for k in keys:
        r = dict(alt[k])
        for f in ("va", "ski6", "ski18", "comb", "comb_rid"):
            if f in neu[k]:
                r[f] = neu[k][f]
        R1.append(r)
    pos = {id(r): i for i, r in enumerate(R0)}
    res = {}
    for name, fn, tr0, te0 in [("zeit", f, tr, te) for f, tr, te in P.aufteilungen(R0)["zeit"]] + \
                              [("winter", f, tr, te) for f, tr, te in P.aufteilungen(R0).get("winter", [])]:
        itr = [pos[id(r)] for r in tr0]
        ite = [pos[id(r)] for r in te0]
        y = [R0[i]["grob"] for i in ite]
        out_f = {}
        for tag, R in (("heute", R0), ("imis", R1)):
            tr, te = [R[i] for i in itr], [R[i] for i in ite]
            for kk, key in (("app", "ski6"), ("ski18", "ski18")):
                mp, ov = P.fit_mapping(tr, key)
                out_f[f"{kk}_{tag}"] = [mp.get(r.get(key), ov) for r in te]
            m = MD.trainiere(tr)
            out_f[f"stufen_{tag}"] = [x["grob"] for x in MD.vorhersage(m, te, tor=False)]
        sc = {k: P.scores(y, v) for k, v in out_f.items()}
        if name == "zeit":
            te = [R0[i] for i in ite]
            sc["_ci"] = {kk: P.bootstrap(te, out_f[f"{kk}_heute"], out_f[f"{kk}_imis"], n=300) for kk in ("app", "ski18", "stufen")}
        sc["_n"] = len(ite)
        res[(name, fn)] = sc
        log(f"  {name} {fn}: " + ", ".join(f"{k} {v['_j']:+.3f}" for k, v in sc.items() if not k.startswith("_")))
    T = {"app": "App-Klasse (ski6 mit RF)", "ski18": "reine SNOWPACK-Klassen (ski18)", "stufen": "Stufenmodell"}
    L = ["# SNOWPACK mit gemessener IMIS-Oberflächentemperatur: Vergleich", "",
         "Nur Kennzahlen. Gleiche Ziele, gleiche Aufteilungen; einziger Unterschied: die SNOWPACK-Läufe bekommen die "
         "IMIS-Oberflächentemperatur (Messwert, auf Höhe und Exposition jedes virtuellen Hangs umgerechnet) als "
         "Randbedingung (MEAS_TSS, CHANGE_BC unter −1.3 °C).", "", f"Ziele: {len(keys)}", "",
         "| | heute | mit IMIS-TSS | Unterschied | 95 % (Zeit A, B) |", "|---|---:|---:|---:|---|"]
    for kk, t in T.items():
        a = np.mean([v[f"{kk}_heute"]["_j"] for v in res.values()])
        b = np.mean([v[f"{kk}_imis"]["_j"] for v in res.values()])
        ci = [v["_ci"][kk] for (n, _), v in res.items() if n == "zeit"]
        L.append(f"| {t} | {P._s(a)} | {P._s(b)} | **{P._s(b - a)}** | " + ", ".join(f"[{P._s(x)}, {P._s(y)}]" for x, y in ci) + " |")
    L += ["", "## Je Klasse (Mittel aller Folds)", "", "| | " + " | ".join(S.GROB_DE[c] for c in S.LERN) + " |",
          "|---|" + "---:|" * len(S.LERN)]
    for kk, t in T.items():
        for tag in ("heute", "imis"):
            L.append(f"| {t}, {tag} | " + " | ".join(P._s(float(np.nanmean([v[f'{kk}_{tag}'][c]['j'] for v in res.values()])))
                                                  for c in S.LERN) + " |")
    L += ["", "## Je Fold", "", "| Fold | Test | " + " | ".join(f"{t} heute / IMIS" for t in T.values()) + " |",
          "|---|---:|" + "---:|" * len(T)]
    for (n, f), v in res.items():
        L.append(f"| {n} {f} | {v['_n']} | " + " | ".join(f"{P._s(v[k + '_heute']['_j'])} / {P._s(v[k + '_imis']['_j'])}" for k in T) + " |")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("\n".join(L) + "\n", encoding="utf-8")
