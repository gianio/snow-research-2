#!/usr/bin/env python3
"""Modell und App gegen Gipfelbuch-Datenpunkte (Skifahrer-Urteil, aus Berichten abgeleitet).

Der RF wird nur auf SLF-Profilen trainiert, und zwar für jeden Gipfelbuch-Punkt ohne dessen Winter
(kein Durchsickern). Verglichen werden: App-Label, Kartenklasse heute (ski6), RF ohne Gewichte, RF mit den
Gewichten der App. Zum Vergleich dieselben Verfahren gegen die SLF-Profile derselben Winter.
Gipfelbuch kennt kein «kantig»: dort zählt kantig als Pulver. Nur Aggregate.

  python hindcast/gb_eval.py --model-dir model --profiles "data/profiles_*.jsonl" --gb data/gb_points.jsonl \
      --exp "dl/out/model_c_kt_p120_*.jsonl" --out ml
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kartenklasse as K  # noqa: E402
import kritik_eval as KE  # noqa: E402
import mehrwert as MW  # noqa: E402

CL = K.CL
W_APP = np.array([{"powder": 0.59, "crust": 0.64, "wet": 1.54, "hard": 0.64, "faceted": 1.29,
                   "thin": 1.67, "none": 1.0}[c] for c in CL])
GB_CL = ["powder", "crust", "wet", "hard", "thin", "none"]


def fold(c):
    return "powder" if c == "faceted" else c


def pct(x):
    return "–" if x is None or x != x else f"{100 * x:.1f}"


def main(a):
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from variant_a import classify as cl
    prof = K.load_profiles(a.profiles)
    gb = {}
    for line in open(a.gb, encoding="utf-8"):
        p = json.loads(line)
        gb[p["id"]] = p
    allp = {**prof, **gb}
    B, _ = K.load_exp(a.exp, allp, cl)
    slf = sorted(i for i in B if not i.startswith("gb_") and B[i]["ski6"])
    g = sorted(i for i in B if i.startswith("gb_") and B[i]["ski6"])
    L = ["# Modell und App gegen Gipfelbuch-Urteile", "",
         f"Gipfelbuch-Punkte mit Modellwerten: {len(g)} von {len(gb)} (Winter "
         + ", ".join(f"{w}: {c}" for w, c in sorted(Counter(B[i]['seas'] for i in g).items())) + "). "
         f"SLF-Profile zum Training: {len(slf)}.", ""]
    if not g:
        L.append("**Keine Gipfelbuch-Punkte in den Modellausgaben.**")
    else:
        ids = slf + g
        S = K.X(B, ids, "S")
        y = [B[i]["y"] for i in ids]
        seas = [B[i]["seas"] for i in ids]
        n_s = len(slf)
        P = np.zeros((len(ids), len(CL)))
        for w in sorted(set(seas[n_s:])):
            tr = [k for k in range(n_s) if seas[k] != w]
            te = [k for k in range(n_s, len(ids)) if seas[k] == w]
            P[te] = K.rf_calibrated(S, y, seas, tr, te)
        # SLF-Vergleich: dieselben Winter, jeder Winter einmal Test
        for w in sorted(set(seas[n_s:])):
            tr = [k for k in range(n_s) if seas[k] != w]
            te = [k for k in range(n_s) if seas[k] == w]
            if te:
                P[te] = K.rf_calibrated(S, y, seas, tr, te)
        rf = [CL[int(P[k].argmax())] for k in range(len(ids))]
        rfw = [CL[int((P[k] * W_APP).argmax())] for k in range(len(ids))]
        app = [B[i]["app"] for i in ids]
        ski6 = [B[i]["ski6"] for i in ids]
        M = {"App-Label": app, "Kartenklasse heute (ski6)": ski6, "RF ohne Gewichte": rf, "RF mit App-Gewichten": rfw}
        gi = list(range(n_s, len(ids)))
        si = [k for k in range(n_s) if seas[k] in set(seas[n_s:])]
        yf = [fold(v) for v in y]
        L += ["## 1. Treffer", "", "Kantig zählt als Pulver (Gipfelbuch unterscheidet das nicht). Ski-richtig: Kosten <= 0.25 "
              "(Kruste↔hart 0.5, nass↔Kruste 0.75 usw. wie im kritischen Test).", "",
              "| Verfahren | Gipfelbuch Treffer | Gipfelbuch Ski-richtig | Gipfelbuch balanc. | SLF gleiche Winter Treffer | SLF Ski-richtig |",
              "|---|---|---|---|---|---|"]
        days = [B[i]["day"] for i in ids]
        for nm, p in M.items():
            pf = [fold(v) for v in p]
            hit = [float(pf[k] == yf[k]) for k in gi]
            ski = [float(KE.cost(yf[k], pf[k]) <= 0.25) for k in gi]
            lo, hi = MW.boot([days[k] for k in gi], lambda jj: float(np.mean([hit[j] for j in jj])), n=400)
            bal = np.mean([np.mean([pf[k] == c for k in gi if yf[k] == c]) for c in GB_CL if any(yf[k] == c for k in gi)])
            sh = np.mean([pf[k] == yf[k] for k in si]) if si else float("nan")
            ss = np.mean([KE.cost(yf[k], pf[k]) <= 0.25 for k in si]) if si else float("nan")
            L.append(f"| {nm} | {pct(np.mean(hit))} [{pct(lo)}, {pct(hi)}] | {pct(np.mean(ski))} | {pct(bal)} | {pct(sh)} | {pct(ss)} |")
        L += ["", "## 2. Erkennung je Klasse (Gipfelbuch, RF mit App-Gewichten)", "",
              "| Klasse | n | App-Label | ski6 | RF | RF+Gewichte |", "|---|---|---|---|---|---|"]
        for c in GB_CL:
            idx = [k for k in gi if yf[k] == c]
            if not idx:
                continue
            L.append(f"| {c} | {len(idx)} | " + " | ".join(pct(np.mean([fold(M[m][k]) == c for k in idx])) for m in M) + " |")
        L += ["", "## 3. Nach Genauigkeit und Sicherheit (RF mit App-Gewichten)", "", "| Gruppe | n | Treffer | Ski-richtig |", "|---|---|---|---|"]
        groups = {}
        for k in gi:
            p = gb[ids[k]]
            gn = p.get("genauigkeit") or ""
            groups.setdefault("Sicherheit " + {"h": "hoch", "m": "mittel", "n": "niedrig"}.get(p.get("sicherheit"), "?"), []).append(k)
            key = ("Ort/Meterangabe" if ("Ort" in gn or "Höhe" in gn) else "Höhenband/ganze Route") + (" (vermutete Route)" if "vermutet" in gn else "")
            groups.setdefault(key, []).append(k)
            groups.setdefault("Uhrzeit genannt" if p.get("zeit_genannt") else "ohne Uhrzeit", []).append(k)
        for nm, idx in sorted(groups.items()):
            L.append(f"| {nm} | {len(idx)} | {pct(np.mean([fold(rfw[k]) == yf[k] for k in idx]))} | "
                     f"{pct(np.mean([KE.cost(yf[k], fold(rfw[k])) <= 0.25 for k in idx]))} |")
        cm = Counter((yf[k], fold(rfw[k])) for k in gi if yf[k] != fold(rfw[k]))
        L += ["", "Häufigste Fehler (Gipfelbuch → Karte): " + ", ".join(f"{x}→{z} {v}" for (x, z), v in cm.most_common(8)), "",
              "_Folgerung: liegt die Trefferquote gegen Skifahrer-Urteile klar über der gegen SLF-Profile, misst die "
              "SLF-Validierung die App zu streng; liegt sie darunter, fehlt dem Modell etwas, das Skifahrer spüren._", ""]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "gb_eval.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--profiles", nargs="+", required=True)
    ap.add_argument("--gb", required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--out", default="ml")
    main(ap.parse_args())
