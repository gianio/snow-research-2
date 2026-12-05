#!/usr/bin/env python3
"""Schwellen der Kartenklasse (config/model_params.yaml, snow_type) auf 4 Wintern statt auf den
Live-Profilen dieses Winters kalibrieren (Vorschlag 2).

Nimmt die Zeilen aus kartenklasse.py (ml/ski6_rows.json: Beobachtung, Digest-Metriken, 10-Tage-Serie)
und das App-Werkzeug tools/calibrate_snow_type.py unverändert (Koordinatensuche über das Gitter,
Ziel balancierte Treffer). Geprüft wird zweifach:
  * wie im Werkzeug: 5 Teile nach Profil-ID;
  * strenger: jeder Winter einmal Test, gesucht auf den übrigen drei.
Läuft in einem eigenen Prozess, weil es das Paket variant_a der App (main) importiert.

  python hindcast/ski6_calib.py --app-dir app --rows ml/ski6_rows.json --out ml
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


def main(a):
    app = Path(a.app_dir).resolve()
    sys.path.insert(0, str(app))
    spec = importlib.util.spec_from_file_location("cst", app / "tools" / "calibrate_snow_type.py")
    cst = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cst)
    rows = json.loads(Path(a.rows).read_text())["rows"]
    samples = cst.samples_from_rows(rows)
    seas = {r["id"]: r["season"] for r in rows}
    cur = dict(cst.C.apply_snow_type())
    L = ["# Schwellen der Kartenklasse auf 4 Wintern (calibrate_snow_type)", "",
         f"{len(samples)} SLF-Profile. Ziel wie im Werkzeug: balancierte Treffer über die beobachteten Klassen.", ""]

    def acc(sm, values):
        cst.C.apply_snow_type(values)
        try:
            return float(np.mean([cst.hit(s["obs"], cst.model_cat(s)) for s in sm]))
        finally:
            cst.C.apply_snow_type()

    # 1. wie das Werkzeug (5 Teile nach ID)
    rep = cst.calibrate(samples, current=cur, min_gain=a.min_gain)
    L += ["## Wie im Werkzeug (5 Teile nach Profil-ID)", "",
          f"balanciert alle Profile: {rep['before']['balanced']} → {rep['after']['balanced']}; "
          f"zurückgehalten: mittlerer Gewinn {rep['cv']['mean_gain']:+.3f}, besser in {rep['cv']['folds_better']}/{len(rep['cv']['folds'])} Teilen; "
          f"angenommen: {'ja' if rep['accept'] else 'nein'}", "",
          "| Klasse | n | vorher | nachher |", "|---|---|---|---|"]
    for k in sorted(set(rep["before"]["per_obs"]) | set(rep["after"]["per_obs"])):
        b, f = rep["before"]["per_obs"].get(k, {}), rep["after"]["per_obs"].get(k, {})
        L.append(f"| {k} | {b.get('n', '–')} | {b.get('hit', '–')} | {f.get('hit', '–')} |")
    L += ["", "Neue Werte (Suche auf allen Profilen): `" + json.dumps(rep["changed"]) + "`", ""]
    # 2. je Winter
    L += ["## Strenger: jeder Winter einmal Test", "", "| Testwinter | n | balanc. vorher | nachher | Treffer vorher | nachher | geänderte Schwellen |",
          "|---|---|---|---|---|---|---|"]
    gains, gains_acc = [], []
    for w in sorted(set(seas.values())):
        tr = [s for s in samples if seas[s["id"]] != w]
        te = [s for s in samples if seas[s["id"]] == w]
        fit, _ = cst.search(tr, cur)
        b0, b1 = cst.evaluate(te, cur)[0], cst.evaluate(te, fit)[0]
        a0, a1 = acc(te, cur), acc(te, fit)
        gains.append(b1 - b0)
        gains_acc.append(a1 - a0)
        ch = {k: fit[k] for k in cst.GRID if abs(fit[k] - cur[k]) > 1e-9}
        L.append(f"| {w} | {len(te)} | {b0:.3f} | {b1:.3f} | {a0:.3f} | {a1:.3f} | `{json.dumps(ch)}` |")
    L += ["", f"Mittlerer Gewinn im Testwinter: balanciert {100 * np.mean(gains):+.1f} Punkte (besser in "
          f"{sum(g > 0 for g in gains)}/{len(gains)} Wintern), Treffer {100 * np.mean(gains_acc):+.1f} Punkte.", ""]
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "ski6_calib.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (o / "ski6_calib.json").write_text(json.dumps(rep, indent=1, default=str))
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--app-dir", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--min-gain", type=float, default=0.02)
    ap.add_argument("--out", default="ml")
    main(ap.parse_args())
