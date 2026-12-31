#!/usr/bin/env python3
"""Horizont jeder Messstation für die App (variant_a/data/station_horizon.json in gianio/sm-v17).

72 Richtungen ab Nord im Uhrzeigersinn, Zehntelgrad, aus Copernicus GLO-30 auf 50 m (daten.dem50). SwissMetNet
2 m, IMIS 4 m über dem Boden, wie bei den Prüfungen in ergebnisse.md. Neue Stationen: nochmals laufen lassen.

  python hindcast/strahlung/stationshorizont.py --dem wind_daten/dem50.npy --aus station_horizon.json
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np

HIER = Path(__file__).resolve().parent
sys.path[:0] = [str(HIER), str(HIER.parent / "wind")]
import daten  # noqa: E402
import gelaende as G  # noqa: E402
import strahlung as R  # noqa: E402

UEBER_BODEN = {"SMN": 2.0, "IMIS": 4.0}


def liste():
    """[(Netz, Code, Breite, Länge)] aller SwissMetNet- und IMIS-Stationen."""
    smn = csv.DictReader(io.StringIO(daten._hole(f"{daten.SMN}/ogd-smn_meta_stations.csv").decode("latin-1")), delimiter=";")
    imis = csv.DictReader(io.StringIO(daten._hole(f"{daten.IMIS}/stations.csv").decode()))
    return ([("SMN", r["station_abbr"].strip(), float(r["station_coordinates_wgs84_lat"]), float(r["station_coordinates_wgs84_lon"]))
             for r in smn if r["station_coordinates_wgs84_lat"]]
            + [("IMIS", r["station_code"], float(r["lat"]), float(r["lon"])) for r in imis])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dem", required=True)
    p.add_argument("--aus", required=True)
    a = p.parse_args()
    st, Z0 = liste(), daten.dem50(a.dem)
    e, n = G.punkte_lv95([s[3] for s in st], [s[2] for s in st])
    z = G.bilinear(Z0, e, n)
    ok = np.isfinite(z)
    st, e, n, z = [s for s, g in zip(st, ok) if g], e[ok], n[ok], z[ok]
    H = R.horizont_punkte(np.nan_to_num(Z0), e, n, G.X0, G.Y1, z0=z + [UEBER_BODEN[s[0]] for s in st], n_az=72)
    zeilen = [f'  {json.dumps(f"{s[0]}:{s[1]}")}: {json.dumps(np.round(h * 10).astype(int).tolist(), separators=(",", ":"))}'
              for s, h in sorted(zip(st, H), key=lambda x: x[0][:2])]
    kopf = {"source": "Copernicus GLO-30 (ESA), 50 m; built by hindcast/strahlung/stationshorizont.py in gianio/snow-research-2",
            "unit": "0.1 degree above the horizontal, 72 directions from north clockwise"}
    Path(a.aus).write_text("{" + json.dumps(kopf)[1:-1] + ',\n "stations": {\n' + ",\n".join(zeilen) + "\n }}\n")
    print(len(st), "Stationen,", Path(a.aus).stat().st_size // 1024, "KB; ausserhalb des Höhenmodells:", int((~ok).sum()))


if __name__ == "__main__":
    main()
