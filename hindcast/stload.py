"""Speicherschonendes Einlesen der Stations-Zeilen (station_run.py).

Jede Zeile wird einzeln gelesen; Listen werden sofort zu float32-Arrays (None -> NaN),
leere Listen zu None. Mit `drop` lassen sich grosse Felder (mod, obs) weglassen.
"""
from __future__ import annotations

import glob
import json

import numpy as np


def _compact(v):
    if isinstance(v, list):
        if not v:
            return None
        if all(x is None or isinstance(x, (int, float)) for x in v):
            return np.array([np.nan if x is None else x for x in v], np.float32)
        return v
    if isinstance(v, dict):
        return {k: _compact(x) for k, x in v.items()}
    return v


def iter_rows(pat, drop=()):
    for f in sorted(glob.glob(pat)):
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                for k in drop:
                    r.pop(k, None)
                yield {k: _compact(v) for k, v in r.items()}


def has(x):
    return x is not None and len(x) > 0
