"""Stufe 1 -> Merkmale. Eine Funktion für Training und Anwendung, nach Namen (nie nach Position).

Gruppen (Präfix im Namen):
    va.*      SNOWPACK / Variante A an der Zelle, wie die App gewichtet
    st.*      snowclass-Zustand der Oberfläche (eigene Physik, gemessenes Wetter)
    fo.*      Geländeformen (Rinne, Grat, Rauigkeit)
    ge.*      Gelände der Zelle
    kx.*      Kontext (Exposition der Meldung, Jahreszeit, Stunde)
    kl.*      Klassen der bestehenden Modelle (App ski6 mit RF, ski18, Regelwerk, Kombination)
              -> so arbeiten die schon gelernten Modelle in der neuen Stufe mit, statt ersetzt zu werden.

Das Modell speichert die Liste seiner Namen; fehlt ein Merkmal in einer Zeile, steht NaN (der Gradient-
Boosting-Klassierer kann damit umgehen). Ein neues Merkmal ändert alte Modelle nicht.
"""
from __future__ import annotations

import math

import numpy as np

MERKMAL_VERSION = 1

STATE_FIELDS = ["hs", "swe", "albedo", "loose_cm", "loose_rho", "facet", "hoar", "new24", "new72", "age_h",
                "storm_new", "crust_cm", "crust_kind", "crust_depth", "soft_below", "lwc", "wet_depth", "wet_phase",
                "rained", "mf_cycles", "cc", "frz12", "melt12", "drift_cm", "erode_cm", "expo_tr", "w_tr", "storm_h",
                "scour_h", "sun_h48", "rain24", "now_T", "now_Q", "now_sw", "now_u", "now_melt"]
SIDES = ("north", "south", "flat")

# Klassenlisten der bestehenden Modelle (Reihenfolge = Code). Fest hier, damit ein Modell nicht vom
# Stand des App-Repos abhängt; unbekannte Werte -> NaN.
SKI6 = None
SKI18 = None
SNOWCLASS = ["fresh_powder", "compact", "firn", "breakable_crust", "wind_pressed", "wet_snow", "hard_ice", "snow_free"]


def _codes():
    global SKI6, SKI18
    if SKI6 is None:
        try:
            from variant_a import classify as VCL
            SKI6, SKI18 = list(VCL.SKI6_LABELS), list(VCL.SKI_LABELS)
        except Exception:                      # noqa: BLE001
            SKI6, SKI18 = [], []
    return SKI6, SKI18


def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def zeile_merkmale(r: dict) -> dict:
    """Alle Merkmale einer Zeile als {name: wert}."""
    ski6, ski18 = _codes()
    f = {}
    for k, v in (r.get("va") or {}).items():
        f["va." + k] = _num(v)
    st = r.get("state") or {}
    for k in STATE_FIELDS:
        if k in st:
            f["st." + k] = _num(st[k])
    for k, v in (r.get("forms") or {}).items():
        f["fo." + k] = _num(v)
    for k, v in (r.get("imis") or {}).items():          # gemessene Oberflächentemperatur (imis_tss.py)
        f["im." + k] = _num(v)
    for k, v in (r.get("zyklen") or {}).items():        # Verlauf der Oberflächentemperatur (tss_zyklen.py)
        f["zy." + k] = _num(v)
    tz = r.get("terrain") or {}
    if tz:
        asp = math.radians(_num(tz.get("aspect")) if tz.get("aspect") is not None else 0.0)
        sl = _num(tz.get("slope"))
        f.update({"ge.elev": _num(tz.get("elev")), "ge.slope": sl, "ge.east": math.sin(asp) * sl / 45,
                  "ge.north": math.cos(asp) * sl / 45, "ge.svf": _num(tz.get("svf")), "ge.tpi_s": _num(tz.get("tpi_s")),
                  "ge.tpi_l": _num(tz.get("tpi_l")), "ge.rough": _num(tz.get("rough"))})
    for s in SIDES:
        f["kx.side_" + s] = 1.0 if r.get("side") == s else 0.0
    mo = r.get("month")
    if mo is not None:
        f["kx.mon_sin"], f["kx.mon_cos"] = math.sin(2 * math.pi * mo / 12), math.cos(2 * math.pi * mo / 12)
    f["kx.hour"] = _num(r.get("hour"))
    f["kl.ski6"] = float(ski6.index(r["ski6"])) if r.get("ski6") in ski6 else np.nan
    f["kl.ski18"] = float(ski18.index(r["ski18"])) if r.get("ski18") in ski18 else np.nan
    f["kl.rules"] = float(SNOWCLASS.index(r["rules"])) if r.get("rules") in SNOWCLASS else np.nan
    f["kl.rules_rid"] = _num(r.get("rules_rid"))
    f["kl.comb"] = float(SNOWCLASS.index(r["comb"])) if r.get("comb") in SNOWCLASS else np.nan
    f["kl.comb_rid"] = _num(r.get("comb_rid"))
    for k in ("kl.rules_rid", "kl.comb_rid", "st.crust_kind"):      # Codes: negativ = keine Angabe
        if k in f and not np.isnan(f[k]) and f[k] < 0:
            f[k] = np.nan
    return f


def namen(rows, ohne=()) -> list[str]:
    """Merkmalsnamen aus Trainingszeilen (sortiert, fest), ohne Gruppen in `ohne` (z. B. ('kl.',))."""
    s = set()
    for r in rows:
        s.update(zeile_merkmale(r))
    return sorted(n for n in s if not any(n.startswith(p) for p in ohne))


def matrix(rows, names) -> np.ndarray:
    X = np.full((len(rows), len(names)), np.nan, np.float64)
    ix = {n: i for i, n in enumerate(names)}
    for j, r in enumerate(rows):
        for k, v in zeile_merkmale(r).items():
            i = ix.get(k)
            if i is not None:
                X[j, i] = v
    return X
