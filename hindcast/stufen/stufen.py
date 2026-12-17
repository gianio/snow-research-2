"""Stufe 1 (Tor Schnee ja/nein) und Stufe 3 (Feinklasse innerhalb der Grobklasse), beide deterministisch.

Stufe 2 (gelernt) steht in modell.py. Zusammen:

    tor = stufe1(m)                       # 'kein_schnee' oder None
    p   = modell.wahrscheinlichkeiten(..) # Grobklasse (5), nur wenn Schnee
    fein, warum = stufe3(grob, m)         # 8 App-Klassen, mit Begründung

Alle Schwellen stehen in PARAM (versioniert mit STUFEN_VERSION); geändert werden sie nur zusammen mit
einer Prüfung (pruefung.py), die zeigt, dass es besser wird.
"""
from __future__ import annotations

import math

STUFEN_VERSION = 2   # 2: Tor «kein Schnee» nur, wenn beide Physik-Modelle es sagen

PARAM = {
    "hs_min_cm": 5.0,          # Stufe 1: weniger Schnee = kein Schnee ...
    "tor": "beide",            # ... wenn SNOWPACK UND snowclass das sagen ('beide') oder nur SNOWPACK ('snowpack')
    "firn_zyklen": 2.0,        # Schmelz-Gefrier-Zyklen für Sulz (snowclass)
    "firn_basis_cm": 10.0,     # tragende gefrorene Basis unter dem Sulz (SNOWPACK, wie SULZ_BASE_MIN)
    "nass_tief_cm": 15.0,      # nasse Schicht tiefer als das: Nassschnee statt Firn
    "wind_index": 0.45,        # SNOWPACK Wind-Index (wie classify.WIND_MIN)
    "wind_cm": 3.0,            # snowclass: so viel umgelagert (Ablagerung + Erosion) in den letzten Stunden
    "eis_dichte": 550.0,       # Oberflächendichte kg/m3, ab der es hart/eisig ist
    "unsicher_p": 0.45,        # Stufe 2: höchste Wahrscheinlichkeit darunter -> als unsicher markieren
}
RAIN_CRUST, WIND_CRUST = 2, 3  # wie snowclass.engine


def _g(m, k, d=math.nan):
    v = m.get(k, d)
    return d if v is None or (isinstance(v, float) and math.isnan(v)) else v


def stufe1(m: dict, p: dict = PARAM):
    """'kein_schnee' wenn die Physik keinen Schnee sieht, sonst None.

    'beide': SNOWPACK und snowclass müssen unter der Schwelle liegen (fehlt eines, entscheidet das andere).
    Erster Lauf mit nur SNOWPACK: 6-7 % «kein Schnee», wo Beobachter Schnee meldeten -> zu streng."""
    hmin = p["hs_min_cm"]
    va, st = _g(m, "va.total_hs_cm"), _g(m, "st.hs")
    if p.get("tor", "beide") == "snowpack":
        hs = va if not math.isnan(va) else st
        return None if math.isnan(hs) else ("kein_schnee" if hs < hmin else None)
    vals = [x for x in (va, st) if not math.isnan(x)]
    return "kein_schnee" if vals and all(x < hmin for x in vals) else None


def stufe3(grob: str, m: dict, p: dict = PARAM):
    """(Feinklasse, Begründung) innerhalb der Grobklasse."""
    if grob == "kein_schnee":
        return "snow_free", "kein Schnee (Physik)"
    if grob == "locker_neu":
        return "fresh_powder", "lockerer Neuschnee"
    if grob == "locker_kantig":
        return "fresh_powder", "lockerer, kantig aufgebauter Altschnee (fährt wie Pulver)"
    if grob == "bruechig":
        return "breakable_crust", "Kruste über weichem Schnee"
    if grob == "feucht":
        zyk = max(_g(m, "st.mf_cycles", 0.0), 2.0 if _g(m, "va.mf_base_cm", 0.0) >= p["firn_basis_cm"] else 0.0)
        tief = max(_g(m, "st.wet_depth", 0.0), _g(m, "va.soft_top_cm", 0.0))
        if zyk >= p["firn_zyklen"] and tief < p["nass_tief_cm"]:
            return "firn", f"aufgeweicht über tragender Basis ({zyk:.0f} Zyklen, nass {tief:.0f} cm)"
        return "wet_snow", f"durchfeuchtet (nass {tief:.0f} cm, {zyk:.0f} Zyklen)"
    if grob == "tragfaehig":
        if _g(m, "st.crust_kind", 0) == RAIN_CRUST:
            return "hard_ice", "Regenkruste"
        if _g(m, "va.surface_density", 0.0) >= p["eis_dichte"] and _g(m, "va.surface_lw", 0.0) <= 0.0:
            return "hard_ice", "sehr dichte, gefrorene Oberfläche"
        wind = _g(m, "va.wind_scour", 0.0) >= p["wind_index"] or _g(m, "st.crust_kind", 0) == WIND_CRUST or \
            (_g(m, "st.drift_cm", 0.0) + _g(m, "st.erode_cm", 0.0)) >= p["wind_cm"]
        if wind:
            return "wind_pressed", "vom Wind gepresst oder abgeblasen"
        if _g(m, "st.mf_cycles", 0.0) >= p["firn_zyklen"] and _g(m, "st.lwc", 0.0) <= 0.0:
            return "hard_ice", "gefrorener Sulz"
        return "compact", "gesetzt, trägt"
    raise ValueError(grob)
