"""Regen/Schnee-Aufteilung: Mittelpunkt der Feuchttemperatur-Kurve (PSUM_PH im Antrieb).

SNOWPACK bekommt den Regenanteil fertig als PSUM_PH (variant_a/forcing.py, liquid_fraction) und
ignoriert darum THRESH_RAIN. Diese Kurve steht in config/model_params.yaml (wetbulb_center_c, Standard 1.0 °C).
Parameter: wb_center (°C)."""


def edits(params):
    c = float(params.get("wb_center", 1.0))
    return [("config/model_params.yaml", "wetbulb_center_c: 1.0", f"wetbulb_center_c: {c:g}")]
