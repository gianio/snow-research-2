"""Auflösung der Oberfläche. SNOWPACK legt Neuschnee in Elementen von HEIGHT_NEW_ELEM an. Ohne gemessene
Schneehöhen (ENFORCE_MEASURED_SNOW_HEIGHTS = FALSE, wie in der App) ist das 2 x MINIMUM_L_ELEMENT
= 2 x 0.25 cm = 0.5 cm; die oft genannten 2 cm gelten nur mit gemessener Schneehöhe. Danach legt
COMBINE_ELEMENTS ähnliche dünne Elemente wieder zusammen (Schwelle aus HEIGHT_NEW_ELEM).
Parameter: new_elem (m), min_elem (m), combine (true/false). Abschnitt [SnowpackAdvanced]."""


def edits(params):
    lines = ["[SnowpackAdvanced]"]
    if "min_elem" in params:
        lines.append(f"MINIMUM_L_ELEMENT = {float(params['min_elem']):.5f}")
    if "new_elem" in params:
        lines.append(f"HEIGHT_NEW_ELEM = {float(params['new_elem']):.4f}")
    if "combine" in params:
        lines.append(f"COMBINE_ELEMENTS = {'TRUE' if params['combine'] else 'FALSE'}")
    return [("variant_a/snowpack_runner.py", "CHANGE_BC = FALSE\n", "CHANGE_BC = FALSE\n" + "\n".join(lines) + "\n")]
