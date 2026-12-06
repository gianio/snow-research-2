"""Winderosion in SNOWPACK einschalten (SNOW_EROSION = FREE, Abschnitt [SnowpackAdvanced]).

Bei starkem Wind trägt SNOWPACK lockeren Oberflächenschnee ab; darunter kommen ältere, dichtere
oder harte Schichten an die Oberfläche (Windharsch, abgeblasene Hänge). Heute bleibt der lockere
Neuschnee überall liegen -> die App zeigt fast überall Pulver.
FREE: Erosion nur aus dem Wind, ohne gemessene Schneehöhe (TRUE hiesse HS_DRIVEN und bräuchte sie;
im Abschnitt [SNOWPACK] wird der Schlüssel gar nicht gelesen -- so war es im ersten Versuch)."""
EDITS = [(
    "variant_a/snowpack_runner.py",
    '''[FILTERS]
TA::filter1''',
    '''[SNOWPACKADVANCED]
SNOW_EROSION = FREE
[FILTERS]
TA::filter1''',
)]
