"""Winderosion in SNOWPACK einschalten (SNOW_EROSION = TRUE).

Bei starkem Wind trägt SNOWPACK lockeren Oberflächenschnee ab; darunter kommen ältere, dichtere
oder harte Schichten an die Oberfläche (Windharsch, abgeblasene Hänge). Heute bleibt der lockere
Neuschnee überall liegen -> die App zeigt fast überall Pulver."""
EDITS = [(
    "variant_a/snowpack_runner.py",
    '''CANOPY = FALSE
CHANGE_BC = FALSE''',
    '''CANOPY = FALSE
SNOW_EROSION = TRUE
CHANGE_BC = FALSE''',
)]
