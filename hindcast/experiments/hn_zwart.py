"""Neuschnee-Dichte nach Zwart (Temperatur, Feuchte und Wind) statt LEHNING_NEW.

Zwart gibt bei Wind deutlich dichteren Neuschnee (windgepresst), bei Kälte und Windstille
leichten. Ziel: windbeeinflusste Oberflächen als dicht/hart statt als Pulver."""
EDITS = [(
    "variant_a/snowpack_runner.py",
    '''CHANGE_BC = FALSE
[FILTERS]''',
    '''CHANGE_BC = FALSE
[SNOWPACKADVANCED]
HN_DENSITY = PARAMETERIZED
HN_DENSITY_PARAMETERIZATION = ZWART
[FILTERS]''',
)]
