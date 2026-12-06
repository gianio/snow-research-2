"""Neuschnee-Dichte nach Zwart (Temperatur, Feuchte und Wind) statt LEHNING_NEW.

Zwart gibt bei Wind deutlich dichteren Neuschnee (windgepresst), bei Kälte und Windstille
leichten. Ziel: windbeeinflusste Oberflächen als dicht/hart statt als Pulver."""
EDITS = [(
    "variant_a/snowpack_runner.py",
    '''[FILTERS]
TA::filter1''',
    '''[SNOWPACKADVANCED]
HN_DENSITY = PARAMETERIZED
HN_DENSITY_PARAMETERIZATION = ZWART
[FILTERS]
TA::filter1''',
)]
