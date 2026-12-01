"""Neuschnee-Dichte nach Pahaut statt LEHNING_NEW (SNOWPACK-Standard).

Pahaut: rho = 109 + 6*(TA - 0 degC) + 26*sqrt(VW); bei -5 degC und 3 m/s ~124 kg/m3,
LEHNING_NEW dort ~60 kg/m3. Ziel: weniger lockerer Neuschnee -> kleinerer Temperaturgradient
-> weniger kantige Körner (FC) und weniger "zu weich, zu leicht" über 2000 m."""
EDITS = [(
    "variant_a/snowpack_runner.py",
    '''CHANGE_BC = FALSE
[FILTERS]''',
    '''CHANGE_BC = FALSE
[SNOWPACKADVANCED]
HN_DENSITY = PARAMETERIZED
HN_DENSITY_PARAMETERIZATION = PAHAUT
[FILTERS]''',
)]
