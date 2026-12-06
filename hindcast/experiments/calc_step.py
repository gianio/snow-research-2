"""SNOWPACK-Rechenschritt in Minuten (Standard 30). NEUTRAL schaltet die adaptive Schrittweite ab
(Snowpack.cc: nur für nicht-neutrale Schichtung) und stürzte mit 30 min in 55 % der Läufe ab."""


def edits(params):
    m = int(params.get("calc_step", 30))
    return [("variant_a/snowpack_runner.py", "CALC_STEP_MIN = 30", f"CALC_STEP_MIN = {m}")]
