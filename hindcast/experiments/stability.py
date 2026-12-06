"""Stabilitätskorrektur der turbulenten Flüsse (SNOWPACK ATMOSPHERIC_STABILITY), Standard MO_MICHLMAYR.
A zeigte: bei Windstille ist die Oberfläche im Modell viel zu kalt (stabile Schichtung dämpft den
Wärmeaustausch zu stark?). Werte: NEUTRAL, RICHARDSON, MO_HOLTSLAG, MO_STEARNS, MO_LOG_LINEAR, ..."""


def edits(params):
    v = str(params.get("stability", "MO_MICHLMAYR"))
    return [("variant_a/snowpack_runner.py", "ATMOSPHERIC_STABILITY = MO_MICHLMAYR", f"ATMOSPHERIC_STABILITY = {v}")]
