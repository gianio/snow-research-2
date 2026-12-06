"""Langwellige Einstrahlung (ILWR) selbst rechnen und in die SMET schreiben.

Bisher erzeugt MeteoIO ILWR (ALLSKY_LW, Unsworth) mit einer Bewölkung, die es aus der
Sonnenstrahlung schätzt -- nachts gibt es keine, die Bewölkung wird fortgeschrieben, die
Einstrahlung unter Nachtwolken unterschätzt, die Oberfläche kühlt zu stark aus und
facettiert. Hier dieselbe Formel (Dilley & O'Brien 1998 klar, Unsworth & Monteith 1975
bewölkt -- wie im ini), aber mit der Gesamtbewölkung des Wettermodells, Stunde für Stunde.
Fehlt die Bewölkung, bleibt ILWR -999 und MeteoIO erzeugt sie wie bisher."""
EDITS = [
    ("variant_a/forcing.py",
     '''def hourly_to_smet(pid, lat, lon, elev, hourly, dst: Path):''',
     '''def _ilwr(ta_c, rhf, cc):
    """ILWR [W/m2] aus Lufttemperatur [degC], rel. Feuchte [0-1], Bewölkung [%]."""
    import math
    if ta_c is None or cc is None:
        return "-999"
    T = ta_c + 273.15
    rh = 0.7 if rhf is None else rhf
    e0 = rh * 0.6112 * math.exp(17.62 * ta_c / (243.12 + ta_c))      # kPa
    w = 4650.0 * e0 / T                                              # kg/m2
    clr = 59.38 + 113.7 * (T / 273.16) ** 6 + 96.96 * math.sqrt(w / 25.0)
    sb = 5.670374e-8 * T ** 4
    c = min(1.0, max(0.0, cc / 100.0))
    eps = (1.0 - 0.84 * c) * (clr / sb) + 0.84 * c
    return f"{eps * sb:.1f}"


def hourly_to_smet(pid, lat, lon, elev, hourly, dst: Path):'''),
    ("variant_a/forcing.py",
     '''    IS = hourly.get("shortwave_radiation", [])''',
     '''    IS = hourly.get("shortwave_radiation", [])
    CC = hourly.get("cloud_cover", [])'''),
    ("variant_a/forcing.py",
     '''"fields       = timestamp TA RH VW DW PSUM PSUM_PH ISWR", "[DATA]"]''',
     '''"fields       = timestamp TA RH VW DW PSUM PSUM_PH ISWR ILWR", "[DATA]"]'''),
    ("variant_a/forcing.py",
     '''{max(0.0,isw or 0.0):.1f}")''',
     '''{max(0.0,isw or 0.0):.1f} {_ilwr(ta, rhf, g(CC, i))}")'''),
]
