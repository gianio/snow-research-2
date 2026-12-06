"""Kein ERA5-Rückfall: Liefern die ICON-Modelle (CH1, CH2, D2) einen Wetterpunkt nicht zu
mindestens FORCING_MIN_COVERAGE, bekommt er keinen Antrieb und seine Profile fallen weg,
statt mit dem groben ERA5 (25 km) gerechnet zu werden."""
EDITS = [(
    "variant_a/forcing.py",
    '''    if _coverage(h) < config.FORCING_MIN_COVERAGE:
        d, why = _fetch_json(OPEN_METEO_ARCHIVE_URL, base)''',
    '''    if False and _coverage(h) < config.FORCING_MIN_COVERAGE:      # hindcast: kein ERA5
        d, why = _fetch_json(OPEN_METEO_ARCHIVE_URL, base)''',
)]
