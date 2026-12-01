"""Lücken im ICON-Archiv füllen (immer angewendet).

Das Historical-Forecast-Archiv hat einzelne lange Lücken, z. B. ICON-D2 ab 14.01.2024 18 UTC
33 h an allen Punkten. SNOWPACK überbrückt höchstens MAX_GAP_SIZE = 24 h und hört dann
ohne Fehlercode auf ("No valid data"): der Rest des Winters fehlt. Die Abdeckung liegt trotzdem
über FORCING_MIN_COVERAGE, darum greift der normale Archiv-Rückfall nicht (und mit no_era5
ohnehin nicht). Hier werden nur die fehlenden Stunden aus dem Archiv (ERA5) ergänzt, wenn eine
Lücke länger als 12 h ist; alle anderen Stunden bleiben ICON."""
EDITS = [(
    "variant_a/forcing.py",
    '''    if _coverage(h) < config.FORCING_MIN_COVERAGE:
        notes.append(f"coverage {_coverage(h)*100:.0f}% after all sources")''',
    '''    _t = h.get("time") or []
    _run, _gap = 0, 0
    for _i in range(len(_t)):
        if all((h.get(v) or [None] * len(_t))[_i] is not None for v in _NEED):
            _run = 0
        else:
            _run += 1
            _gap = max(_gap, _run)
    if _gap > 12 and _coverage(h) >= config.FORCING_MIN_COVERAGE:      # hindcast: lange Lücke
        d, why = _fetch_json(OPEN_METEO_ARCHIVE_URL, base)
        ha = (d or {}).get("hourly") or {}
        if ha.get("time"):
            h, n = _splice(h, ha)
            if n:
                used["archive_gap"] = n
                notes.append(f"gap {_gap} h: {n} h from archive")
        else:
            notes.append(f"gap {_gap} h, archive: {why or 'no data'}")
    if _coverage(h) < config.FORCING_MIN_COVERAGE:
        notes.append(f"coverage {_coverage(h)*100:.0f}% after all sources")''',
)]
