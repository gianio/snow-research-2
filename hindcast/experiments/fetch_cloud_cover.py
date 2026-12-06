"""Gesamtbewölkung (%) zusätzlich holen. Ändert an der Rechnung nichts, solange kein
anderer Baustein sie verwendet."""
EDITS = [(
    "variant_a/forcing.py",
    '''_VARS = ["temperature_2m", "relative_humidity_2m", "precipitation",
         "wind_speed_10m", "wind_direction_10m", "shortwave_radiation"]''',
    '''_VARS = ["temperature_2m", "relative_humidity_2m", "precipitation",
         "wind_speed_10m", "wind_direction_10m", "shortwave_radiation", "cloud_cover"]''',
)]
