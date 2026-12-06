"""Über 2000 m den Wind für SNOWPACK teilweise aus dem freien Wind auf 700 hPa nehmen.

Der 10-m-Wind von ICON ist über Graten geglättet und zu schwach; SNOWPACK verdichtet
Neuschnee mit dem Wind. Gewicht des 700-hPa-Winds: 0 bei 2000 m, linear bis 0.5 bei
3000 m und darüber; nie schwächer als der 10-m-Wind, höchstens 35 m/s."""
EDITS = [
    ("variant_a/forcing.py",
     '''    DW = hourly.get("wind_direction_10m", [])''',
     '''    DW = hourly.get("wind_direction_10m", [])
    V7 = hourly.get("wind_speed_700hPa", [])
    wgt = min(0.5, max(0.0, (elev - 2000.0) / 2000.0))'''),
    ("variant_a/forcing.py",
     '''ta = g(TA, i); rh = g(RH, i); p = g(P, i); vw = g(VW, i); dw = g(DW, i); isw = g(IS, i)''',
     '''ta = g(TA, i); rh = g(RH, i); p = g(P, i); vw = g(VW, i); dw = g(DW, i); isw = g(IS, i)
        v7 = g(V7, i)
        if wgt > 0 and vw is not None and v7 is not None:
            vw = min(35.0, max(vw, (1 - wgt) * vw + wgt * v7))'''),
]
