"""Langwelle aus dem umgebenden Gelände an geneigten Hängen (setzt ilwr_cloud voraus).

Ein Hang mit Neigung b sieht nur den Anteil Vf = (1 + cos b) / 2 des Himmels; den Rest füllt
Gelände, das etwa mit Lufttemperatur (Schnee: höchstens 0 °C) strahlt und wärmer ist als der
Himmel. ILWR_Hang = Vf * ILWR_Himmel + (1 - Vf) * 0.98 * sigma * T_Gelände^4.
A zeigte: Nordhänge und steile Hänge im Modell zu kalt."""
EDITS = [
    ("variant_a/forcing.py",
     '''def hourly_to_smet(pid, lat, lon, elev, hourly, dst: Path):''',
     '''def _ilwr_terrain(s, ta_c, slope):
    import math
    if s == "-999" or ta_c is None or not slope:
        return s
    vf = (1.0 + math.cos(math.radians(slope))) / 2.0
    tt = min(ta_c, 0.0) + 273.15
    return f"{vf * float(s) + (1.0 - vf) * 0.98 * 5.670374e-8 * tt ** 4:.1f}"


def hourly_to_smet(pid, lat, lon, elev, hourly, dst: Path):'''),
    ("variant_a/forcing.py",
     '''{_ilwr(ta, rhf, g(CC, i))}")''',
     '''{_ilwr_terrain(_ilwr(ta, rhf, g(CC, i)), ta, hourly.get("_slope"))}")'''),
    ("variant_a/forcing.py",
     '''            hourly_to_smet(r["id"], r["lat"], r["lon"], r["elev"], hh,''',
     '''            hh["_slope"] = r.get("slope") or 0.0
            hourly_to_smet(r["id"], r["lat"], r["lon"], r["elev"], hh,'''),
]
