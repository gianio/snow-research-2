"""NEUTRAL-Schichtung mit Rückfall (Teil C, Punkt 2).

NEUTRAL behebt die zu kalte Oberfläche fast ganz (C1: -1.9 statt -6.5 °C), aber SNOWPACK schaltet
für NEUTRAL die adaptive Zeitschrittweite ab (Snowpack.cc) und rund die Hälfte der Läufe stürzt ab.
Hier: ATMOSPHERIC_STABILITY = NEUTRAL; stürzt ein Lauf ab, wird er einmal mit MO_MICHLMAYR wiederholt
(genau wie die App es heute schon für SOIL_FLUX macht). Jeder Rückfall wird im Log mit
STABILITY_FALLBACK gemeldet, damit der Anteil gezählt werden kann."""
EDITS = [
    ("variant_a/snowpack_runner.py", "ATMOSPHERIC_STABILITY = MO_MICHLMAYR", "ATMOSPHERIC_STABILITY = NEUTRAL"),
    ("variant_a/snowpack_runner.py",
     '''    # SOIL_FLUX (the autumn ground heat) made ~5% of the runs crash where''',
     '''    if p.returncode != 0:
        try:
            _t0 = open(ini).read()
        except OSError:
            _t0 = ""
        if "ATMOSPHERIC_STABILITY = NEUTRAL" in _t0:
            _alt = ini[:-4] + "_mo.ini" if ini.endswith(".ini") else ini + ".mo"
            _ro = os.path.join(os.path.dirname(os.path.dirname(ini)), "runs",
                               os.path.splitext(os.path.basename(ini))[0])
            for _f in glob.glob(os.path.join(_ro, "*.pro")):
                try:
                    os.remove(_f)
                except OSError:
                    pass
            with open(_alt, "w") as f:
                f.write(_t0.replace("ATMOSPHERIC_STABILITY = NEUTRAL", "ATMOSPHERIC_STABILITY = MO_MICHLMAYR"))
            print(f"STABILITY_FALLBACK {os.path.basename(ini)}", flush=True)
            p = subprocess.run([config.SNOWPACK_BIN, "-c", _alt, "-e", end],
                               capture_output=True, text=True, env=env, cwd=os.path.dirname(ini))
    # SOIL_FLUX (the autumn ground heat) made ~5% of the runs crash where'''),
]
