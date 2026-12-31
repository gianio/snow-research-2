"""Echter Geländeschatten im SNOWPACK-Lauf: MeteoIO-Filter SHADE mit dem Horizont des Profilorts.

run_model.py (run_mode horizon) schreibt je Lauf eine Horizont-Datei (Richtung, Höhenwinkel) und setzt
p["horizon_file"]. Der Filter nimmt der Globalstrahlung den direkten Anteil, solange die Sonne hinter
dem Horizont steht (Aufteilung direkt/diffus mit dem Modell von MeteoIO); SNOWPACK projiziert danach
wie immer auf den Hang (SW_MODE = INCOMING). Ohne horizon_file bleibt die ini unverändert."""

EDITS = [("variant_a/snowpack_runner.py",
          "ISWR::arg1::max = 1500\n",
          "ISWR::arg1::max = 1500\n"
          "{('ISWR::filter2 = SHADE' + chr(10) + 'ISWR::arg2::infile = ' + str(p['horizon_file']) + chr(10)) "
          "if p.get('horizon_file') else ''}")]
