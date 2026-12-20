"""Pixel-Modell der Schneeoberfläche (25 m): Strahlung, Luft, Wind und Oberflächentemperatur jede Stunde.

Was es nimmt (frei verfügbar, fertig gerechnet, wo es das gibt):
    Gelände      swissALTIregio (swisstopo) -> 25 m: Höhe, Neigung, Exposition, Horizont, Himmelsanteil,
                 Windexposition (snowclass.terrain)
    Strahlung    MeteoSwiss Satellit stündlich (~2 km): Direktstrahlung senkrecht zur Sonne und Streulicht
                 OHNE Geländeschatten -> Schatten und Hang auf 25 m selbst; einfallende Langwelle (SDL)
    Luft         IMIS-Stationen stündlich (SLF): je Stunde Höhenkurve durch die Stationen + Rest-Interpolation
    Wind         IMIS-Wind- und Schneestationen stündlich -> Geländeanpassung nach MicroMet (Liston & Elder 2006)
    Prüfung      IMIS-Oberflächentemperatur (Infrarot), Satelliten-Oberflächentemperatur (LST, klar)
Selbst gerechnet: Energiebilanz der Schneeoberfläche je Pixel, Nachführung an der gemessenen IMIS-
Oberflächentemperatur (Messwert unverändert an der Station, Korrekturfeld dazwischen).
Live (später): KENDA-CH1 / ICON-CH1 von MeteoSwiss (1 km, stündlich) statt Stationen für Luft und Wind.
"""
