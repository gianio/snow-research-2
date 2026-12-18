"""Stufenmodell der Schneeoberfläche: Physik -> Regeln -> gelernte Grobklasse -> Feinklasse.

    Stufe 1  Physik      SNOWPACK (Variante A, wie die App) + snowclass (eigene Oberflächenphysik).
                         Liefert Kennwerte und das Tor «Schnee ja / nein» (deterministisch).
    Stufe 2  gelernt     Grobklasse (5 Kategorien wie SF) aus allen Kennwerten der Stufe 1 und den
                         Klassen der bestehenden Modelle (App-RF, Regelwerk, Kombination).
                         Trainiert an allen Quellen mit Label (SF, Schneeprofile, App-Meldungen).
    Stufe 3  Regeln      Feinklasse der App (8 Klassen) innerhalb der Grobklasse, mit Begründung.
                         Nur Physik + Regeln; Schneeprofile prüfen den Untergrund (Kruste auf weich).

Siehe hindcast/stufen/README.md. Datenschutz: Zielzeilen und Modelle nur verschlüsselt.
"""
VERSION = "1.0"
