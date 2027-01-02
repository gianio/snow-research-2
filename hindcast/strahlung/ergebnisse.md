# Sonne je Fleck: was am Hang wirklich ankommt

Code: `strahlung.py` (Sonne, Horizont, klarer Himmel), `uebertragen.py` (die Korrektur), `oberflaeche.py` (schnelle Schmelzrechnung zum Prüfen), `sf_kette.py` und `sf_sonne.py` (Prüfung an Meldungen), `test_strahlung.py`. Nur Kennzahlen je Gruppe.

## Kurz

- **Fehler heute:** Die App mittelt die gemessenen W/m² der nächsten Stationen. Steht eine Station im Winter im Bergschatten, gilt der ganze Umkreis als trüb, auch der freie Südhang. Im Dezember bekommt die Hälfte der Wetterpunkte bei klarem Himmel über 15 % zu wenig Sonne, jeder fünfte über 30 %.
- **Korrektur:** Übertragen wird die Klarheit des Himmels statt der W/m². Der Schatten kommt genau einmal dazu, am Fleck selbst.
- **Bestätigt an Messungen:** Fehler in klaren Stunden im Dezember und Januar ab 1500 m: 57 auf 34 W/m².
- **Bestätigt an Meldungen** mit dem ganzen Schneemodell an den 3 am stärksten betroffenen Punkten: Südhang im Dezember und Januar, richtige Gruppe **45 auf 62 %**. Von Februar bis April kein Unterschied.

## Die Korrektur

1. **Klarheit statt W/m²** (`sonne_am_ort`): gemessen geteilt durch das, was an dieser Station bei klarem Himmel mit ihrem eigenen Horizont ankäme. Es zählen nur Stunden, in denen die Station selbst Sonne haben kann.
2. **Höhe** (`hoehenfaktor`): je Höhenband etwas mehr Sonne nach oben. Heute gilt für alle Bänder derselbe Wert.
3. **Schatten am Fleck** (`schatten_am_fleck`): einmal, aus dem 50-m- oder 250-m-Horizont. Heute steckt der Schatten der Station schon drin und der am Ort kommt nochmals dazu.

## Geprüft an Stationen

135 Stationen, die geprüfte jeweils weggelassen, Fehler (RMSE) in W/m²:

| | heute | korrigiert |
|---|---|---|
| alle, November bis April | 47 | 44 |
| ab 1500 m, November bis April | 59 | 53 |
| ab 1500 m, Dezember und Januar | 46 (Mittel −10 %) | 36 (−3 %) |
| dito, klare Stunden | 57 | **34** |

114 Schneefelder (gemessen: vom Schnee zurückgeworfene Sonne), Dezember und Januar: heute 55 W/m², korrigiert ohne Schatten am Ort 55, **mit Schatten am Ort 44** (r 0.76 auf 0.87). Der Schatten am Fleck gehört also dazu.

## Wie viel es am Fleck ausmacht

Südhänge von 25 bis 45° ab 1500 m, klarer 15. Dezember, kWh je m² Hang:

| Gegend | heute | korrigiert | Fläche, die heute über 25 % zu wenig bekommt |
|---|---|---|---|
| Grosser St. Bernhard | 1.3 | 4.4 | 99 % |
| Elm | 2.1 | 3.8 | 91 % |
| Furka | 2.8 | 4.1 | 81 % |
| Lauterbrunnen | 2.9 | 4.1 | 62 % |
| Disentis | 3.2 | 4.1 | 35 % |
| Julier | 3.4 | 4.3 | 22 % |
| Davos | 3.3 | 4.0 | 5 % |
| Prättigau | 3.5 | 4.1 | 2 % |

Nordhänge bleiben gleich. Auf flachem Boden bekommen 14 bis 28 % der Fläche heute über 25 % zu viel, weil der flache Lauf keinen Schatten kennt.

## Durch die ganze Kette (SNOWPACK)

150 Läufe mit der Rechnung der App an 3 stark betroffenen Punkten (w013, w094, w129). Südhang, Dezember und Januar: an 47 % der Tage eine andere Klasse, Pulver 65 auf 52 %, Kruste 10 auf 35 %, nass 1 auf 9 %, kantig 22 auf 4 %, Schneehöhe −14 cm. West und flach je 14 %, Ost 8 %, Nord 1 % der Tage anders. März und April höchstens 16 %.

Je nachdem, wie viel Sonne heute fehlt, ändert sich die Klasse am Südhang an 54 % (Sonne halbiert), 42 % (−33 %), 22 % (−16 %, mittlerer Punkt) oder 7 % der Tage (−3 %). Über alle Punkte grob ein Viertel der Südhang-Tage im Hochwinter.

## Geprüft an Meldungen, ganze Kette

5703 Meldungen je Seite im Umkreis von 25 km um die 3 Punkte, 202 Tage. Kartenklasse aus den Regeln, ohne die gelernte Korrektur der App. «Uneben» (Wind) kennt die Karte nicht und zählt bei «richtig» nicht mit.

**Dezember und Januar:**

| Südhang (683 Meldungen, 79 Tage) | gemeldet | Karte heute | nur Krusten-PR | nur Sonne | beides |
|---|---|---|---|---|---|
| locker | 35 % | 93 % | 92 % | 62 % | 60 % |
| Kruste | 45 % | 6 % | 7 % | 34 % | 37 % |
| feucht | 8 % | 1 % | 1 % | 4 % | 4 % |
| **richtige Gruppe** | | **45 %** | 46 % | 61 % | **62 %** |
| Kruste, Treffer minus Fehlalarm | | +0.07 | +0.09 | +0.33 | +0.33 |

Beides gegen heute: **+17 Prozentpunkte** (90 %: +12 bis +22). Das gilt in jeder der vier Gruppen aus Punkt und Winter: +10, +18, +21 und +44 (die letzte nur 23 Meldungen).

| flach (992 Meldungen, 79 Tage) | gemeldet | Karte heute | nur Krusten-PR | nur Sonne | beides |
|---|---|---|---|---|---|
| locker | 54 % | 87 % | 79 % | 83 % | 61 % |
| Kruste | 32 % | 11 % | 19 % | 15 % | 36 % |
| **richtige Gruppe** | | **65 %** | 67 % | 67 % | **74 %** |

Beides gegen heute: +9 Punkte (+5 bis +13). Der Gewinn kommt aber fast ganz von einem Punkt (w094, 51 auf 70 %). An den anderen zwei bleibt es im Winter 2025/26 gleich (81 auf 80 %, 82 auf 81 %), im Herbst 2026 ist es an w129 schlechter (60 auf 48 %, nur 25 Meldungen).

Nordhang: die Sonne ändert nichts, der Krusten-PR kostet dort 2 Punkte (69 auf 67 %). Februar bis April: kein Unterschied, an keiner Seite.

**Sonne und Krusten-PR gehören zusammen.** Allein bringt der PR an diesen 3 Punkten fast nichts: ohne richtige Sonne schmilzt der Südhang nicht, also gibt es keine Kruste zu zeichnen. Über die ganze Schweiz hilft er auch allein (Zahlen im [PR der App](https://github.com/gianio/sm-v17/pull/295)).

## Mit der schnellen Schmelzrechnung an allen Orten

165 846 Meldungen je Seite. Gelernt, wo die Stationen frei stehen (133 794), geprüft, wo heute über 20 % Sonne fehlt (11 033). Kein klarer Gesamtgewinn:

- Südhang, locker: besser. Bei starkem Stationsschatten gemeldet 32 %, heute gerechnet 48 %, korrigiert 39 %; Fehlermass 0.599 auf 0.532.
- Südhang, Kruste: korrigiert etwas zu viel (32 % statt 29 %), Fehlermass leicht schlechter. Feucht: gleich.
- Flach: leicht schlechter (Kruste 29 % statt 25 %). Nord: gleich.

Die schnelle Rechnung sagt schon mit der heutigen Sonne zu oft «feucht» (Süd 52 % gegen 17 % gemeldet). Für das Urteil zählt darum die ganze Kette mit SNOWPACK.

## Grenzen

- Die ganze Kette ist an den 3 stärksten von 135 Punkten geprüft, ein ganzer Winter und ein Herbst.
- Die reine ICON-Sonne ohne Stationen ist an diesen Meldungen gleich gut (63 gegen 62 %). Der Gewinn kommt also davon, dass der Stationsschatten wegfällt. An den Stationen liegt die Klarheit aber an 10 von 11 näher an der Messung als ICON.
- Die gelernte Korrektur der App (RF) wurde mit der alten Sonne gelernt. Nach dem Einbau neu prüfen.

## Stand in der App

Eingebaut, Entwurf [gianio/sm-v17#296](https://github.com/gianio/sm-v17/pull/296), noch nicht live.

- Punkte 1 und 2 unten sind drin. **Schatten auf flachem Boden** (Punkt 3) ist verworfen: An 891 Meldungen im Dezember und Januar sinkt «richtig» von 74 auf 71 %.
- Live-Daten 17. bis 31. Dezember 2026: im Median 7 % mehr Sonne, an jedem fünften Punkt über 15 %.
- 118 Schneefelder in dieser Zeit: Fehler 51.6 W/m² heute, 40.1 mit Klarheit und eigenem Horizont.

## Einbau in die App (Vorschlag)

1. `obs.py`: bei der Sonne Klarheit mischen statt W/m² (`klarheit`, `sonne_am_ort`). Dazu eine feste Tabelle mit dem Horizont jeder Station (32 Richtungen).
2. `forcing._lapsed`: Sonne je Höhenband mal `hoehenfaktor`.
3. `terrain.shade_fraction` und die Mischung im Client bleiben. Neu auch für flache Flächen (Mischung mit dem 20°-Nordhang).
4. Zeitmarken beachten: die App stempelt das Ende der Stunde, diese Module den Beginn.

Reihenfolge: zuerst Krusten-PR und Sonne zusammen, danach der Wind-Layer.
