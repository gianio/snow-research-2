# Wind-Engine: was der Wind mit dem Schnee gemacht hat

Vier Zustände je Fleck: **abgetragen, verblasen, windgepresst, abgelagert** (sonst ungestört).
Code: `feld.py` (Wind), `engine.py` (Schnee), `gelaende.py`, Prüfungen in `test_wind.py` und `sf_test.py`. Nur Kennzahlen je Gruppe.

T−F = Treffer minus Fehlalarm (0 = Raten, 1 = perfekt).

## Kurz

- Die Engine sagt gut, **wann und in welcher Höhe** der Wind Schnee verfrachtet hat: Triebschnee im Lawinenbulletin 72 % Treffer, 19 % Fehlalarm (T−F +0.53).
- **Kuppe oder Mulde** auf 50 m ist am Satelliten bestätigt. **Welche Seite eines kleinen Rückens wie viele Zentimeter bekommt, ist nicht bestätigt.**
- Es braucht die **gemessenen Bergwinde mehrerer Stationen**. Dichter muss das Netz nicht sein.
- Für die **Vorhersage** nimmt die App heute zu wenig Wind: 60 % des Höhenwinds. Mit 100 % findet die Engine 63 statt 9 % der Tage mit starker Verfrachtung.

## Wie sie rechnet

1. **Wind am Grat.** Jede Bergstation wird auf Gelände und Höhe des Orts umgerechnet, dann nach Abstand gemittelt. Gerechnet wird mit der Verfrachtung max(u − 5 m/s, 0)³, nicht mit dem mittleren Wind.
2. **Schnee.** Neuschnee kommt lose dazu und altert (kalt langsam, um 0 °C in Stunden). Pro Stunde holt der Wind einen Anteil 1 − exp(−0.003 · q^0.6).
3. **Gedächtnis.** Die Windspur verblasst in rund 4 Tagen oder unter rund 10 cm Neuschnee.
4. **Fleck.** Zwei feste Karten (Exposition und Lee-Schutz, je 4 Windachsen) machen aus Quelle, Spur und Windrichtung den Zustand.

## Welche Daten es braucht, und wie genau

| Frage | Antwort |
|---|---|
| Eine Station oder mehrere? | Nächste Gratstation roh T−F +0.31. Mehrere Nachbarn mit Gelände **+0.52** am Grat, +0.56 im Schneefeld (Station jeweils weggelassen). |
| Reicht das heutige Netz? | Ja. Auch wenn die nächste Station 15 km oder weiter weg ist: +0.50 und +0.45. |
| Wie genau muss die Windstärke sein? | Kein Abzug erlaubt: 10 / 20 / 30 % zu wenig Wind lässt nur 66 / 39 / 19 % der Treffer übrig. Zufällige Fehler von 10 bis 50 % schaden kaum (90 bis 80 %). |
| Windrichtung | ±30° reicht. |
| Neuschnee | nötig. Wind allein +0.41, Neuschnee allein +0.44, beide zusammen in der Engine +0.53. |
| Gelände | 50 m am besten, 100 m fast gleich gut, 250 m (Raster der App) zu grob, siehe unten. |
| Zahlen je Wetterpunkt, Höhenband und Stunde | drei: `quelle`, `spur`, Windrichtung. Gleicher Zustand wie die volle Rechnung in 95 bis 98 % der Fälle (149 Regionen). |

Geländeraster, gemessen am Ausapern auf Satellitenbildern (3 Regionen, 14 Region-Winter) und am Zustand:

| Raster | erklärt zusätzlich vom Ausapern | gleicher Zustand wie 50 m | abgetragene Kuppen gefunden | feste Karten ab 1300 m |
|---|---|---|---|---|
| 50 m | 6.5 % | – | – | rund 38 MB |
| 100 m | 5.4 % | 89 % | 73 % | rund 11 MB |
| 250 m | 2.7 % | 77 % | 31 % | – |

## Geprüft

**Lawinenbulletin** (61 174 Region-Abende, Grenze aus anderen Wintern): Treffer 72 %, Fehlalarm 19 %, T−F +0.53 (je Winter +0.47, +0.40, +0.51, +0.67). Index wie in der App +0.43, gelernte Obergrenze +0.55.
Die Seite im Lee der gemessenen Verfrachtung nennt das Bulletin an 91 % der Tage, die um 180° gedrehte an 20 %.

**Meldungen zur Schneeoberfläche** (165 846 je Seite, 7 Winter, 15 % «uneben»):

| Vorhersage für «uneben» | Treffer | Fehlalarm | T−F |
|---|---|---|---|
| nächste Gratstation, 24 h | 50 % | 31 % | +0.19 |
| Bergstationen auf den Ort gerechnet, 24 h | 62 % | 36 % | +0.26 |
| **Windspur der Engine** | **61 %** | **32 %** | **+0.29** (in jedem Winter +0.26 bis +0.44) |
| ein Windzustand auf der 50-m-Karte | 40 % | 15 % | +0.25 |
| gelernt aus allem Wetter (Obergrenze) | 73 % | 32 % | +0.41 |

Je stärker die Spur am Fleck, desto mehr «uneben»: unter 0.02 9 %, 0.3 bis 0.4 27 %, 0.6 bis 0.7 38 %, über 0.8 52 %. Ab 0.6 melden mehr Leute «uneben» als «locker». Daher die Grenzen 0.3 (verblasen) und 0.6 (abgetragen, windgepresst).

**Satellit, Ausapern auf 50 m:** die am stärksten ausgesetzten 5 % der Zellen apern 15 Tage früher aus als nach Höhe, Hang und Sonne erwartet, die geschütztesten 5 % rund 5 Tage später.

**Schneehöhe an 123 bis 126 Messfeldern, 10 Winter:** Vom Neuschnee (ab 10 cm) sind nach 24 h bei schwachem Wind 31 % weg (Setzung), bei 10 bis 13 m/s 57 %, ab 13 m/s 98 % (nur 23 Fälle). Der Abtrag ist damit bestätigt. Die Ablagerung im Lee ist es nicht: je cm bewegtem Schnee und 20° Schutz −0.06 bis +0.03 cm (±0.2).

## Was auf 50 m stimmt, und was nicht

| Aussage | Stand |
|---|---|
| Hat der Wind in dieser Gegend und Höhe gearbeitet? | gut |
| Kuppe und Grat gegen Mulde | bestätigt (Satellit) |
| Wie viel Neuschnee auf offenen Flächen weg ist | bestätigt (Messfelder) |
| Lee und Luv im Grossen (Expositionen einer Region) | bestätigt (Bulletin) |
| Welche Seite eines kleinen Rückens wie viele cm bekommt | **nicht bestätigt**: Satellit 0 bis 1.7 % zusätzliche Erklärung, Messfelder rund 0 |
| Genaue Windstärke am 50-m-Fleck | nur ±30 bis 45 % |

Die Karte darf darum sagen «hier kann Triebschnee liegen», aber keine Zentimeter je Fleck versprechen.
Die Meldungen helfen auf 50 m nicht weiter: zwei Meldungen am gleichen Tag unter 10 km Abstand unterscheiden sich nicht nach Gelände (49 bis 53 % richtig geordnet).

## Vorhersage

Geprüft an 3 Wetterpunkten, 812 Punkt-Tagen, 200 davon mit starker Verfrachtung am Grat (mindestens 30 % des losen Schnees in 24 h). Wahrheit = Windfeld aus den Bergstationen. ICON aus dem Archiv, also kurze Vorhersagen; für morgen und übermorgen wird es schlechter.

| Wind aus ICON | r | Treffer | Fehlalarm |
|---|---|---|---|
| nur 10 m am Wetterpunkt | 0.16 | 3 % | 0 % |
| wie die App: 10 m oder 60 % des Höhenwinds | 0.49 | 9 % | 0 % |
| **10 m oder 100 % des Höhenwinds** (`feld.antrieb_icon`) | 0.70 | **63 %** | 11 % |
| 10 m oder 110 % | 0.71 | 72 % | 15 % |
| je Wetterpunkt gelernt (10 m, 850/700/500 hPa, Richtung), andere Monate | 0.90 | **79 %** | **5 %** |
| gelernt, fremder Wetterpunkt | 0.57 | 68 % | 27 % |

Die einfache Zahl 1.0 hilft überall. Die bessere Fassung muss an jedem Wetterpunkt mit den eigenen Bergstationen gelernt werden.
Ändert der Wind morgen etwas am Zustand, trifft die Engine ihn heute in 10 % der Fälle (Wind der App), mit dem je Punkt gelernten Wind in 73 %.

## Einbau in die App (Vorschlag)

1. `obs.py` holt SMN und IMIS schon stündlich. Daraus je Wetterpunkt und Höhenband `feld.transport` und `feld.richtung`; für künftige Stunden `feld.antrieb_icon`.
2. `engine.reihe` je Punkt und Band: `quelle`, `spur`, Richtung. Zwischen den Läufen werden fünf Zahlen je Punkt und Band mitgenommen.
3. Feste Karten für Exposition und Lee, 4 Achsen, 100 m (11 MB) oder als Kacheln 50 m.
4. Im Client die Formel aus `engine.fleck` (rund zehn Zeilen). Reihenfolge der Klassen: nass, Kruste, dann Wind.
5. Zuerst als **eigener Layer «Wind»**, nicht als Ersatz der Schneeart: ab Spur 0.3 sind die Fehlalarme für einen Klassenwechsel zu häufig.

## Geprüft und verworfen

- **Wald:** Zwischen 1700 und 2100 m melden Leute in teils bewaldeten 100-m-Feldern bei schwachem bis starkem Wind 6 / 8 / 19 / 27 % «uneben», im Offenen 9 / 17 / 27 / 41 %. Das Verhältnis zu windstillen Tagen ist gleich. Ein Abzug für Wald senkt dort die Treffer von 35 auf 12 % (T−F +0.24 auf +0.09).
- **Nasser Schnee bindet** in der Engine: kein Gewinn (+0.291 gegen +0.290). Die Reihenfolge der Klassen reicht.
- **Regel Luv/Lee mal Hangneigung** wie heute in der App: erklärt am Satelliten 0 bis 1.7 %.

## Offen

- Direkter Test der Ablagerung auf 50 m an den Schneehöhenkarten aus dem Flugzeug (Davos, EnviDat, DOI 10.16904/envidat.418).
- Anpassung des ICON-Winds an allen 135 Wetterpunkten und Test mit echter Vorlaufzeit (24 und 48 h).
