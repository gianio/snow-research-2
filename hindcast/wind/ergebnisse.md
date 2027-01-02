# Wind-Engine: was der Wind mit dem Schnee gemacht hat

Vier Zustände je Fleck: **abgetragen, verblasen, windgepresst, abgelagert** (sonst ungestört).
Code: `feld.py` (Wind), `engine.py` (Schnee), `muster.py` (feste Karte), `gelaende.py`. Prüfungen: `test_wind.py`, `sf_test.py`. Karte neu bauen: `muster_bauen.py`. Nur Kennzahlen je Gruppe.

T−F = Treffer minus Fehlalarm (0 = Raten, 1 = perfekt).

## Kurz

- **Wann und in welcher Höhe** der Wind Schnee verfrachtet hat, trifft die Engine gut: Triebschnee im Lawinenbulletin 72 % Treffer, 19 % Fehlalarm (T−F +0.53).
- **Wo auf 50 m**, ist jetzt an gemessenen Schneehöhen gelernt (Flugzeug, 10 Winter, Davos). Geprüft in Gelände, das nicht gelernt wurde: Zeigt die Karte Gewinn, lag dort in 80 % der Fälle mehr Schnee als an vergleichbarem Gelände. Zeigt sie starken Verlust, lag in 91 % weniger.
- Auch in **Gotthard und Wallis**, wo nichts gelernt wurde, ist sie am Satelliten besser als die alte Formel (10 von 11 Wintern).
- Es braucht die **gemessenen Bergwinde mehrerer Stationen**, den Neuschnee und zwei feste 50-m-Karten (zusammen 7 MB). Dichter muss das Netz nicht sein.
- Für die **Vorhersage** nimmt die App heute zu wenig Wind: 60 % des Höhenwinds. Mit 100 % findet die Engine 63 statt 9 % der Tage mit starker Verfrachtung.

## Wie sie rechnet

1. **Wind am Grat.** Jede Bergstation wird auf Gelände und Höhe des Orts umgerechnet, dann nach Abstand gemittelt. Gerechnet wird mit der Verfrachtung max(u − 5 m/s, 0)³, nicht mit dem mittleren Wind.
2. **Schnee.** Neuschnee kommt lose dazu und altert (kalt langsam, um 0 °C in Stunden). Pro Stunde holt der Wind einen Anteil 1 − exp(−0.003 · q^0.6).
3. **Gedächtnis.** Die Windspur verblasst in rund 4 Tagen oder unter rund 10 cm Neuschnee.
4. **Fleck.** Zwei feste Karten ohne Windrichtung: **Exposition** (wie stark weht es hier) und **Fang** (was bleibt hier liegen: Kuppe −1, ebener Hang 0, Mulde bis über +1, in cm je cm bewegtem Schnee). Lee und Luv kommen mit dem Wind des Tages dazu: Ein 30-Grad-Hang gewinnt genau im Lee 0.4 cm je cm und verliert im Luv gleich viel.

| Zustand | wenn |
|---|---|
| abgelagert | Gewinn am Fleck ab 5 cm |
| abgetragen | Windspur am Fleck ab 0.6 und mindestens die Hälfte des Neuschnees fehlt |
| windgepresst | Windspur am Fleck ab 0.6 |
| verblasen | Windspur am Fleck ab 0.3 |

## Was auf 50 m stimmt: gemessene Schneehöhen

10 Flüge bei Davos (2017 bis 2026, je 34 bis 361 km²), Höhe, Neigung und Sonne herausgerechnet. Gelernt und geprüft in getrennten 2-km-Blöcken.

| | alte Formel | **neue Karte** | Messung eines anderen Winters (mehr geht nicht) |
|---|---|---|---|
| erklärter Teil des Musters | 19 % | **36 %** | 57 % |
| r | 0.44 | **0.60** | 0.75 |
| die 10 % mit am meisten Verlust gefunden | 40 % | **49 %** | 62 % |
| die 10 % mit am meisten Gewinn gefunden | 33 % | **44 %** | 59 % |
| Vorzeichen richtig, wo die Karte am stärksten ausschlägt (Verlust / Gewinn) | 83 / 75 % | **91 / 87 %** | 95 / 94 % |
| Fehler der Schneehöhe (ohne Wind 47 cm) | 42 cm | **37 cm** | – |

Die Karte ist geeicht: Was sie sagt, wird im Mittel auch gemessen (cm je cm bewegtem Schnee, gemessen je vorhergesagt 0.97).

| Karte sagt | −0.9 und weniger | −0.9 bis −0.7 | −0.7 bis −0.5 | −0.5 bis −0.3 | −0.1 bis +0.1 | +0.25 bis +0.4 | +0.4 bis +0.6 | +0.6 bis +0.9 | +0.9 und mehr |
|---|---|---|---|---|---|---|---|---|---|
| gemessen im Mittel | −1.18 | −0.85 | −0.62 | −0.37 | +0.02 | +0.32 | +0.46 | +0.67 | +1.10 |
| gleiches Vorzeichen | 98 % | 92 % | 88 % | 79 % | – | 72 % | 79 % | 86 % | 93 % |

- **Das Muster ist jeden Winter fast gleich** (zwei Winter r 0.75). Darum reicht eine feste Karte.
- **Lee am Hang ist bestätigt:** +0.39 cm je cm und 30 Grad Neigung (0.29 bis 0.51), im Luv gleich viel weniger. Es wächst mit der Höhe: 0.08 auf 1900 bis 2200 m, 0.27 bis 2500 m, 0.58 bis 3000 m.
- **Schutz durch einen Grat bis 1000 m weiter oben:** kein Effekt (−0.04, −0.11 bis +0.02). Diese Regel ist gestrichen.
- **Menge mit der Höhe:** gemessen 0.63 / 0.91 / 1.01 (1900 bis 2200, bis 2500, bis 3000 m), Engine 0.76 / 0.97 / 1.17.
- **Steilhänge:** Ab 30 Grad liegt im Winter weniger Schnee, auch ohne Wind: Dieser Teil nimmt mit der Höhe nicht zu wie der Wind (Rutsche, Lawinen). Er ist aus der Windkarte herausgenommen, sonst fehlte der Triebschnee gerade im steilen Lee.

**Gegenprobe am Satelliten** (Ausapern auf 50 m, 11 Region-Winter, nichts davon gelernt). Erklärter Teil dessen, was Höhe, Neigung und Sonne nicht erklären:

| | alte Formel | neue Karte |
|---|---|---|
| Gotthard (6 Winter) | 20 % | **26 %** |
| Wallis (5 Winter) | 13 % | **14 %** |

Die 5 % mit am wenigsten Fang apern 15 Tage früher aus als erwartet, die 5 % mit am meisten 10 Tage später (alte Formel 15 und 6).

## Welche Daten es braucht, und wie genau

| Frage | Antwort |
|---|---|
| Eine Station oder mehrere? | Nächste Gratstation roh T−F +0.31. Mehrere Nachbarn mit Gelände **+0.52** am Grat, +0.56 im Schneefeld (Station jeweils weggelassen). |
| Reicht das heutige Netz? | Ja. Auch wenn die nächste Station 15 km oder weiter weg ist: +0.50 und +0.45. |
| Wie genau muss die Windstärke sein? | Kein Abzug erlaubt: 10 / 20 / 30 % zu wenig Wind lässt nur 66 / 39 / 19 % der Treffer übrig. Zufällige Fehler von 10 bis 50 % schaden kaum (90 bis 80 %). |
| Windrichtung | ±30° reicht. |
| Neuschnee | nötig. Wind allein +0.41, Neuschnee allein +0.44, beide zusammen in der Engine +0.53. |
| Gelände | **50 m, nicht gröber.** Die Hälfte des Musters ist feiner als 100 m, siehe unten. |
| Zahlen je Wetterpunkt, Höhenband und Stunde | drei: `quelle`, `spur`, Windrichtung. Gleicher Zustand wie die volle Rechnung in 95 bis 98 % der Fälle (149 Regionen). |

| Raster | erklärter Teil der Schneehöhen | gleicher Zustand wie 50 m | abgetragene Stellen gefunden | abgelagerte gefunden | beide Karten ab 1300 m |
|---|---|---|---|---|---|
| 50 m | 36 % | – | – | – | 7 MB |
| 100 m | 22 % | 80 % | 51 % | 63 % | 2 MB |
| 200 m | 12 % | 72 % | 26 % | 45 % | – |

## Geprüft: Zeitpunkt und Stärke

**Lawinenbulletin** (61 174 Region-Abende, Grenze aus anderen Wintern): Treffer 72 %, Fehlalarm 19 %, T−F +0.53 (je Winter +0.47, +0.40, +0.51, +0.67). Index wie in der App +0.43, gelernte Obergrenze +0.55.
Die Seite im Lee der gemessenen Verfrachtung nennt das Bulletin an 91 % der Tage, die um 180° gedrehte an 20 %.

**Meldungen zur Schneeoberfläche** (165 846 je Seite, 7 Winter, 15 % «uneben»):

| Vorhersage für «uneben» | Treffer | Fehlalarm | T−F |
|---|---|---|---|
| nächste Gratstation, 24 h | 50 % | 31 % | +0.19 |
| Bergstationen auf den Ort gerechnet, 24 h | 62 % | 36 % | +0.26 |
| **Windspur der Engine** | **61 %** | **32 %** | **+0.29** (in jedem Winter +0.27 bis +0.45) |
| ein Windzustand auf der 50-m-Karte | 40 % | 16 % | +0.24 (alte Formel +0.25) |
| gelernt aus allem Wetter (Obergrenze) | 73 % | 31 % | +0.41 |

Je stärker die Spur am Fleck, desto mehr «uneben»: unter 0.02 9 %, 0.3 bis 0.4 27 %, 0.6 bis 0.7 38 %, über 0.8 52 %. Ab 0.6 melden mehr Leute «uneben» als «locker». Daher die Grenzen 0.3 (verblasen) und 0.6 (abgetragen, windgepresst). Wo die Engine «abgelagert» sagt, melden 60 % lockeren Neuschnee (sonst 32 %; 716 Fälle).

**Schneehöhe an 123 bis 126 Messfeldern, 10 Winter:** Vom Neuschnee (ab 10 cm) sind nach 24 h bei schwachem Wind 31 % weg (Setzung), bei 10 bis 13 m/s 57 %, ab 13 m/s 98 % (nur 23 Fälle).

## Grenzen

- **Geprüft ist die Summe eines Winters, nicht der einzelne Sturm.** Nach einem Sturm gibt es keine solchen Karten.
- Gelernt über 1900 m, in offenem Gelände bis 45 Grad, bei Davos, mit Wind meist aus Nordwest bis Nord. **1300 bis 1900 m und Wald sind nicht geprüft.**
- Am Fuss steiler Hänge steckt auch Lawinen- und Rutschschnee im Muster.
- Genaue Windstärke am 50-m-Fleck nur ±30 bis 45 %.
- Die Meldungen sind für 50 m zu grob: Bei zwei Meldungen vom gleichen Tag unter 10 km Abstand ordnen Exposition und Fang nur 47 bis 53 % richtig (50 % = Zufall). Einzig das Lee zeigt sich schwach: Nach starkem Wind liegt in 54 % der Paare die lockere Meldung weiter im Lee und in 55 % die unebene weiter im Luv.
- **Lizenz:** Die Karte ist aus Daten unter der Open Database License abgeleitet (`DATEN.md`). Vor einem Einsatz in einer kostenpflichtigen App klären, was das für die Karte heisst.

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
3. Zwei feste Karten auf 50 m, Exposition (3 MB) und Fang (4 MB), neben `shade.png` und `forest.png`. Neigung und Hangrichtung rechnet die App schon auf dem Gerät.
4. Im Client die Formel aus `engine.fleck` (rund zehn Zeilen). Reihenfolge der Klassen: nass, Kruste, dann Wind.
5. Zuerst als **eigener Layer «Wind»**, nicht als Ersatz der Schneeart: ab Spur 0.3 sind die Fehlalarme für einen Klassenwechsel zu häufig.

## Stand in der App

Eingebaut als eigene Ebene «Triebschnee», Entwurf [gianio/sm-v17#298](https://github.com/gianio/sm-v17/pull/298), noch nicht live.

- **Live-Daten vom 25. bis 27. Dezember 2026:** Das Bulletin nennt in allen 110 prüfbaren Regionen Triebschnee. Die neue Ebene zeichnet dort ab 1800 m auf 37 bis 50 % der Fläche einen Windzustand, die heutige auf höchstens 1 %. Tage ohne Triebschnee fehlen in dieser Probe, Fehlalarme misst sie also nicht.
- **Neuschnee** aus Niederschlag und Temperatur gegen 125 Messfelder: gleiche Summe, Tage r 0.85.
- **IMIS-Wind reicht nur 7 Tage zurück:** heutiger Zustand trotzdem zu 99.7 % gleich wie mit voller Vorgeschichte.
- **Geschlossener Wald** (ab 90 % im 100-m-Raster) bleibt leer, anders als in `engine.py`. Das ist zuerst Physik: Meldungen stützen es auf 1700 bis 2100 m (nach Wind 10 % «uneben» statt 27 % im Offenen), auf 1300 bis 1700 m zeigen sie keinen Unterschied.

## Geprüft und verworfen

- **Acht Karten, je Windachse zwei:** Eine Exposition ohne Windrichtung ist am Ausapern (17 gegen 16 %) und an Stationen (T−F 0.57 gegen 0.56) gleich gut.
- **Himmelsrichtung im gelernten Muster:** passt bei Davos etwas besser, überträgt sich aber schlechter auf Gotthard und Wallis.
- **Wald:** Zwischen 1700 und 2100 m melden Leute in teils bewaldeten 100-m-Feldern bei schwachem bis starkem Wind 6 / 8 / 19 / 27 % «uneben», im Offenen 9 / 17 / 27 / 41 %. Das Verhältnis zu windstillen Tagen ist gleich. Ein Abzug für Wald senkt dort die Treffer von 35 auf 12 % (T−F +0.24 auf +0.09).
- **Nasser Schnee bindet** in der Engine: kein Gewinn (+0.291 gegen +0.290). Die Reihenfolge der Klassen reicht.

## Windschutz je Windrichtung, und Gelände auf 10 m (2. Januar 2027)

**Frage:** Hilft eine feste Karte «Windschutz» (Sx: grösster Winkel nach oben gegen den Wind), auf 10 m, für 16 Richtungen und fünf Reichweiten (50 bis 500 m), je Winter gewichtet mit dem Schnee, den der Wind aus jeder Richtung bewegt?

**Nein, kaum.** Erklärter Teil, immer in ausgelassenen 2-km-Blöcken:

| | Schneehöhen Davos, 50 m, Lee nicht abgezogen | Ausapern Gotthard (6 Winter) | Ausapern Wallis (5 Winter) |
|---|---|---|---|
| heutige Karte (Form) mit Lee am Hang | 48.7 % | 23.1 % | 12.4 % |
| dazu Windschutz | 49.7 % (+1.0, Bereich +0.6 bis +1.4) | 22.7 % | 12.4 % |
| Windschutz allein | 35.8 % | – | – |
| Windschutz mit um 90° falschem Wind | 45.6 % | 22.5 % | 11.6 % |

Gemessen am Mittel aller Winter. Die 36 % weiter oben gelten für einzelne Winter; gegen das Mittel sind es mit dem gleichen Lernziel 45.6 %. Bei Davos kommt der Wind jeden Winter aus der gleichen Richtung (r 0.90 bis 0.99), Gotthard und Wallis prüfen andere Richtungen.

**Viel bringt dagegen feineres Gelände.** Schneehöhen auf 10 m, Mittel aus 4 Wintern (2017, 2020, 2022, 2024), Höhe, Lage und Sonne abgezogen, Neigung unter 50°:

| | erklärter Teil | Fehler | die 10 % mit am meisten / wenigsten Schnee gefunden |
|---|---|---|---|
| ohne Gelände | 0 % | 70 cm | 10 / 10 % |
| Gelände auf 50 m | 24 % | 61 cm | 33 / 38 % |
| **Gelände auf 10 m** | **50 %** | **50 cm** | **46 / 52 %** |
| Gelände auf 10 m und Windschutz | 51.5 % | | |
| Messung eines anderen Winters | 62 % | | |

Innerhalb einer 50-m-Zelle schwankt die Schneehöhe um 52 cm. Die Form auf 10 m erklärt davon 42 %, der Windschutz nur 1 Punkt mehr.

Grenzen: Summe eines Winters, nicht ein Sturm. In steilem Gelände steckt auch Rutsch- und Lawinenschnee im Muster. Fehler im Sommergelände der Messung wiederholen sich jeden Winter und können die Zahlen auf 10 m etwas schönen. Übertragung auf andere Gebiete: nächster Abschnitt.

## 10-m-Karte in anderen Gebieten, und Wind-Topo (2. Januar 2027)

**Aufbau.** Lernziel: Schneehöhen Davos auf 10 m aus 9 Wintern (2017 bis 2026 ohne 2025, mindestens 3 je Zelle), Höhe, Lage und Nordanteil abgezogen, 1900 bis 3000 m, Neigung unter 50°. 18 Geländemerkmale (Wellen 20 bis 2000 m, Neigung in 3 Breiten, Windschutz grösster/kleinster/mittlerer Wert über 8 Richtungen). Davos in ausgelassenen 6-km-Blöcken mit 300 m Abstand. Unabhängige Prüfung: Ausapern aus Sentinel-2 auf 20 m, Höhe, Neigung, Hangrichtung und Sonne abgezogen.

**Die 10-m-Karte hält.** Erklärter Teil:

| | 50 m | 10 m | Mittel aus beiden | 10 m, um 200 m verschoben |
|---|---|---|---|---|
| Schneehöhe Davos auf 10 m | 26.1 % | 50.7 % | 45.2 % | – |
| Ausapern innerhalb 100 m, Gotthard (6 Winter) | 10.7 % | 17.0 % | 19.3 % | 0.0 % |
| Ausapern innerhalb 100 m, Wallis (6 Winter) | 6.1 % | 10.4 % | 11.5 % | 0.0 % |
| Ausapern innerhalb 100 m, Davos (2 Winter) | 6.3 % | 9.8 % | 11.2 % | 0.0 % |
| Ausapern ganzes Muster, Gotthard | 21.8 % | 21.0 % | 24.9 % | 0.4 % |
| Ausapern ganzes Muster, Wallis | 12.9 % | 12.9 % | 15.1 % | 0.3 % |
| Ausapern ganzes Muster, Davos | 15.9 % | 15.3 % | 18.1 % | 0.2 % |

10 m ist innerhalb von 100 m in 14 von 14 Winter-Fällen besser als 50 m, im groben Muster nicht. Das Mittel wurde erst nach dem Vergleich gewählt (eine von vier Varianten), gewinnt aber in allen drei Gebieten.

**Auflösung und Grösse** (gepackte Kacheln, rund 13 600 km² über 1700 m hochgerechnet):

| | Schneehöhe Davos erklärt | Grösse Schweiz |
|---|---|---|
| 10 m | 50.7 % | 42 bis 57 MB |
| 20 m | 41.0 % | 11 bis 15 MB |
| 50 m | 27.1 % | rund 2 MB |

**Wind-Topo bringt für die Schneeverteilung nichts.** Fertig trainiertes Windmodell des SLF (53 m, AGPL), gleichmässiger Wind 10 m/s, 21 049 Zellen bei Davos im 100-m-Abstand, 95 Blöcke zu 2 km. Das mitgelieferte Beispiel ist auf 0.04 m/s nachgerechnet. Merkmale je Richtung: Tempo, Änderung in Windrichtung, Zusammenströmen des Transports (Tempo hoch 3), Ablenkung.

| | erklärter Teil, 50 m | gegen Form mit Lee |
|---|---|---|
| Form | 45.0 % | −1.6 |
| Form mit Lee (heutiger Stand) | 46.5 % | – |
| dazu Wind-Topo, N und NNW | 46.6 % | +0.1 (−0.4 bis +0.6) |
| dazu Wind-Topo, 3 Richtungen | 46.7 % | +0.2 (−0.4 bis +0.9) |
| Gegenprobe: Wind um 90° falsch | 47.5 % | +1.0 (+0.4 bis +1.5) |
| Gegenprobe: Wind um 180° falsch | 47.2 % | +0.7 (0.0 bis +1.4) |
| Wind-Topo allein | 7.9 % | |
| 10-m-Karte mit Form und Lee | 47.5 % | +0.9 (+0.4 bis +1.5) |

Das Windfeld selbst ist plausibel (Luv und Kuppen schneller, Lage stimmt). Falscher Wind hilft eher mehr als richtiger: Der kleine Gewinn ist Gelände, nicht Wind. Deshalb nicht weiter auf Gotthard und Wallis gerechnet. Nicht geprüft: einzelne Stürme, echte Wetterlagen statt gleichmässigem Wind, Nutzen für die Windgeschwindigkeit selbst.

## Offen

- Anpassung des ICON-Winds an allen 135 Wetterpunkten und Test mit echter Vorlaufzeit (24 und 48 h).
- Karte unter 1900 m und in lichtem Wald prüfen.

## Quellen

- [Schneehöhenkarten aus dem Flugzeug, EnviDat](https://www.envidat.ch/metadata/snow-depth-mapping-by-airplane-photogrammetry-2017-ongoing) und die [Beschreibung des Verfahrens, The Cryosphere 2023](https://tc.copernicus.org/articles/17/3383/2023/)
- [Wind-Topo, EnviDat](https://www.envidat.ch/metadata/wind-topo_model)
- Messwerte SLF/IMIS und MeteoSchweiz, Gelände swisstopo (swissALTI3D) und Copernicus GLO-30, Satellitenbilder Sentinel-2 (swisseoS2-SR, swisstopo)
