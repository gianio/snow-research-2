# Phase 1: Änderungsliste und Ergebnisse

Ziel war, die SNOWPACK-Physik gegen echte Beobachtungen so genau wie möglich zu machen. Dafür habe ich die Fehler gemessen, nach Schwere geordnet und mit physikalischen Änderungen in SNOWPACK gezielt angegangen. Alle Zahlen stammen aus echten Läufen und zählen nur Gruppen, keine einzelnen Meldungen.

## 1. Eingesetzte Daten

| Datenquelle | Umfang | Wo eingesetzt | Was sie geprüft hat |
|---|---|---|---|
| **IMIS-Stationen** (Oberflächentemperatur, Schneehöhe, Schneetemperatur in 25/50/100 cm, Wind, reflektierte Kurzwelle) | 574 Station-Winter, 4 Winter 2022/23–2025/26, rund 2,2 Mio. Stationsstunden | `physik_stationen.py` im Workflow «Stations-Hindcast IMIS» | Energiebilanz (H1), Masse und Ausaperung (H2), Setzung (H3), Schmelzen (H4), Albedo (H6) |
| **SwissMetNet** (Lufttemperatur, einfallende Langwelle) | 432 Station-Winter | dasselbe | Antrieb (H7): Ist der Fehler schon im Wetter oder erst in der Physik? |
| **SLF-Schneeprofile** | 2068 Profile in 2 Wintern, davon 1066 im Prüfwinter | `physik_profile.py`, Teil A | Schneehöhe, Wasserwert, Dichte und Härte nach Tiefe, Temperaturen, Kornform, erste harte Schicht, Nässe oben |
| **Beobachtete Schneeoberflächen** (Secrets SF1..SF6) | 38'764 Meldungen in 2 Wintern, davon 18'562 im Prüfwinter | `physik_profile.py`, Teil B, feste Übersetzung des Modellzustands in Ja/Nein je Kategorie | Neuschnee, kantig, Oberflächenreif (klein/gross), feucht, hart, Bruchharsch, uneben; nach Exposition und Tageszeit |
| **ICON-Bewölkung, ICON-Schneehöhe** (Open-Meteo) | an jeder Station | Stationsauswertung | Gruppen klar/bedeckt; Vergleich ICON-Schneehöhe gegen SNOWPACK |

Die Feldpunkte (FIELD_POINTS) liefen vor Phase 1 in der ML-Auswertung mit. In der Physik-Kette von Phase 1 kamen sie nicht vor.

## 2. Wo die Daten etwas gebracht haben

| # | Erkenntnis | Welche Daten | Wirkung |
|---|---|---|---|
| 1 | **Oberflächenreif wurde nie erkannt (0 % von 3'895 Meldungen).** SNOWPACK schreibt Reif als Zusatzwert in die .pro-Codes 0513 (660) und 0514 (Grösse). Hindcast und App schnitten ihn ab. | beobachtete Oberflächen | Im Hindcast behoben: 11 % Treffer, gross an Nordhängen 19 %, bei 3 % Fehlalarm. **In der App noch offen** (`variant_a/classify.py`). |
| 2 | **Der Schnee ist im Modell zu dicht:** Wasserwert +33 % bei fast richtiger Schneehöhe; Altschnee in 20–50 cm +46 kg/m³, Neuschnee oben −77 kg/m³. | SLF-Profile | Mehr Niederschlag ist der falsche Hebel. Das hätte ich mit den Stationen allein gemacht. |
| 3 | **Klare, windstille Nächte 3,4 °C zu kalt.** Mit gemessenem statt ICON-Antrieb ist es nicht besser, die einfallende Langwelle stimmt bis auf 2 W/m². | IMIS und SwissMetNet | Der Fehler liegt in der Physik (zu schwacher Austausch), nicht im Wetter. |
| 4 | **Abendliches Schmelzen ist zur Hälfte Messstreuung.** Mittags misst der Sensor bis +0,6 °C (90 %) und +1,1 °C (95 %); wenn das Modell abends schmilzt, misst die Station im Median −0,3 °C. | IMIS | Fehler von gross auf mittel zurückgestuft. |
| 5 | **Schmucki-Albedo verbessert harte Oberflächen deutlich** (Treffer 45 → 56 %), die erste harte Schicht liegt näher (+8,5 → +6,2 cm), die Oberfläche ist wärmer und realistischer. | beobachtete Oberflächen und Profile | Nach Schritt 3, an den Stationen allein, hatte ich sie verworfen. Erst die zweite Wahrheit hat sie zurückgeholt. |
| 6 | **Die Neuschnee-Regel meiner Auswertung hing von der Elementgrösse ab** (scheinbar −8 Punkte). | beobachtete Oberflächen | Regel dicken-gewichtet korrigiert. Ohne den Vergleich mit den Meldungen hätte ich eine gute Änderung als schlecht gewertet. |
| 7 | **Der Prüfwinter verhindert eine voreilige Übernahme.** Über alle Winter verbessert z0 0,01 die Schneehöhe (+4,0 → −2,7 cm), im Prüfwinter verschlechtert sie sie (−6,3 → −13,1 cm). | IMIS und Profile, Prüfwinter getrennt | Ohne diese Trennung hätte ich eine Änderung übernommen, die nur zufällig passte. |
| 8 | **Wo das Modell schwach ist:** Bruchharsch 17 %, Nässe an Südhängen 26 % (ab 12 UTC 27 %), uneben/windgeprägt 14 % der Meldungen und im Modell gar nicht abgebildet. | beobachtete Oberflächen | Fehlerliste für Phase 2 und spätere Physik |

## 3. Was kritisch geprüft wurde

- **Antrieb oder Physik:** jede Kette einmal mit ICON-Antrieb und einmal mit gemessenem Antrieb (`c_kt_obs`). Nur Fehler, die in beiden auftreten, gelten als Physik.
- **Messunsicherheit:** Bewertung nach Verzerrung im Verhältnis zur Messgenauigkeit (Oberfläche ±1 °C, Schneehöhe ±3 cm, Dichte ±30 kg/m³, Wasserwert ±10 %, Härte ±1 Stufe).
- **Gleiche Ziele für alle Varianten:** Gleiche Stationsstunden und Profile, gleiche 38'764 Oberflächen. Keine Variante gewinnt durch eine andere Auswahl.
- **Zwei Wahrheiten:** Eine Änderung muss an Stationen und an Profilen/Oberflächen in dieselbe Richtung wirken.
- **Prüfwinter 2025/26 getrennt** (eingebaut in Schritt 4): Gewinne müssen im Winter halten, der nicht zur Kalibrierung diente.
- **Nebenwirkungen:** Keine andere Kette darf um mehr als die Toleranz schlechter werden.
- **Sensor-Grenzen:** Schwellen-Empfindlichkeit und Obergrenze der gemessenen Oberflächentemperatur (Schmelz-Diagnose).
- **Übersetzung Modell → Kategorie:** auf Abhängigkeit von der Element-Auflösung geprüft (Neuschnee-Artefakt).
- **Wirkungslose Schalter erkannt:** THRESH_RAIN wird ignoriert, weil der Antrieb den Regenanteil fertig liefert. HOAR_THRESH_VW und COMBINE_ELEMENTS ändern nichts.
- **Datenschutz:** Die beobachteten Oberflächen kommen nur über Secrets in die Läufe. In Repo, Logs und Artefakten stehen nur Kennzahlen pro Gruppe, keine einzelne Meldung oder Profilzeile.

## 4. Code- und Workflow-Änderungen (Repo snow-research-2, Branch `claude/festive-albattani-d28845`)

| Änderung | Datei |
|---|---|
| Physik-Messbogen Stationen: Ketten H1–H7, Schmelzen nach Tageszeit, Schmelz-Diagnose, Prüfwinter getrennt, speicherschonend | `hindcast/physik_stationen.py` |
| Physik-Messbogen Profile und Oberflächen: Teil A Profile, Teil B Oberflächen; alle Varianten auf gleichen Zielen; dicken-gewichtete Neuschnee-Regel; Prüfwinter getrennt; speicherschonend (Fix nach Speicherabsturz mit 12 Varianten) | `hindcast/physik_profile.py` |
| Reif-Marker aus .pro 0513/0514 übernommen | Hindcast-Auslese (Commit 5608026) |
| Hypothesen-Register H1–H7, Fehlerliste, Ergebnisse jeder Runde, Übernahmeregel | `hindcast/physik_register.md` |
| Experiment-Bausteine `adv_set`, `fine_top`, `roughness`, `wb_center` und 22 Varianten (s_*, s4_*, r2_*, r3_*) | `hindcast/experiments/` |
| Stations-Workflow nimmt Ergebnisse früherer Läufe dazu (`merge_runs`), Auswertung allein aus früherem Lauf (`report_from_run`) | `.github/workflows/station-hindcast.yml` |
| Loader für beobachtete Oberflächen aus Secrets SF1..SF6, Legende | `hindcast/surf_obs.py` |

In snow-mapper-v17 wurde nichts geändert.

## 5. Getestete Physik-Änderungen und Ergebnis

Vorzeichen: + heisst Modell zu hoch, zu warm oder zu spät; − heisst zu tief, zu kalt oder zu früh. «Kompromiss» ist Rauigkeit z0 0,01 m mit feinen Neuschnee-Elementen 0,2 cm (Experiment s4_z0_01_elem02).

| Änderung | Wirkung | Entscheid |
|---|---|---|
| Rauigkeit z0 0,01 m (statt 0,003) | klare Nacht −3,4 → −2,6 °C; Schneehöhe −7 cm in jedem Winter | Kandidat; im Prüfwinter Schneehöhe zu tief |
| feine Neuschnee-Elemente 0,2 cm | holt mit z0 0,01 rund 3 cm Schneehöhe und 2 Tage Ausaperung zurück; Neuschnee oben dichter (−77 → −64 kg/m³) | Teil des Kompromisses |
| Schmucki-Albedo (OGS) | beste Energiebilanz (klare Nacht −2,0 °C), Albedo +0,10 → +0,08, harte Oberflächen 45 → 56 %, Kruste näher | Kandidat; kostet 2–3 cm Schneehöhe |
| Richards-Wassertransport | mittlere Dichte +38 → +24 kg/m³, Nässe Süd 26 → 39 %, Wasserwert +33 → +11 % | verworfen: Nächte kälter, Reif 12 → 7 %, Ausaperung zu früh |
| Feuchttemperatur-Mittelpunkt 0,5 °C | Wasserwert deutlich besser | verworfen: Schneehöhe an Stationen und Profilen schlechter |
| Kojima-Viskosität | alles hart, Schneehöhe −19 cm | verworfen |
| CALIBRATION-Viskosität | Dichte +518 kg/m³, Schneehöhe −79 cm | verworfen |
| Erosion | Schneehöhe −36 cm | verworfen |
| Zwart-Neuschneedichte | Setzung falsch, Wasserwert schlechter | verworfen |
| NIED-Metamorphose | bricht in rund 2/3 der Läufe ab | verworfen |
| Niederschlag ×1,3 | Schneehöhe +10 cm, Wasserwert schlechter | verworfen |
| Reif bis 5 m/s Wind, THRESH_RAIN, COMBINE_ELEMENTS | keine Wirkung | verworfen |

**Bester Stand: Kompromiss plus Schmucki-Albedo (Experiment r3_ogs)**

| Kennzahl (alle Winter / Prüfwinter 2025/26) | Basis | r3_ogs |
|---|---|---|
| Oberfläche klare windstille Nacht | −3,4 / −1,9 °C | **−2,0 / −0,7 °C** |
| Oberfläche Profil | −3,9 / −3,6 °C | **−3,0 / −2,8 °C** |
| Hart erkannt / Fehlalarm | 45 / 13 % | **56 / 16 %** |
| erste harte Schicht zu tief um | 8,5 / 8,6 cm | **6,2 / 5,8 cm** |
| Bruchharsch erkannt / Fehlalarm | 17 / 9 % | 25 / 13 % |
| Schneehöhe Stationen | **+4,0 / −6,3 cm** | −5,1 / −15,4 cm |
| Schneehöhe Profile | **−1,4 / −5,5 cm** | −6,8 / −11,8 cm |

**Entscheid nach der Übernahmeregel (Runde 3):** noch keine Physik-Änderung übernommen. Die Schneehöhe wird im Prüfwinter um 6–9 cm schlechter, die Toleranz sind 3 cm. Gelöst in Runde 4–6, siehe Abschnitt 5b.

**Grundkonflikt:** Jede Änderung, die die Energiebilanz verbessert, kostet 5–9 cm Schneehöhe. Wasserwert und Dichte zeigen, dass der Schnee zu dicht ist, nicht zu knapp. Im Prüfwinter trifft die Albedo-Variante den Wasserwert fast genau (+1 %), die Schneehöhe ist trotzdem 14 cm zu tief. Der passende Hebel wäre eine langsamere Setzung im Altschnee. Die lässt sich in SNOWPACK nur im Quellcode ändern (`Laws_sn.cc`, `visc_*_fudge`).

## 5b. Runde 4–6: Konflikt gelöst

**Runde 4** prüfte die bisher nicht getesteten Stellschrauben einzeln: Stabilitätsmodelle (Schlögl einfach/mehrfach, Holtslag, Richardson), Neuschneedichte (BELLAIRE, PAHAUT), Reif-Feuchteschwelle.
- PAHAUT: Neuschnee oben −77 → −56 kg/m³, Kruste +8,5 → +6,1 cm, ohne HS-Verlust → übernahmefähig.
- Holtslag / Schlögl einfach: geben Schneehöhe zurück und verdoppeln die Reif-Erkennung, erhöhen aber den Wasserwert.
- Schlögl mehrfach, Richardson, BELLAIRE verworfen; Reif-Feuchteschwelle nicht ausgewertet (Teillauf hing).

**Runde 5** kombinierte Rauigkeit + Albedo mit Holtslag oder Schlögl: Holtslag bringt die HS überall in Ordnung, treibt aber den Wasserwert über die Toleranz (+33 → +45 %).

**Runde 6** = Runde 5 + PAHAUT. Übernommen: **`r6_schl_ogs_pah`** (Prüfwinter):

| Kennzahl | Basis | neu |
|---|---|---|
| Oberfläche klare windstille Nacht (Stationen) | −1,9 °C | **−0,5 °C** |
| Oberfläche Profil | −3,6 °C | **−2,6 °C** |
| Neuschnee oben 0–5 cm | −75 kg/m³ | **−50 kg/m³** |
| erste harte Schicht zu tief um | 8,7 cm | **3,5 cm** |
| Wasserwert zu hoch um | 21 % | **16 %** |
| Hart erkannt / Fehlalarm (SF) | 53 / 15 % | **61 / 18 %** |
| Bruchharsch erkannt / Fehlalarm (SF) | 18 / 9 % | **28 / 17 %** |
| Schneehöhe Stationen / Profile | −6,3 / −5,8 cm | −8,1 / −7,5 cm (innerhalb 3 cm) |
| Neuschnee 24 h / Setzung 72 h | −1,4 / +1,3 cm | −3,8 / +3,6 cm (am Rand) |
| mittlere Dichte | +38 kg/m³ | +53 kg/m³ (schlechter, offener Fehler 5) |

Alternative mit Holtslag statt Schlögl: bessere Schneehöhe und doppelte Reif-Erkennung, aber Wasserwert +28 statt +16 %. Details im Physik-Register.

## 6. Fehlerliste nach Phase 1

| # | Fehler | Stand |
|---|---|---|
| 1 | Oberflächenreif nie erkannt | **im Hindcast behoben** (Auslesefehler); App offen. Rest-Untererkennung ist Physik: Reif bildet sich zu selten |
| 2 | Schmelzen abends zu lange | **mittel** statt gross (halb Messstreuung); Rest +7 Punkte |
| 3 | klare windstille Nacht zu kalt | **mit Runde 6 klein** (Prüfwinter −1,9 → −0,5 °C) |
| 4 | harte Schicht zu dünn und zu tief | Tiefe mit Runde 6 deutlich besser (+8,6 → +3,2 cm), Dicke unverändert |
| 5 | Dichte: Neuschnee zu locker, Altschnee zu dicht | Neuschnee mit PAHAUT besser (−77 → −42); Altschnee bleibt zu dicht (nur per Quellcode lösbar) |
| 6 | Nässe Südhang verpasst | offen (nur Richards hilft, hat aber Nebenwirkungen) |
| 7 | windgeprägte Oberfläche fehlt | im Modell nicht abgebildet |
| 8 | Albedo mittags zu hoch | mit Schmucki-Albedo kleiner (+0,10 → +0,08) |
| 9 | Lufttemperatur ICON −0,5 °C | Antrieb, kein Physikfehler |
| 10 | Schneehöhe / Ausaperung | schwankt je Winter mit dem Niederschlag (Antrieb) |

## 7. Vorschläge für snow-mapper-v17 (umsetzen nur durch dich)

1. **Reif auslesen** (`variant_a/classify.py`): Wenn der .pro-Code 0513 den Zusatzwert 660 trägt, liegt Oberflächenreif; die Grösse steht in 0514. Heute wird beides abgeschnitten. Sofort umsetzbar, ohne Nebenwirkungen.
2. **Physik-Konfiguration (Runde 6, übernahmefähig):** `ROUGHNESS_LENGTH = 0.01`, `ATMOSPHERIC_STABILITY = MO_SCHLOEGL_UNI`; in `[SnowpackAdvanced]`: `MINIMUM_L_ELEMENT = 0.001`, `HEIGHT_NEW_ELEM = 0.002`, `ALBEDO_PARAMETERIZATION = SCHMUCKI_OGS`, `HN_DENSITY = PARAMETERIZED`, `HN_DENSITY_PARAMETERIZATION = PAHAUT`. Die feineren Elemente verlängern die Rechenzeit; vorher in der App-Pipeline messen.
3. **Offener Punkt Setzung:** Für eine saubere Lösung braucht es einen SNOWPACK-Patch, der die Setzung im Altschnee bremst. Erst im Hindcast testen, dann entscheiden.
