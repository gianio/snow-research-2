# Phase 2: Oberfläche aus beobachteten Schneeoberflächen lernen (intern)

Lauf 49040529963 (`hindcast/sf_ml.py`). Modell wird nicht gespeichert (Entscheid: vorerst nur intern). Nur Kennzahlen je Gruppe.

**Daten:** 38'268 Ziele nach Entfernen doppelter Meldungen (2024/25: 19'797, 2025/26: 18'471), 8 Kategorien.
**Merkmale:** S = 42 SNOWPACK-Merkmale (wie App-RF) + Reif-Marker; W = 34 Wetter der letzten Tage; T = Gelände + Tageszeit.
**Prüfung:** A = Training 2024/25, Test 2025/26 (Prüfwinter); B = umgekehrt. Hyperparameter vorab fest.
Mass je Kategorie: Treffer − Fehlalarm (0 = Raten, 1 = perfekt).

## Ergebnis 1 (Basis-Physik c_kt_p120)

| Verfahren | A (Prüfwinter) | B | Anteil richtig A / B |
|---|---|---|---|
| Mehrheitsklasse | 0.00 | 0.00 | 32 / 29 % |
| Physik-Übersetzung (Phase 1) | +0.18 | +0.18 | – |
| **LightGBM S+W+T** | **+0.27** | **+0.28** | **46 / 44 %** |
| Random Forest S+W+T | +0.28 | +0.27 | 45 / 42 % |
| Logistische Regression S+W+T | +0.28 | +0.27 | 43 / 37 % |
| LightGBM nur S | +0.24 | +0.24 | 43 / 40 % |
| LightGBM S+W | +0.26 | +0.27 | 45 / 43 % |
| Kontrolle: vertauschte Labels | +0.01 | +0.00 | 19 / 19 % |

LightGBM gegen Physik-Übersetzung: **+0.09 (95 %-Intervall +0.08 bis +0.10)** in beiden Richtungen, Bootstrap über rund 200 Beobachtungstage.

## Je Kategorie (A, Prüfwinter; Treffer / Fehlalarm)

| Kategorie | n | Physik | LightGBM |
|---|---|---|---|
| Neuschnee | 5878 | 69 / 24 % | 68 / 17 % |
| kantig | 1239 | 29 / 17 % | 19 / 5 % |
| Reif klein | 1176 | 5 / 2 % | 13 / 3 % |
| Reif gross | 711 | 7 / 2 % | 3 / 0 % |
| feucht | 1663 | 37 / 7 % | **54 / 8 %** |
| hart | 2160 | 53 / 15 % | 45 / **7 %** |
| Bruchharsch | 3060 | 18 / 9 % | **38 / 12 %** |
| uneben (Wind) | 2584 | 0 / 0 % (nicht abgebildet) | **40 / 13 %** |

## Lesart

- Das Lernen bringt in beiden Richtungen gleich viel (+0.09), die Kontrolle fällt auf Zufallsniveau: kein Zufallsbefund.
- Den grössten Gewinn gibt es dort, wo die Physik-Übersetzung schwach ist: windgeprägt (0 → 40 %), Bruchharsch (18 → 38 %), feucht (37 → 54 %), weniger Fehlalarme bei hart und Neuschnee.
- Wetter der letzten Tage trägt am meisten (Einstrahlung 24/72 h, Wind seit Schneefall, Neuschnee 24 h, Langwelle); SNOWPACK allein schafft schon +0.24.
- **Schwach bleibt Reif gross**: selten, und die Entscheidung «wahrscheinlichste Klasse» unterdrückt ihn. Die logistische Regression trifft ihn besser (17–43 %), mit mehr Fehlalarm → Entscheidungsgewichte je Klasse als nächster Schritt.
- **Physik-Variante r3_ogs:** Die feste Übersetzung wird besser (+0.18 → +0.19/+0.21), nach dem Lernen bleibt es gleich (+0.27/+0.28). Das Lernen gleicht die Physik-Unterschiede an der Oberfläche aus; die Physik-Verbesserungen zählen vor allem dort, wo kein gelerntes Modell dazwischen steht (Schichten, Temperaturen, Schneehöhe).
- Absolut bleibt die Aufgabe schwer: 46 % richtig bei 8 Kategorien (Mehrheitsklasse 32 %). Ein Teil davon ist Beobachter-Unschärfe (benachbarte Kategorien wie hart / Bruchharsch / uneben).

## Lauf 2: Entscheidungsgewichte je Kategorie (Lauf 49043263799)

Gewichte nur aus dem Trainingswinter (Vorhersagen ausserhalb der Stichprobe, 5 Gruppen nach Beobachtungstag). Gefunden: Reif gross ×4, Reif klein und kantig ×1.4, Neuschnee ×0.5–0.7.

| | A (Prüfwinter) | B |
|---|---|---|
| LightGBM ohne Gewichte | +0.27 | +0.28 |
| LightGBM mit Gewichten | +0.28 | +0.28 |

- Im Mittel kein Gewinn: Die Gewichte verschieben nur. Reif gross 3 → 11 % (A) bzw. 9 → 30 % (B), Reif klein und feucht höher; dafür Neuschnee und Bruchharsch tiefer, Anteil richtig 44 / 39 %.
- Ob die Verschiebung sinnvoll ist, hängt davon ab, was im Gebrauch schlimmer ist (verpasster Reif oder verpasster Neuschnee); das ist eine Entscheidung, keine Messfrage.
- Mit diesen Merkmalen liegt das Niveau stabil bei +0.27 bis +0.28, unabhängig vom Verfahren (LightGBM, Random Forest, logistische Regression) → die Grenze liegt in den Merkmalen und der Beobachter-Unschärfe, nicht im Verfahren.

## Lauf 3: Lernen auf der neuen Physik (Runde 6, Lauf 49060967942)

38'219 Ziele mit Modellwerten in allen drei Varianten. Mittel Treffer − Fehlalarm:

| | A: Prüfwinter 2025/26 | B: 2024/25 |
|---|---|---|
| Physik-Übersetzung Basis c_kt_p120 | +0.18 | +0.18 |
| Physik-Übersetzung r6_schl_ogs_pah (übernommen) | **+0.20** | **+0.22** |
| Physik-Übersetzung r6_holt_ogs_pah | +0.22 | +0.23 |
| LightGBM auf Basis | +0.27 | +0.27 |
| LightGBM auf r6_schl_ogs_pah | +0.27 | +0.28 |
| LightGBM auf r6_holt_ogs_pah | +0.27 | +0.28 |

- Die feste Physik-Übersetzung wird mit der neuen Physik in beiden Wintern besser (+0.02 bis +0.05): hart 53 → 61 %, Bruchharsch 18 → 28 %, feucht 37 → 42 %, weniger Neuschnee-Fehlalarm (24 → 20 %). Das ist der Teil, der in der App ohne gelerntes Modell direkt wirkt.
- Nach dem Lernen bleibt es bei +0.27/+0.28, gleich wie in Lauf 1 und mit r3_ogs. Die bessere Physik liefert dem Lernen also keine neue Information, die es nicht schon aus Wetter und Basis-Physik zieht.
- Folgerung: Weitere Physik-Feinarbeit hebt das gelernte Oberflächenmodell nicht. Grenzen sind Merkmale (was am Ort und am Tag tatsächlich passiert ist) und die Unschärfe der Beobachtung.

## Lauf 4: Obergrenze und Meldungen der Vortage (Lauf 49063042908)

### Beobachter-Übereinstimmung

521 Paare von Meldungen am selben Tag, auf ~1 km, gleiche Exposition (481 Gruppen):
- gleiche Kategorie: **67 %** (mit zusammengelegten Nachbarn hart/brüchig/uneben und Reif klein/gross: 74 %).
- je Kategorie: Neuschnee 76 %, feucht 71 %, Bruchharsch 64 %, hart 63 %, uneben 61 %, kantig 52 %, Reif 51–52 %.
- Ein Teil der Paare kann von derselben Person stammen → eher zu hoch. Grobe Obergrenze für «Anteil richtig»: rund zwei Drittel.
- **Korrektur 30.12.:** Nur Paare, die über 100 m auseinander liegen und nicht in derselben Minute erfasst sind (1397), stimmen zu **58 %** überein (Kappa 0.43). Die 67 % enthielten nahe Mehrfacheinträge. Einzelheiten unten im Abschnitt «Kategorien-Test».

### Merkmalsgruppe O: Meldungen der Vortage im Umkreis (gleiche Exposition, nie derselbe Tag)

Abdeckung: 85 % der Ziele haben am Vortag eine Meldung ≤ 10 km, 93 % in 3 Tagen ≤ 10 km, 99 % ≤ 30 km.

| Mittel Treffer − Fehlalarm (Anteil richtig) | A: Prüfwinter | B |
|---|---|---|
| Physik-Übersetzung (Basis / Runde 6) | +0.18 / +0.20 | +0.18 / +0.22 |
| LightGBM S+W+T (Physik + Wetter + Gelände) | +0.27 (46 %) | +0.27 (44 %) |
| Persistenz: häufigste Kategorie der Vortage | **+0.36** (50 %) | **+0.36** (47 %) |
| LightGBM nur O | +0.33 (43 %) | +0.34 (42 %) |
| **LightGBM S+W+T+O** | **+0.40 (56 %)** | **+0.43 (55 %)** |
| Gewinn durch O (Bootstrap 95 %) | +0.13 (+0.12 bis +0.14) | +0.16 (+0.15 bis +0.18) |
| Kontrolle vertauschte Labels | −0.00 | +0.00 |

- Mit Meldung am Vortag ≤ 10 km: +0.28 → +0.42 (A), +0.27 → +0.45 (B); ohne: +0.24 → +0.30 bzw. +0.27 → +0.34.
- Gewinne vor allem dort, wo die Physik schwach ist: Reif klein 12 → 30 %, Reif gross 3 → 18 % (A), kantig 19 → 32 %, Bruchharsch 39 → 52 %, uneben 41 → 51 %, hart Fehlalarm 7 → 5 %.
- Mit Runde-6-Physik gleich (+0.39 / +0.43).

### Lesart

- Die einfache Regel «was die Nachbarn gestern meldeten» schlägt Physik + Wetter + Lernen (+0.36 gegen +0.27). Die Oberfläche ist räumlich und zeitlich zusammenhängender, als Modell und Antrieb abbilden.
- Am besten ist die Kombination: Physik/Wetter sagen, was sich seit gestern ändert (Neuschnee, feucht), die Meldungen sagen, wie es war. Mit 56 % richtig liegt sie nahe an der Beobachter-Übereinstimmung (~67 %).
- **Voraussetzung im Gebrauch:** Meldungen müssen live vorliegen. Diese Auswertung nutzt die SF-Daten, die nicht öffentlich werden dürfen; für die App kämen nur eigene Meldungen (Community) in Frage. Deren Dichte entscheidet, wie viel vom Gewinn übrig bleibt (ohne Meldung in der Nähe: +0.03 bis +0.07).
- Ein Teil des Gewinns kann daher kommen, dass dieselben Personen am selben Ort mehrfach melden (Gewohnheit der Meldenden); auch das wäre im Gebrauch so.

## Lauf 5: Reichweite einer Meldung, Meldedichte, Treffer je Fehlalarm (Lauf 49086915208)

### Wie weit reicht eine Meldung? (gleiche Exposition, Anteil gleicher Kategorie)

| Abstand | selber Tag | +1 Tag | +2 Tage | +3 Tage |
|---|---|---|---|---|
| 0–1 km | 63 % | 58 % | 46 % | 40 % |
| 1–3 km | 53 % | 48 % | 41 % | 35 % |
| 3–10 km | 44 % | 38 % | 32 % | 28 % |
| 10–30 km | 40 % | 33 % | 29 % | 27 % |
| 100–300 km (Zufallsniveau der Jahreszeit) | 34 % | 29 % | 26 % | 24 % |

Höhenunterschied (< 10 km, selber/nächster Tag): < 150 m 55 %, 150–400 m 42 %, > 400 m 40 %.

- Der Vorsprung über dem Zufallsniveau halbiert sich nach rund **3 km**, rund **2 Tagen** und rund **150–200 m** Höhenunterschied.
- Grobe Dichte für ein flächendeckendes Bild nur aus Meldungen: eine Meldung je ~30 km² (Radius 3 km) × 3 Expositionen × 2–3 Höhenbänder,
  alle 2 Tage erneuert → rund **15–25 Meldungen je 100 km² und Tag**. Die SF-Daten haben dort, wo gemeldet wird, rund 0.4 je 100 km² und Tag.
- Vorbehalt: Viele Paare am selben Ort am Folgetag stammen wohl von derselben Person (Hütte, Hausberg).

### Ausdünnen (A / B, Mittel Treffer − Fehlalarm)

| behalten | Meldungen Vortag ≤ 10 km je Ziel | Ziele mit ≥ 1 | Persistenz | Modell + Meldungen |
|---|---|---|---|---|
| 100 % | 1.3 | 85 % | +0.36 / +0.36 | +0.40 / +0.43 |
| 50 % | 0.7 | 52 % | +0.29 / +0.30 | +0.35 / +0.37 |
| 20 % | 0.3 | 24 % | +0.19 / +0.20 | +0.30 / +0.32 |
| 5 % | 0.1 | 6 % | +0.07 / +0.08 | +0.28 / +0.28 |
| ohne | – | – | – | +0.27 / +0.28 |

- Der Gewinn wächst etwa mit dem Anteil der Ziele, die am Vortag eine Meldung ≤ 10 km haben. Es gibt keine Schwelle; jede Meldung zählt dort, wo sie liegt.
- Mit dem Modell als Grundlage fällt man bei wenigen Meldungen nie unter das Modell allein (die reine Persistenz schon).

### Was Schwellen/Gewichte je Kategorie erreichen (Prüfwinter A; B ähnlich)

| Kategorie | ohne Meldungen: Treffer bei 10 % FA | Fehlalarm bei 67 % Treffer | mit Meldungen: Treffer bei 10 % FA | Fehlalarm bei 67 % Treffer |
|---|---|---|---|---|
| feucht | 61 % | **12 %** | 67 % | **10 %** |
| hart | 57 % | **15 %** | 77 % | **6 %** |
| Bruchharsch | 35 % | **28 %** | 58 % | **15 %** |
| Neuschnee | 55 % | 15 % | 63 % | 12 % |
| kantig | 33 % | 27 % | 56 % | 15 % |
| Reif klein / gross | 36 / 43 % | 27 / 21 % | 55 / 66 % | 16 / 10 % |
| uneben | 34 % | 30 % | 52 % | 18 % |

- 67 % Treffer sind für feucht und hart schon ohne Meldungen mit 12–15 % Fehlalarm erreichbar; Bruchharsch kostet ohne Meldungen 28–30 %, mit Meldungen 15–17 %.
- Die Kurven sind auf dem Prüfwinter abgelesen (beschreibend); im Gebrauch würde die Schwelle im Trainingswinter festgelegt, leicht schlechter.

## Krusten-Test (Profil-Lauf 49089715374 mit CRUST_FEATURES, Auswertung 49121893870)

Frage: Steckt in Einstrahlung, Temperatur und Wind mehr Krusten-Information, als SNOWPACK
und die bisherigen Wettermerkmale liefern? Dafür 12 Krusten-Merkmale (K) direkt aus dem
Antrieb am echten Hang: Kurzwelle auf den 35°-Hang (24 h, 72 h, seit Schneefall), Stunden
und Energie mit Schmelzbilanz > 0, Stunden seit letztem Schmelzen, Schmelz-Gefrier-Zyklen
seit Schneefall, «jetzt wieder gefroren», Regen seit Schneefall. Vorhanden für alle 38248 Ziele.

| | Aufteilung A (Test 2025/26) | Aufteilung B (Test 2024/25) |
|---|---|---|
| S+W+T | +0.27 | +0.27 |
| S+W+T+K | +0.27 | +0.27 |
| Gewinn durch K (95 %-Intervall) | −0.00 (−0.01 bis +0.00) | −0.00 (−0.01 bis +0.00) |
| BREAKABLE: FA bei 67 % Treffer, ohne/mit K | 28 / 28 % | 29 / 30 % |
| HARD: FA bei 67 % Treffer, ohne/mit K | 15 / 15 % | 12 / 14 % |
| MOIST: FA bei 67 % Treffer, ohne/mit K | 12 / 11 % | 13 / 14 % |

Ergebnis: **kein Gewinn**, in keiner Klasse. Was der Antrieb über Krusten weiss, haben
SNOWPACK und die Wettermerkmale (Kurzwelle 24/72 h, Maximaltemperatur, Wind seit Schnee)
bereits. Ein eigenes Oberflächen-Modul auf demselben Antrieb würde Bruchharsch nicht
wesentlich heben. Der Rest des Fehlers liegt in Dingen, die im Antrieb fehlen (kleinräumiger
Wind und Verfrachtung, lokale Bewölkung, Befahrung) oder in der Unschärfe der Meldungen
selbst (Beobachter-Übereinstimmung 63 % am selben Ort und Tag).

Nebenbefund Gewichte (S+W+T + Gewichte): MOIST 66 % Treffer bei 12–14 % Fehlalarm in beiden
Aufteilungen, also das Ziel von 67 % praktisch erreicht. BREAKABLE fällt mit den Gewichten
(Gewicht 0.7, weil häufig); für BREAKABLE müsste das Gewicht erhöht werden.

## Lauf 6 (49143704448): Meldungen ins Modell einrechnen + Spezialisten-Läufe

Basis r6_schl_ogs_pah; Spezialisten (Schneehöhe egal): r7_rich (Richards, nass), c_kt_p120
(alte Basis, Neuschnee), r6_holt_ogs_pah (Holtslag, Reif). 38212 gemeinsame Ziele.
Nachführung: Abweichung Meldung − Modell (Modell ohne diese Meldung gelernt) der Meldungen der
Vortage (1–3 Tage, ≤ 30 km, gleiche Exposition), gewichtet mit den gemessenen Halbwertslängen
3 km / 2 Tage / 175 m; Korrektur P + Abw.·Gewicht/(Gewicht + w0), w0 und Stärke nur im
Trainingswinter gewählt. Kunstdaten-Kontrolle (zufällige Meldungen): Gewinn 0.00–0.01.

Mittel Treffer − Fehlalarm (A: Test 2025/26 / B: Test 2024/25):

| Variante | A | B |
|---|---|---|
| S+W+T | +0.27 | +0.28 |
| + Spezialist Richards | +0.27 | +0.27 |
| + Spezialist alte Basis | +0.27 | +0.28 |
| + Spezialist Holtslag | +0.27 | +0.28 |
| + alle Spezialisten | +0.27 | +0.27 |
| S+W+T+O (Meldungsanteile als Merkmale, bisher) | +0.40 | +0.44 |
| **Nachführung S+W+T** | **+0.43** | **+0.46** |
| S+W+T+O+I (Abweichungen als Merkmale) | +0.39 | +0.42 |
| Nachführung S+W+T+R(alle) | +0.40 | +0.46 |
| alles S+W+T+R+O+I | +0.39 | +0.41 |

Nachführung gegen S+W+T: +0.16 (+0.14 bis +0.18) / +0.19 (+0.17 bis +0.21). Anteil richtig 57 / 56 %
(Beobachter-Übereinstimmung 67 %).

Fehlalarm bei 67 % Treffer (A / B):

| Klasse | S+W+T | S+W+T+O | Nachführung |
|---|---|---|---|
| MOIST | 11 / 13 % | 10 / 11 % | 10 / 12 % |
| HARD | 14 / 12 % | 7 / 6 % | 7 / 6 % |
| BREAKABLE | 28 / 29 % | 16 / 15 % | 17 / 17 % |
| Reif gross | 22 / 23 % | 9 / 8 % | 10 / 9 % |

Ergebnis:
- **Spezialisten bringen nichts** (alle ±0.01). Der Nass-Vorsprung von Richards in der festen
  Physik-Übersetzung (42 → 50 %) verschwindet nach dem Lernen: das Lernen holt die Nässe schon aus
  Oberflächentemperatur, Einstrahlung und Wetter. Zusammen mit dem Krusten-Test: mehr Physik auf
  denselben Wetterdaten hebt die Skiklassen nicht mehr.
- **Meldungen einrechnen ist der Hebel**: +0.16 bis +0.19. Die einfache Nachführung ist am besten
  (vor allem Reif und kantige Körner) und braucht kein neues Lernen mit Meldungen: sie korrigiert
  jede Modellwahrscheinlichkeit nachträglich. Merkmale aus Abweichungen bringen über die
  Meldungsanteile hinaus nichts.
- Ziel 67 % Treffer: nass bei 10–12 %, hart bei 6–7 %, Bruchharsch bei 16–17 % Fehlalarm, sofern
  Meldungen der Vortage in der Nähe sind (90 % der Ziele).

## Skiklassen-Engine, Ziel 85 % Treffer (49166676570)

Gemeinsame Klassen Stufe 1: Pulver (Neuschnee, kantig, Reif) / Nass / Kruste (hart, Bruchharsch);
uneben weggelassen. Engine = Random Forest der App (an SLF-Profilen gelernt, nie an SF), Klassen
zusammengelegt; Nachführung mit Meldungen der Vortage; Schwelle je Klasse im Trainingswinter auf
85 % Treffer gesetzt, im anderen Winter geprüft («möglich», mehrere Klassen je Ort erlaubt).

Treffer / Fehlalarm im Testwinter (A: 2025/26 · B: 2024/25):

| Klasse | App-RF | App-RF + Nachführung | intern LightGBM + Nachführung |
|---|---|---|---|
| Pulver | 85/38 · 85/45 | 84/20 · 86/25 | 84/19 · 81/16 |
| Nass | 84/35 · 86/37 | 82/28 · 87/34 | 86/23 · 87/26 |
| Kruste | 77/59 · 93/74 | 86/32 · 84/31 | 86/25 · 84/28 |
| eine Klasse richtig | 64 · 62 % | 76 · 74 % | 77 · 76 % |
| Orte mit ≥ 2 Klassen | 63 · 77 % | 40 · 46 % | 30 · 31 % |

- 85 % Treffer je Klasse sind mit der App-Engine erreichbar. Ohne Meldungen kostet das 35–74 %
  Fehlalarm (Kruste fast überall «möglich»), mit Nachführung 20–34 %.
- Mit Nachführung ist die App-Engine fast so gut wie ein intern gelerntes Modell: ein gelerntes
  Modell in der App ist für Stufe 1 nicht nötig.
- Stufe 2 geht nicht: Bruchharsch wird nur in 4–5 % als brechend erkannt (App-Label), Pulver alt
  wird in 76–86 % als frisch angezeigt.
- Schwellen App-RF (Mittel A/B): Pulver 0.14, Nass 0.027, Kruste 0.24.

Karte (Artefakt, privat): App-Live-Lauf 13.12.2026 10 UTC, Raum Davos, Schwellen App-RF, ohne
Nachführung (live nur 3 Community-Meldungen). Kruste «möglich» auf 98 % der verschneiten Fläche.

## Skiklassen-Engine mit Ereignis-Logik (Hindcast 49534389246, Auswertung 49549799981)

Neuer Hindcast c_kt_p120 (Physik wie App live), mit App-Zeitreihen an den SF-Punkten (app_ref 555bb30,
Modellzeilen verschlüsselt). Engine je Hang und Tageszeit: genug Schnee → jetzt nass (Wasser oben;
Sulz, wenn nachts gefroren) → letztes Ereignis (Schneefall / Schmelzen+Wiedergefrieren / Wind / Regen)
→ sonst hart-gesetzt. Schwellen nur im Trainingswinter an SF geeicht. 38 190 SF-Ziele, 3646 SLF-Profile.
Werte: A (Test 2025/26) · B (Test 2024/25).

**Eine Klasse je Ort (Pulver/Nass/Kruste), Mittel Treffer − Fehlalarm**

| | ski6 Regeln | ski6 RF live | Engine Startwerte | Engine geeicht | Physik-Übersetzung |
|---|---|---|---|---|---|
| Mittel T − F | +0.30 · +0.31 | +0.34 · +0.33 | +0.35 · +0.35 | **+0.40 · +0.37** | +0.36 · +0.29 |
| Anteil richtig | 52 · 53 % | 49 · 52 % | 53 · 54 % | 60 · 59 % | – |
| Kruste T/F | 65/37 · 67/37 % | 47/17 · 47/16 % | 55/31 · 54/28 % | 56/22 · 50/19 % | 58/19 · 44/18 % |
| Nass T/F | 24/4 · 26/4 % | 35/6 · 33/7 % | 52/14 · 49/14 % | 46/11 · 43/10 % | 37/7 · 38/7 % |

Engine geeicht gegen ski6 RF live: +0.06 (+0.04…+0.08) · +0.03 (+0.01…+0.05).

**Mit Trefferquote-Tabelle (Ausgang × Exposition × Tageszeit) und Nachführung**

| | ski6 Regeln | ski6 RF live | Engine | intern LightGBM |
|---|---|---|---|---|
| 8 Kategorien, Tabelle | +0.12 · +0.09 | +0.16 · +0.13 | +0.18 · +0.14 | +0.27 · +0.27 |
| 8 Kategorien, + Nachführung | +0.39 · +0.41 | +0.40 · +0.41 | +0.40 · +0.41 | +0.42 · +0.44 |
| G1 richtig, Tabelle | 61 · 61 % | 66 · 65 % | 65 · 64 % | 73 · 69 % |
| G1 richtig, + Nachführung | 73 · 71 % | 74 · 72 % | 76 · 72 % | 78 · 76 % |

Engine + Nachführung gegen ski6 RF live + Nachführung: +0.01 (−0.00…+0.03) · −0.00; gegen LightGBM
+ Nachführung: −0.08 · −0.09. Anzeige «sicher» (≥ 0.8) mit Nachführung: 34 % der Orte, dort 93 %
richtig (A) · 60 % / 85 % (B).

**SLF-Profile** (für die Engine nie Training; der App-RF wurde an ihnen gelernt): Mittel T − F
ski6 Regeln +0.30, ski6 RF live +0.54, Engine +0.33 (A) / +0.31 (B); Kruste im Profil getroffen
60 / 56 / 45 / 38 %.

**Erfolgskriterien**

- ≥ Physik-Übersetzung: als genannte Klasse ja (+0.04 · +0.08, gesichert); auf 8 Kategorien mit
  Tabelle nein (+0.18 · +0.14 gegen +0.18).
- Nahe LightGBM / 76 % mit Nachführung: 76 % in A, 72 % in B; LightGBM bleibt 0.08–0.09 vorne.
  Gegen ski6 RF live + Nachführung kein Unterschied.
- Kruste klar besser als RF: mehr Treffer (56/50 gegen 47 %), aber mehr Fehlalarm; T − F +0.34 · +0.31
  gegen +0.30 · +0.31. Nicht klar.
- SLF-Profile nicht schlechter: gegen ski6 Regeln ja, gegen RF live nein (verzerrt, aber Kruste im
  Profil ist schwächer).

**Befunde**

- Die Eichung schaltet den Windzweig ab (scour 9, Krusten «Wind» und «Regen-Kälte» kommen kaum vor);
  Zusatz uneben trifft nie. Wind-/Verfrachtungsmerkmale des Modells tragen an SF nichts.
- Hart-gesetzt kommt selten vor (0.3–4 %); was nicht Pulver oder nass ist, endet fast immer als
  Sonnenkruste.
- Brechend gegen tragend: +0.03 · +0.02 → trägt nicht, nicht anzeigen. Reif: +0.04 · +0.12.
- Gewinn gegenüber ski6 vor allem bei Nass (Wasser oben statt App-Label) und Pulver.
- Fallbeispiel 13.12. 13 UTC: Modell ohne Wasser oben bis 1500 m (top_lw 0), unter ~1000 m schneefrei;
  Engine Sonnenkruste auf Süd, sonst Pulver alt-locker; ski6 Regeln Kruste auf flach/Süd, RF überall
  Pulver. Die Hindcast-Punkte rasten auf 900/1200/1500/1800/2100 m ein, das Band 1400–1600 m ist
  nicht aufgelöst.

## Kategorien-Test (Läufe 52843591689, 52844447829, 52844963590; Skript kategorien_test.py)

Frage: Sind die Schneeklassen so geschnitten, dass Menschen sie unterscheiden und das Modell sie treffen kann?
SF-Ziele wie oben (38 191, Winter 2024/25 und 2025/26, Physik wie App), dazu 3532 SLF-Profile aus vier Wintern.
App-Stand 27.12. (`RF_MAP 1`, `RF_KEEP_CRUST 1`). Die Sonnenkrusten-Regel ist seit dem Hindcast unverändert.

**Was zwei Menschen am selben Hang gleich melden** (1397 unabhängige Paare, > 100 m, nicht gleiche Minute)

| Zuschnitt | gleich | Kappa |
|---|---|---|
| 8 Kategorien wie gemeldet | 58 % | 0.43 |
| 5: locker · feucht · trägt · bricht · uneben | 64 % | 0.45 |
| 4: locker · feucht · Kruste (trägt + bricht) · uneben | 71 % | **0.53** |

Sagt eine Person «trägt», sagt die andere in 48 % auch «trägt» und in 36 % «bricht». Selten bestätigt: locker kantig
27 %, kleiner Reif 11 %. Uneben (Wind) 51 %, in 33 % sagt die andere Neuschnee.

**Kruste: der Schalter `RF_KEEP_CRUST` an der Saison nachgerechnet** (Mittel Treffer − Fehlalarm über locker, feucht, Kruste/hart)

| Variante | 2024/25 | 2025/26 | Kruste Treffer / Fehlalarm |
|---|---|---|---|
| nur Regeln | +0.312 | +0.298 | 67 / 37 · 65 / 37 % |
| RF allein (`RF_KEEP_CRUST 0`) | +0.335 | +0.335 | 47 / 16 · 47 / 17 % |
| **App heute** (Regel-Kruste bleibt immer) | +0.287 | +0.270 | 68 / 38 · 67 / 38 % |
| Regel-Kruste nur bei < 5 cm lockerem Schnee | +0.325 | +0.329 | 56 / 22 · 60 / 24 % |
| **dazu: sagt der RF «nass», gilt nass** | **+0.339** | **+0.350** | 53 / 20 · 56 / 21 % |

- Gegen heute: +0.052 (95 %: +0.038 bis +0.065) und +0.080 (+0.067 bis +0.092). Der Vorrang für «nass» kam nachträglich
  dazu und ist nicht getrennt gewählt.
- Die Grenze ist unkritisch (Lauf 52844963590): zwischen 0 und 6 cm gleich gut (+0.338 bis +0.340 · +0.348 bis +0.350), ab 8 cm
  schlechter. Neben dem RF bringt die Sonnenkrusten-Regel also nichts mehr; sie schadet, wo sie bei tiefem lockerem Schnee gewinnt.
  5 cm passt zu `SK_POWDER_MIN` (Pulver ab 5 cm).
- Umsetzung (App, Python und Client gleich): Sonnenkrusten-Zeile in `classify_ski6` nur bei `powder_depth_cm < SK_POWDER_MIN`;
  in `ski6_rf` bleibt die Regel-Kruste nur, wenn der RF nicht «wet» sagt (entsprechend `clsSki6rules` und `clsSki6`).
- Die Karte zeigt heute an 44 % der Ziele Kruste, gemeldet ist Kruste an 26 %. Mit der Änderung 28 %.
- SLF-Profile (vier Winter, der RF kennt sie aus dem Training): +0.13 · +0.09 · +0.15 · +0.15 gegen heute. Unabhängig vom RF: Wo die
  Regel greift, hat das Profil bei < 5 cm lockerem Schnee im Modell in 52 % der Fälle eine Kruste, ab 5 cm in 28 % (alle Profile 21 %).
- Mehr Schmelzstunden retten die Regel über 5 cm nicht (jede zusätzliche Grenze fällt im anderen Winter weg).
- Live 28.–30.12. (26 Meldungen von 6 Personen, 23 Profile): 21 von 49 richtig heute, 20 mit der Änderung, also kein Unterschied.

**Nachtrag 30.12.: Die gezeichnete Karte rechnet anders als die App** (Läufe 52848192670, 52848807271, 52849572725; `kategorien_test.py pr`)

Beim Bau der App-Änderung gefunden: Die Kacheln rechnen nur die Werte aus `metsFor('ski6')`, dort fehlten `sun_crust` und `rf_*`. Ab
Zoom 7 zeigt die Karte darum die blossen Regeln, ohne Sonnenkruste und ohne RF. «App heute» in den Tabellen hier meint die Vollrechnung
(Punktkarte, Statistik, Übersicht), **nicht** das gezeichnete Bild. Der Satz «die Karte zeigt an 44 % Kruste» gilt also nur für diese.

| Mittel T − F (richtig) | 2024/25 | 2025/26 | über 1800 m | unter 1800 m |
|---|---|---|---|---|
| gezeichnet heute | +0.300 (57 %) | +0.338 (58 %) | +0.320 · +0.366 | +0.254 · +0.287 |
| gerechnet heute | +0.287 (49 %) | +0.270 (48 %) | | |
| nur Regeln, Sonnenkruste < 5 cm | +0.300 (57 %) | +0.338 (58 %) | +0.320 · +0.366 | +0.254 · +0.287 |
| Vorversuch oben auf der Karte (RF «dünn» gilt) | +0.339 (53 %) | +0.350 (52 %) | +0.426 · +0.434 | +0.230 · +0.236 |
| **App-PR: RF wählt nur die Oberfläche, dünn sagt die Schneehöhe** | **+0.372 (58 %)** | **+0.386 (58 %)** | **+0.434 · +0.440** | **+0.289 · +0.309** |

- Gegen die gezeichnete Karte: +0.072 (+0.058 bis +0.087) und +0.047 (+0.036 bis +0.060), besser in jeder Aufteilung (Süd/Nord/flach,
  Tageszeit, Monat, Höhe). Der Gewinn kommt aus dem RF; die 5-cm-Grenze allein ändert die Gruppen nicht, sie verhindert nur, dass die
  Sonnenkrusten-Regel den RF überstimmt.
- «dünn» des RF: Wo die Regeln Pulver zeigen und der RF «dünn» sagt (5 % der Ziele), war zu 73 % lockerer Schnee gemeldet.
- «hart» des RF bleibt: an SLF-Profilen (RF je Winter ungesehen) war es dort zu 62 % hart oder verkrustet (Zufall 40 %); die SF-Beobachter
  melden dort 32 % uneben (Zufall 14 %). Ohne «hart» wäre T − F um 0.005 höher, «uneben» zählt darin aber nicht.
- Live 25.–30.12. (51 Meldungen und Profile): 20 richtig gezeichnet, 21 mit der PR, also kein Unterschied.

**Wenn die Karte eine Klasse zeigt: was wurde gemeldet?** (App heute)

| Karte | Anteil der Ziele | gemeldet |
|---|---|---|
| fünf Pulverstufen | 24 % | in allen fünf fast gleich: 48–60 % Neuschnee, 19–36 % uneben (Wind) |
| lockerer Altschnee (kantig) | 7 % | 23 % kantig, 18 % Neuschnee, 24 % Reif |
| Kruste | 44 % | 41 % Kruste, 40 % locker, 11 % uneben, 9 % feucht |
| durchgehend hart | 1 % | **4 % hart**, 34 % uneben, 23 % kantig |
| gesetzt / kompakt | 1 % | 3 % hart, 27 % kantig, 21 % uneben |
| nass / faul | 5 % | 46 % feucht |
| Sulz | < 0.1 % | kommt an den Meldezeiten praktisch nicht vor, nicht prüfbar |

**Pulvertiefe** (1977 Profile mit ≥ 3 cm lockerer Auflage): dieselbe der fünf Stufen in 26–29 % (Zufall 20–22 %), halbe aller
Abweichungen grösser als 11–12 cm, Rangkorrelation 0.20–0.35. Zwei Stufen (Grenze 15 cm): 60–71 % (Zufall 54–60 %).

**Pulver auf Kruste** (3–12 cm locker auf Kruste): in 267 von 3580 Profilen (7.5 %). Das Modell findet 60 von 266 und zeigt es
332-mal falsch, also stimmt es in 15 % der Fälle. Als eigene Kartenklasse nicht brauchbar, als Meldung schon.

**Trägt oder bricht:** Kein einzelner Modellwert trennt es (AUC 0.45–0.63; lockerer Schnee, Schneehöhe, gefrorene Unterlage,
Schmelzstunden, Krustendicke, Dichte).

**Schraffur «unsicher»:** Wahrscheinlichkeit der gezeigten Gruppe unter 0.5: 18–20 % der Orte, dort 39–41 % richtig, sonst 60–62 %.
Über 0.8: 69–77 % richtig. Das Modell weiss also, wo es unsicher ist.
