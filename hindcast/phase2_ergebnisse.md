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
