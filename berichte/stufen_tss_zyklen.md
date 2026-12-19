# Oberflächentemperatur-Verlauf: Frost-Tau-Zyklen, Prozess-Regeln, Temperatur-Netz

Nur Kennzahlen. Ziele mit IMIS-Schneestation ≤ 40 km / ≤ 800 m: 81941; davon stationsnah (≤ 3 km, ≤ 300 m): 12234. Treffer − Fehlalarm, Mittel über die Klassen.

## Übersicht

| Lerner | Zeit | Winter | Winter: schlechtester | stationsnah (Zeit) | Unterschied zum Stufenmodell (Zeit A, B) |
|---|---:|---:|---:|---:|---:|
| Stufenmodell (heute) | +0.52 | +0.50 | +0.42 | +0.47 | – |
| Stufenmodell + einfache TSS | +0.53 | +0.52 | +0.43 | +0.48 | [+0.00, +0.02], [+0.01, +0.02] |
| Stufenmodell + Zyklus-Kennwerte | +0.54 | +0.51 | +0.43 | +0.50 | [+0.00, +0.02], [+0.02, +0.03] |
| Prozess-Regeln allein | +0.31 | +0.30 | +0.27 | +0.33 | [-0.24, -0.21], [-0.21, -0.18] |
| Prozess-Regeln mit Literatur-Startwerten (ungeeicht) | +0.28 | +0.28 | +0.25 | +0.31 | [-0.27, -0.24], [-0.24, -0.21] |
| Temperatur-Netz allein | +0.49 | +0.50 | +0.48 | +0.47 | [-0.05, -0.03], [-0.03, -0.01] |
| Mittel Temperatur-Netz + Stufenmodell + Zyklen | +0.54 | +0.53 | +0.48 | +0.51 | [+0.00, +0.02], [+0.01, +0.03] |
| App heute (ski6 mit RF) | +0.23 | +0.22 | +0.11 | +0.20 | [-0.32, -0.29], [-0.30, -0.26] |

## Je Klasse (Zeit-Folds, Mittel)

| Lerner | locker (Neuschnee) | locker (kantig) | feucht | tragfähig | brüchig |
|---|---:|---:|---:|---:|---:|
| Stufenmodell (heute) | +0.66 | +0.52 | +0.55 | +0.52 | +0.34 |
| Stufenmodell + einfache TSS | +0.67 | +0.53 | +0.57 | +0.52 | +0.37 |
| Stufenmodell + Zyklus-Kennwerte | +0.68 | +0.53 | +0.57 | +0.52 | +0.38 |
| Prozess-Regeln allein | +0.50 | +0.45 | +0.38 | +0.13 | +0.08 |
| Prozess-Regeln mit Literatur-Startwerten (ungeeicht) | +0.41 | +0.46 | +0.38 | +0.12 | +0.05 |
| Temperatur-Netz allein | +0.62 | +0.52 | +0.56 | +0.47 | +0.29 |
| Mittel Temperatur-Netz + Stufenmodell + Zyklen | +0.67 | +0.55 | +0.59 | +0.52 | +0.35 |
| App heute (ski6 mit RF) | +0.39 | +0.00 | +0.34 | +0.41 | +0.00 |

## Je Fold

| Fold | Test | stationsnah | Stufenmodell (heute) | Stufenmodell + einfache TSS | Stufenmodell + Zyklus-Kennwerte | Prozess-Regeln allein | Prozess-Regeln mit Literatur-Startwerten (ungeeicht) | Temperatur-Netz allein | Mittel Temperatur-Netz + Stufenmodell + Zyklen | App heute (ski6 mit RF) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| zeit A | 31151 | 4741 | +0.53 | +0.54 | +0.54 | +0.30 | +0.27 | +0.49 | +0.54 | +0.22 |
| zeit B | 33168 | 4804 | +0.51 | +0.53 | +0.53 | +0.32 | +0.29 | +0.49 | +0.53 | +0.23 |
| winter 2020 | 16371 | 2201 | +0.51 | +0.52 | +0.52 | +0.29 | +0.27 | +0.50 | +0.53 | +0.28 |
| winter 2021 | 14593 | 2182 | +0.53 | +0.55 | +0.55 | +0.32 | +0.29 | +0.54 | +0.56 | +0.25 |
| winter 2022 | 12999 | 2176 | +0.49 | +0.51 | +0.51 | +0.31 | +0.27 | +0.48 | +0.52 | +0.26 |
| winter 2023 | 16349 | 2527 | +0.47 | +0.50 | +0.50 | +0.32 | +0.30 | +0.50 | +0.52 | +0.11 |
| winter 2024 | 13109 | 1959 | +0.53 | +0.54 | +0.54 | +0.30 | +0.27 | +0.51 | +0.55 | +0.27 |
| winter 2025 | 6965 | 949 | +0.55 | +0.57 | +0.56 | +0.32 | +0.29 | +0.53 | +0.57 | +0.27 |
| winter 2026 | 1555 | 240 | +0.42 | +0.43 | +0.43 | +0.27 | +0.25 | +0.48 | +0.48 | +0.13 |

## Prozess-Regeln: Literatur-Startwerte und geeichte Werte (nur Training)

| Grösse | Bedeutung | Startwert | geeicht (je Fold) |
|---|---|---:|---|
| theta | Wassergehalt nasser Schnee, typ. 2–6 Vol-% (Colbeck) | 0.03 | A: 0.05, B: 0.05, 2020: 0.05, 2021: 0.05, 2022: 0.05, 2023: 0.05, 2024: 0.05, 2025: 0.05, 2026: 0.05 |
| z_b | Mindestdicke einer tragenden Kruste (Annahme, 3–8 cm) | 0.05 | A: 0.08, B: 0.08, 2020: 0.08, 2021: 0.08, 2022: 0.08, 2023: 0.08, 2024: 0.08, 2025: 0.08, 2026: 0.08 |
| h_nass | Stunden bei 0 °C bis die Oberfläche weich ist | 1 | A: 1, B: 1, 2020: 1, 2021: 1, 2022: 1, 2023: 1, 2024: 1, 2025: 1, 2026: 1 |
| h_grad | Stunden mit > 10 K/m in 72 h (Schwelle kinetisches Wachstum, Akitaya / Colbeck) | 24 | A: 12, B: 48, 2020: 12, 2021: 24, 2022: 24, 2023: 24, 2024: 48, 2025: 48, 2026: 24 |
| n_neu | Neuschnee in 72 h, ab dem die Oberfläche «locker neu» ist | 10.0 | A: 5.0, B: 5.0, 2020: 5.0, 2021: 5.0, 2022: 5.0, 2023: 5.0, 2024: 5.0, 2025: 5.0, 2026: 5.0 |
| t_ges | Tage ohne Neuschnee bis zur gesetzten Oberfläche | 4.0 | A: 4.0, B: 2.0, 2020: 4.0, 2021: 4.0, 2022: 4.0, 2023: 4.0, 2024: 4.0, 2025: 4.0, 2026: 4.0 |

Wärmeleitfähigkeit λ = 0.18 W/(m K) (Sturm et al. 1997, ρ = 350 kg/m³), Schmelzwärme 334 kJ/kg.

## Übertragung Flachfeld -> Hang (Schritt 2)

Geeicht über alle Stunden mit Schnee: Hang nachts um c = +1.25 °C wärmer als das Flachfeld, tagsüber zusätzlich k = 0.03 K pro W/m² absorbierter Mehr-Einstrahlung.

| Hangstation | Exposition | Flachstation | Distanz | Fehler flach übernommen | mit Hang-Übertragung | Median Hang − flach nachts / mittags | Tauen gleich erkannt (flach / Hang) |
|---|---:|---|---:|---:|---:|---:|---:|
| Lumpegna Süd | 180° | Ils Plauns | 11.7 km | 2.5 °C | 2.4 °C | +0.7 / +1.3 °C | 96 % / 91 % |
| Lumpegna Nord | 0° | Ils Plauns | 11.8 km | 2.0 °C | 1.8 °C | +1.0 / +0.7 °C | 90 % / 94 % |
| Costa | 176° | Efra | 3.1 km | 2.2 °C | 1.3 °C | +1.3 / +1.4 °C | 89 % / 95 % |
| Solco | 53° | Fontane | 2.5 km | 1.7 °C | 1.5 °C | +0.8 / +0.1 °C | 92 % / 94 % |

Grosse Restfehler kommen von Tagen mit wenig Schnee am Hang und von Wolken; die Mediane zeigen den systematischen Teil. Exposition der Hangstationen ausser Lumpegna grob aus dem 250-m-Höhenmodell.

Temperatur-Netz: Faltungsnetz (PyTorch), 14 Epochen, 12 Epochen, 12 Epochen; Faltungsnetz (PyTorch), 14 Epochen, 13 Epochen, 17 Epochen; Faltungsnetz (PyTorch), 14 Epochen, 16 Epochen, 13 Epochen

Quelle Messungen: SLF IMIS, CC BY 4.0.

