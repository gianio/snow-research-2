# SNOWPACK mit gemessener IMIS-Oberflächentemperatur: Vergleich

Nur Kennzahlen. Gleiche Ziele, gleiche Aufteilungen; einziger Unterschied: die SNOWPACK-Läufe bekommen die IMIS-Oberflächentemperatur (Messwert, auf Höhe und Exposition jedes virtuellen Hangs umgerechnet) als Randbedingung (MEAS_TSS, CHANGE_BC unter −1.3 °C).

Ziele: 23136

| | heute | mit IMIS-TSS | Unterschied | 95 % (Zeit A, B) |
|---|---:|---:|---:|---|
| App-Klasse (ski6 mit RF) | +0.22 | +0.23 | **+0.01** | [-0.00, +0.02], [-0.00, +0.02] |
| reine SNOWPACK-Klassen (ski18) | +0.16 | +0.17 | **+0.00** | [-0.01, +0.01], [-0.00, +0.02] |
| Stufenmodell | +0.48 | +0.48 | **+0.00** | [-0.00, +0.02], [-0.00, +0.02] |

## Je Klasse (Mittel aller Folds)

| | locker (Neuschnee) | locker (kantig) | feucht | tragfähig | brüchig |
|---|---:|---:|---:|---:|---:|
| App-Klasse (ski6 mit RF), heute | +0.46 | +0.00 | +0.38 | +0.19 | +0.09 |
| App-Klasse (ski6 mit RF), imis | +0.47 | +0.01 | +0.41 | +0.17 | +0.11 |
| reine SNOWPACK-Klassen (ski18), heute | +0.35 | +0.00 | +0.24 | +0.15 | +0.06 |
| reine SNOWPACK-Klassen (ski18), imis | +0.37 | -0.00 | +0.25 | +0.14 | +0.07 |
| Stufenmodell, heute | +0.68 | +0.41 | +0.46 | +0.48 | +0.37 |
| Stufenmodell, imis | +0.68 | +0.41 | +0.47 | +0.48 | +0.38 |

## Je Fold

| Fold | Test | App-Klasse (ski6 mit RF) heute / IMIS | reine SNOWPACK-Klassen (ski18) heute / IMIS | Stufenmodell heute / IMIS |
|---|---:|---:|---:|---:|
| zeit A | 8952 | +0.22 / +0.23 | +0.15 / +0.15 | +0.50 / +0.51 |
| zeit B | 9297 | +0.22 / +0.23 | +0.16 / +0.17 | +0.48 / +0.48 |
| winter 2024 | 15276 | +0.20 / +0.21 | +0.13 / +0.14 | +0.44 / +0.44 |
| winter 2025 | 7860 | +0.26 / +0.26 | +0.20 / +0.19 | +0.50 / +0.50 |
