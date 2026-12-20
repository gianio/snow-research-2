# SNOWPACK mit gemessener IMIS-Oberflächentemperatur: Vergleich

Nur Kennzahlen. Gleiche Ziele, gleiche Aufteilungen; einziger Unterschied: die SNOWPACK-Läufe bekommen die IMIS-Oberflächentemperatur (Messwert, auf Höhe und Exposition jedes virtuellen Hangs umgerechnet) als Randbedingung (MEAS_TSS, CHANGE_BC unter −1.3 °C).

Ziele: 14691

| | heute | mit IMIS-TSS | Unterschied | 95 % (Zeit A, B) |
|---|---:|---:|---:|---|
| App-Klasse (ski6 mit RF) | +0.24 | +0.21 | **-0.03** | [-0.00, +0.02], [+0.00, +0.02] |
| reine SNOWPACK-Klassen (ski18) | +0.16 | +0.15 | **-0.00** | [-0.01, +0.01], [-0.01, +0.02] |
| Stufenmodell | +0.46 | +0.47 | **+0.01** | [-0.00, +0.02], [-0.02, +0.00] |

## Je Klasse (Mittel aller Folds)

| | locker (Neuschnee) | locker (kantig) | feucht | tragfähig | brüchig |
|---|---:|---:|---:|---:|---:|
| App-Klasse (ski6 mit RF), heute | +0.43 | +0.01 | +0.42 | +0.31 | +0.04 |
| App-Klasse (ski6 mit RF), imis | +0.41 | +0.01 | +0.35 | +0.19 | +0.11 |
| reine SNOWPACK-Klassen (ski18), heute | +0.33 | +0.00 | +0.19 | +0.24 | +0.02 |
| reine SNOWPACK-Klassen (ski18), imis | +0.35 | -0.00 | +0.18 | +0.15 | +0.07 |
| Stufenmodell, heute | +0.66 | +0.38 | +0.42 | +0.49 | +0.36 |
| Stufenmodell, imis | +0.67 | +0.40 | +0.42 | +0.49 | +0.37 |

## Je Fold

| Fold | Test | App-Klasse (ski6 mit RF) heute / IMIS | reine SNOWPACK-Klassen (ski18) heute / IMIS | Stufenmodell heute / IMIS |
|---|---:|---:|---:|---:|
| zeit A | 5579 | +0.22 / +0.23 | +0.16 / +0.16 | +0.51 / +0.52 |
| zeit B | 5954 | +0.24 / +0.25 | +0.16 / +0.17 | +0.48 / +0.47 |
| winter 2024 | 10630 | +0.23 / +0.10 | +0.11 / +0.09 | +0.39 / +0.40 |
| winter 2025 | 4061 | +0.27 / +0.27 | +0.20 / +0.19 | +0.47 / +0.48 |
