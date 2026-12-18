# Stufenmodell: Abdeckung, Forcing-Test, Einsichten

Nur zusammengefasste Zahlen. Vorhersagen out of fold (Zeit-Aufteilung, 2-Wochen-Blöcke).

## Modellvergleich Stufe 2: Gradient Boosting, neuronales Netz und andere

Gleiche Merkmale und Aufteilungen; Einstellungen nur auf dem Training des Folds gewählt. Mass: Treffer − Fehlalarm (Mittel über die Klassen).

| Lerner | Zeit (Mittel) | Winter (Mittel) | Winter: schlechtester | Unterschied zu Gradient Boosting (Zeit, 95 %) |
|---|---:|---:|---:|---:|
| Gradient Boosting (Stufenmodell) | +0.51 | +0.49 | +0.43 | – |
| Logistische Regression | +0.46 | +0.42 | +0.36 | [-0.06, -0.04], [-0.07, -0.05] |
| Random Forest | +0.48 | +0.45 | +0.39 | [-0.04, -0.02], [-0.05, -0.03] |
| Neuronales Netz (MLP) | +0.46 | +0.43 | +0.37 | [-0.06, -0.04], [-0.06, -0.04] |
| Mittel Gradient Boosting + Netz | +0.50 | +0.47 | +0.42 | [-0.01, -0.00], [-0.02, -0.01] |

### Je Fold

| Fold | Test | gbm | logreg | rf | mlp | gbm+mlp |
|---|---:|---:|---:|---:|---:|---:|
| zeit A | 36312 | +0.52 | +0.47 | +0.49 | +0.47 | +0.51 |
| zeit B | 38481 | +0.51 | +0.45 | +0.47 | +0.46 | +0.50 |
| winter 2020 | 14750 | +0.49 | +0.44 | +0.45 | +0.43 | +0.47 |
| winter 2021 | 13196 | +0.51 | +0.48 | +0.50 | +0.49 | +0.52 |
| winter 2022 | 11864 | +0.47 | +0.41 | +0.43 | +0.42 | +0.46 |
| winter 2023 | 14938 | +0.46 | +0.37 | +0.39 | +0.37 | +0.44 |
| winter 2024 | 12125 | +0.51 | +0.45 | +0.48 | +0.46 | +0.50 |
| winter 2025 | 6381 | +0.52 | +0.45 | +0.49 | +0.46 | +0.51 |
| winter 2026 | 1539 | +0.43 | +0.36 | +0.39 | +0.38 | +0.42 |

### Je Klasse (Zeit-Folds, Mittel)

| Lerner | locker (Neuschnee) | locker (kantig) | feucht | tragfähig | brüchig |
|---|---:|---:|---:|---:|---:|
| Gradient Boosting (Stufenmodell) | +0.65 | +0.52 | +0.54 | +0.51 | +0.34 |
| Logistische Regression | +0.59 | +0.47 | +0.50 | +0.49 | +0.25 |
| Random Forest | +0.65 | +0.42 | +0.49 | +0.50 | +0.33 |
| Neuronales Netz (MLP) | +0.63 | +0.42 | +0.48 | +0.48 | +0.31 |
| Mittel Gradient Boosting + Netz | +0.65 | +0.49 | +0.52 | +0.51 | +0.34 |

Gewählte Einstellungen: zeit A: Netz Schichten (128, 64), alpha 0.0001, 3 Startwerte, LogReg C=0.1; zeit B: Netz Schichten (256, 128, 64), alpha 0.001, 3 Startwerte, LogReg C=0.1; winter 2020: Netz Schichten (256, 128), alpha 0.001, 3 Startwerte, LogReg C=0.1; winter 2021: Netz Schichten (128, 64), alpha 0.0001, 3 Startwerte, LogReg C=1.0; winter 2022: Netz Schichten (256, 128), alpha 0.001, 3 Startwerte, LogReg C=0.1; winter 2023: Netz Schichten (256, 128, 64), alpha 0.001, 3 Startwerte, LogReg C=0.1; winter 2024: Netz Schichten (128, 64), alpha 0.0001, 3 Startwerte, LogReg C=0.1; winter 2025: Netz Schichten (128, 64), alpha 0.0001, 3 Startwerte, LogReg C=0.1; winter 2026: Netz Schichten (128, 64), alpha 0.0001, 3 Startwerte, LogReg C=0.1

Rechenzeit: 63 min.

