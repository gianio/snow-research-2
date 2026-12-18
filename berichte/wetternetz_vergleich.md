# Wetter-Netz gegen Physik (SF, ganze Schweiz)

Nur Kennzahlen. Gleiche Ziele für alle Lerner (Ziele mit Wetter-Zeitreihe und allen Karten). Wetter: ERA5 über das Open-Meteo-Archiv, festes 20-km-Raster, Temperatur auf die Höhe des Ziels umgerechnet. Netz: Faltungsnetz (PyTorch), 15 Epochen, 16 Epochen, 18 Epochen.

- Ziele: 94984; Winter: 2020/21: 18827, 2021/22: 17050, 2022/23: 15143, 2023/24: 18873, 2024/25: 15462, 2025/26: 8009, 2026/27: 1620
- Mass: Treffer − Fehlalarm (Mittel über die Klassen); Klammer: 95 %-Intervall des Unterschieds zum Stufenmodell (Bootstrap über Testtage).

| Lerner | Zeit (Mittel) | Winter (Mittel) | Winter: schlechtester | Unterschied zum Stufenmodell (Zeit A, B) |
|---|---:|---:|---:|---:|
| Wetter-Netz (rohe Zeitreihen) | +0.47 | +0.47 | +0.44 | [-0.06, -0.04], [-0.05, -0.03] |
| Gradient Boosting auf Wetter | +0.48 | +0.47 | +0.42 | [-0.04, -0.02], [-0.05, -0.03] |
| Stufenmodell (Physik) | +0.51 | +0.49 | +0.45 | – |
| Stufenmodell + Wetter | +0.51 | +0.50 | +0.45 | [-0.00, +0.01], [-0.01, +0.01] |
| Mittel Wetter-Netz + Stufenmodell | +0.52 | +0.51 | +0.45 | [+0.01, +0.02], [+0.00, +0.01] |
| App heute (ski6 mit RF) | +0.22 | +0.21 | +0.10 | [-0.32, -0.28], [-0.31, -0.28] |

## Je Fold

| Fold | Test | Wetter-Netz (rohe Zeitreihen) | Gradient Boosting auf Wetter | Stufenmodell (Physik) | Stufenmodell + Wetter | Mittel Wetter-Netz + Stufenmodell | App heute (ski6 mit RF) |
|---|---:|---:|---:|---:|---:|---:|---:|
| zeit A | 35944 | +0.47 | +0.49 | +0.52 | +0.52 | +0.53 | +0.22 |
| zeit B | 38481 | +0.46 | +0.47 | +0.51 | +0.51 | +0.52 | +0.22 |
| winter 2020 | 18827 | +0.47 | +0.48 | +0.50 | +0.51 | +0.50 | +0.28 |
| winter 2021 | 17050 | +0.50 | +0.50 | +0.52 | +0.53 | +0.54 | +0.25 |
| winter 2022 | 15143 | +0.45 | +0.47 | +0.49 | +0.50 | +0.50 | +0.22 |
| winter 2023 | 18873 | +0.44 | +0.46 | +0.46 | +0.48 | +0.49 | +0.10 |
| winter 2024 | 15462 | +0.48 | +0.48 | +0.52 | +0.52 | +0.53 | +0.24 |
| winter 2025 | 8009 | +0.49 | +0.49 | +0.53 | +0.54 | +0.54 | +0.26 |
| winter 2026 | 1620 | +0.44 | +0.42 | +0.45 | +0.45 | +0.45 | +0.12 |

## Je Klasse (Zeit-Folds, Mittel)

| Lerner | locker (Neuschnee) | locker (kantig) | feucht | tragfähig | brüchig |
|---|---:|---:|---:|---:|---:|
| Wetter-Netz (rohe Zeitreihen) | +0.59 | +0.54 | +0.50 | +0.44 | +0.27 |
| Gradient Boosting auf Wetter | +0.61 | +0.50 | +0.51 | +0.45 | +0.32 |
| Stufenmodell (Physik) | +0.65 | +0.52 | +0.54 | +0.51 | +0.34 |
| Stufenmodell + Wetter | +0.66 | +0.51 | +0.55 | +0.50 | +0.35 |
| Mittel Wetter-Netz + Stufenmodell | +0.65 | +0.57 | +0.56 | +0.50 | +0.33 |
| App heute (ski6 mit RF) | +0.37 | +0.00 | +0.32 | +0.39 | +0.00 |

Rechenzeit: 45 min.

