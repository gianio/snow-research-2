# Oberflächen-Korrektur für die App (Random Forest, kalibriert)

## Härte raw (wie die App heute)

3713 Profile; Winter: 2022/23 841, 2023/24 978, 2024/25 928, 2025/26 966

| Testwinter | n | App-Label: Treffer / balanc. | Random Forest kalibriert: Treffer / balanc. | Brier |
|---|---|---|---|---|
| 2022/23 | 841 | 0.392 / 0.261 | 0.449 / 0.352 | 0.679 |
| 2023/24 | 978 | 0.524 / 0.290 | 0.539 / 0.372 | 0.630 |
| 2024/25 | 928 | 0.457 / 0.396 | 0.478 / 0.332 | 0.655 |
| 2025/26 | 966 | 0.480 / 0.308 | 0.555 / 0.401 | 0.600 |
| **alle** | 3713 | 0.466 / 0.312 | 0.508 / 0.378 | 0.640 |

**App-Label heute** (Zeilen beobachtet, % je Zeile, alle Testwinter)

| beob. \\ vorhergesagt | powder | crust | wet | hard | faceted | thin | none | n |
|---|---|---|---|---|---|---|---|---|
| powder | 95 | 2 | 1 | 0 | 0 | 2 | 0 | 1434 |
| crust | 60 | 30 | 5 | 0 | 0 | 3 | 2 | 728 |
| wet | 32 | 22 | 36 | 0 | 0 | 2 | 8 | 202 |
| hard | 87 | 9 | 2 | 0 | 0 | 2 | 0 | 745 |
| faceted | 94 | 4 | 1 | 0 | 0 | 1 | 0 | 423 |
| thin | 25 | 18 | 7 | 0 | 0 | 41 | 10 | 175 |
| none | 67 | 0 | 0 | 0 | 0 | 17 | 17 | 6 |

**Random Forest kalibriert** (Zeilen beobachtet, % je Zeile, alle Testwinter)

| beob. \\ vorhergesagt | powder | crust | wet | hard | faceted | thin | none | n |
|---|---|---|---|---|---|---|---|---|
| powder | 83 | 6 | 1 | 4 | 2 | 3 | 0 | 1434 |
| crust | 31 | 44 | 7 | 7 | 5 | 6 | 0 | 728 |
| wet | 22 | 19 | 44 | 2 | 2 | 11 | 0 | 202 |
| hard | 54 | 21 | 2 | 14 | 6 | 4 | 0 | 745 |
| faceted | 52 | 17 | 1 | 9 | 17 | 4 | 0 | 423 |
| thin | 14 | 15 | 5 | 1 | 3 | 62 | 0 | 175 |
| none | 67 | 0 | 0 | 0 | 0 | 33 | 0 | 6 |

**Zuverlässigkeit** der angezeigten Wahrscheinlichkeit der wahrscheinlichsten Klasse

| angezeigt | n roh | roh: richtig | n kalibriert | kalibriert: richtig |
|---|---|---|---|---|
| 0.0–0.3 | 595 | 0.29 | 192 | 0.26 |
| 0.3–0.4 | 1383 | 0.41 | 945 | 0.35 |
| 0.4–0.5 | 848 | 0.53 | 747 | 0.48 |
| 0.5–0.6 | 502 | 0.65 | 769 | 0.55 |
| 0.6–0.7 | 264 | 0.72 | 671 | 0.65 |
| 0.7–0.8 | 104 | 0.66 | 309 | 0.73 |
| 0.8–1.0 | 17 | 0.65 | 80 | 0.72 |

**Export** `surface_rf_raw.json.gz`: 1.0 MB, sha256 e66048a13b983cef…; reines Python vs. scikit-learn: grösste Abweichung 8.09e-07, gleiche Klasse 100.00 %

## Härte fixed (mit |Härte| (App korrigiert))

3713 Profile; Winter: 2022/23 841, 2023/24 978, 2024/25 928, 2025/26 966

| Testwinter | n | App-Label: Treffer / balanc. | Random Forest kalibriert: Treffer / balanc. | Brier |
|---|---|---|---|---|
| 2022/23 | 841 | 0.394 / 0.262 | 0.455 / 0.356 | 0.676 |
| 2023/24 | 978 | 0.524 / 0.290 | 0.542 / 0.370 | 0.626 |
| 2024/25 | 928 | 0.457 / 0.396 | 0.472 / 0.322 | 0.654 |
| 2025/26 | 966 | 0.481 / 0.309 | 0.562 / 0.421 | 0.598 |
| **alle** | 3713 | 0.466 / 0.312 | 0.510 / 0.380 | 0.637 |

**App-Label heute** (Zeilen beobachtet, % je Zeile, alle Testwinter)

| beob. \\ vorhergesagt | powder | crust | wet | hard | faceted | thin | none | n |
|---|---|---|---|---|---|---|---|---|
| powder | 95 | 3 | 1 | 0 | 0 | 2 | 0 | 1434 |
| crust | 60 | 30 | 5 | 0 | 0 | 3 | 2 | 728 |
| wet | 32 | 22 | 36 | 0 | 0 | 2 | 8 | 202 |
| hard | 87 | 9 | 2 | 0 | 0 | 2 | 0 | 745 |
| faceted | 93 | 4 | 1 | 0 | 0 | 1 | 0 | 423 |
| thin | 25 | 18 | 7 | 0 | 0 | 41 | 10 | 175 |
| none | 67 | 0 | 0 | 0 | 0 | 17 | 17 | 6 |

**Random Forest kalibriert** (Zeilen beobachtet, % je Zeile, alle Testwinter)

| beob. \\ vorhergesagt | powder | crust | wet | hard | faceted | thin | none | n |
|---|---|---|---|---|---|---|---|---|
| powder | 83 | 6 | 1 | 5 | 2 | 3 | 0 | 1434 |
| crust | 30 | 45 | 7 | 7 | 5 | 7 | 0 | 728 |
| wet | 21 | 21 | 43 | 1 | 2 | 11 | 0 | 202 |
| hard | 53 | 19 | 2 | 15 | 7 | 4 | 0 | 745 |
| faceted | 52 | 18 | 1 | 9 | 17 | 3 | 0 | 423 |
| thin | 16 | 11 | 5 | 1 | 2 | 65 | 0 | 175 |
| none | 67 | 0 | 0 | 0 | 0 | 33 | 0 | 6 |

**Zuverlässigkeit** der angezeigten Wahrscheinlichkeit der wahrscheinlichsten Klasse

| angezeigt | n roh | roh: richtig | n kalibriert | kalibriert: richtig |
|---|---|---|---|---|
| 0.0–0.3 | 596 | 0.34 | 215 | 0.29 |
| 0.3–0.4 | 1380 | 0.41 | 863 | 0.34 |
| 0.4–0.5 | 849 | 0.52 | 795 | 0.48 |
| 0.5–0.6 | 504 | 0.65 | 772 | 0.55 |
| 0.6–0.7 | 259 | 0.71 | 693 | 0.65 |
| 0.7–0.8 | 103 | 0.64 | 304 | 0.75 |
| 0.8–1.0 | 22 | 0.68 | 71 | 0.68 |

**Export** `surface_rf_fixed.json.gz`: 1.0 MB, sha256 ea50f30b2eda26e3…; reines Python vs. scikit-learn: grösste Abweichung 8.04e-07, gleiche Klasse 100.00 %

## Pulver-Schwellen der App nachjustieren (ohne ML)

Heute: POWDER_DD_MIN = 0.01, POWDER_DENSITY_MAX = 200. Gitter: dd [0.01, 0.1, 0.2, 0.3, 0.5, 0.7], Dichte [150.0, 175.0, 200.0]. Je Testwinter die Schwellen mit der besten balanc. Trefferquote auf den übrigen Wintern.

| Testwinter | gewählt (dd, Dichte) | heute: Treffer / balanc. | gewählt: Treffer / balanc. |
|---|---|---|---|
| 2022/23 | 0.2, 150 | 0.392 / 0.261 | 0.396 / 0.263 |
| 2023/24 | 0.01, 150 | 0.524 / 0.290 | 0.528 / 0.292 |
| 2024/25 | 0.2, 150 | 0.457 / 0.396 | 0.454 / 0.393 |
| 2025/26 | 0.5, 150 | 0.480 / 0.308 | 0.477 / 0.311 |
| **alle** | | 0.466 / 0.312 | 0.466 / 0.313 |

Auf allen vier Wintern beste Schwellen: dd 0.2, Dichte 150

**App-Label mit diesen Schwellen** (Zeilen beobachtet, % je Zeile; Schwellen auf denselben Daten gewählt, leicht optimistisch)

| beob. \\ vorhergesagt | powder | crust | wet | hard | faceted | thin | none | n |
|---|---|---|---|---|---|---|---|---|
| powder | 95 | 2 | 1 | 0 | 0 | 2 | 0 | 1434 |
| crust | 61 | 29 | 5 | 1 | 0 | 3 | 2 | 728 |
| wet | 33 | 20 | 36 | 0 | 0 | 2 | 8 | 202 |
| hard | 86 | 8 | 2 | 1 | 0 | 2 | 0 | 745 |
| faceted | 93 | 3 | 1 | 1 | 0 | 1 | 0 | 423 |
| thin | 27 | 16 | 7 | 0 | 0 | 41 | 10 | 175 |
| none | 67 | 0 | 0 | 0 | 0 | 17 | 17 | 6 |

