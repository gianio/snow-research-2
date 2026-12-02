# Oberflächen-Korrektur für die App (Random Forest, kalibriert)

## Härte raw (wie die App heute)

3713 Profile; Winter: 2022/23 841, 2023/24 978, 2024/25 928, 2025/26 966

| Testwinter | n | App-Label: Treffer / balanc. | Random Forest kalibriert: Treffer / balanc. | Brier |
|---|---|---|---|---|
| 2022/23 | 841 | 0.377 / 0.226 | 0.424 / 0.312 | 0.695 |
| 2023/24 | 978 | 0.511 / 0.268 | 0.530 / 0.359 | 0.634 |
| 2024/25 | 928 | 0.438 / 0.381 | 0.478 / 0.353 | 0.657 |
| 2025/26 | 966 | 0.466 / 0.292 | 0.535 / 0.369 | 0.608 |
| **alle** | 3713 | 0.451 / 0.287 | 0.494 / 0.359 | 0.647 |

**App-Label heute** (Zeilen beobachtet, % je Zeile, alle Testwinter)

| beob. \\ vorhergesagt | powder | crust | wet | hard | faceted | thin | none | n |
|---|---|---|---|---|---|---|---|---|
| powder | 95 | 2 | 0 | 0 | 0 | 2 | 0 | 1434 |
| crust | 66 | 25 | 5 | 0 | 0 | 2 | 1 | 728 |
| wet | 35 | 25 | 30 | 0 | 0 | 3 | 6 | 202 |
| hard | 88 | 8 | 1 | 0 | 0 | 1 | 0 | 745 |
| faceted | 95 | 3 | 1 | 0 | 0 | 1 | 0 | 423 |
| thin | 33 | 21 | 7 | 0 | 0 | 34 | 6 | 175 |
| none | 67 | 0 | 0 | 0 | 0 | 17 | 17 | 6 |

**Random Forest kalibriert** (Zeilen beobachtet, % je Zeile, alle Testwinter)

| beob. \\ vorhergesagt | powder | crust | wet | hard | faceted | thin | none | n |
|---|---|---|---|---|---|---|---|---|
| powder | 82 | 8 | 1 | 4 | 2 | 3 | 0 | 1434 |
| crust | 31 | 43 | 9 | 6 | 5 | 6 | 0 | 728 |
| wet | 23 | 23 | 43 | 1 | 1 | 8 | 0 | 202 |
| hard | 53 | 23 | 2 | 13 | 5 | 4 | 0 | 745 |
| faceted | 51 | 21 | 1 | 9 | 14 | 3 | 0 | 423 |
| thin | 15 | 17 | 10 | 0 | 2 | 55 | 0 | 175 |
| none | 67 | 0 | 17 | 0 | 0 | 17 | 0 | 6 |

**Zuverlässigkeit** der angezeigten Wahrscheinlichkeit der wahrscheinlichsten Klasse

| angezeigt | n roh | roh: richtig | n kalibriert | kalibriert: richtig |
|---|---|---|---|---|
| 0.0–0.3 | 658 | 0.29 | 163 | 0.27 |
| 0.3–0.4 | 1424 | 0.42 | 935 | 0.34 |
| 0.4–0.5 | 839 | 0.52 | 852 | 0.44 |
| 0.5–0.6 | 436 | 0.59 | 818 | 0.57 |
| 0.6–0.7 | 266 | 0.70 | 583 | 0.63 |
| 0.7–0.8 | 84 | 0.70 | 302 | 0.76 |
| 0.8–1.0 | 6 | 0.50 | 60 | 0.60 |

**Export** `surface_rf_raw.json.gz`: 1.0 MB, sha256 cc1d828e5e1864c8…; reines Python vs. scikit-learn: grösste Abweichung 7.64e-07, gleiche Klasse 100.00 %

## Härte fixed (mit |Härte| (App korrigiert))

3713 Profile; Winter: 2022/23 841, 2023/24 978, 2024/25 928, 2025/26 966

| Testwinter | n | App-Label: Treffer / balanc. | Random Forest kalibriert: Treffer / balanc. | Brier |
|---|---|---|---|---|
| 2022/23 | 841 | 0.377 / 0.226 | 0.427 / 0.319 | 0.692 |
| 2023/24 | 978 | 0.510 / 0.267 | 0.528 / 0.353 | 0.637 |
| 2024/25 | 928 | 0.436 / 0.380 | 0.477 / 0.345 | 0.658 |
| 2025/26 | 966 | 0.466 / 0.292 | 0.540 / 0.372 | 0.607 |
| **alle** | 3713 | 0.450 / 0.287 | 0.496 / 0.357 | 0.647 |

**App-Label heute** (Zeilen beobachtet, % je Zeile, alle Testwinter)

| beob. \\ vorhergesagt | powder | crust | wet | hard | faceted | thin | none | n |
|---|---|---|---|---|---|---|---|---|
| powder | 95 | 2 | 0 | 0 | 0 | 2 | 0 | 1434 |
| crust | 66 | 25 | 5 | 0 | 0 | 2 | 1 | 728 |
| wet | 35 | 25 | 30 | 0 | 0 | 3 | 6 | 202 |
| hard | 88 | 9 | 1 | 0 | 0 | 1 | 0 | 745 |
| faceted | 95 | 3 | 1 | 0 | 0 | 1 | 0 | 423 |
| thin | 33 | 21 | 7 | 0 | 0 | 34 | 6 | 175 |
| none | 67 | 0 | 0 | 0 | 0 | 17 | 17 | 6 |

**Random Forest kalibriert** (Zeilen beobachtet, % je Zeile, alle Testwinter)

| beob. \\ vorhergesagt | powder | crust | wet | hard | faceted | thin | none | n |
|---|---|---|---|---|---|---|---|---|
| powder | 83 | 8 | 1 | 3 | 2 | 3 | 0 | 1434 |
| crust | 32 | 43 | 8 | 7 | 4 | 6 | 0 | 728 |
| wet | 24 | 23 | 41 | 2 | 1 | 9 | 0 | 202 |
| hard | 53 | 22 | 3 | 13 | 5 | 4 | 0 | 745 |
| faceted | 51 | 21 | 1 | 10 | 13 | 4 | 0 | 423 |
| thin | 15 | 15 | 10 | 0 | 3 | 57 | 0 | 175 |
| none | 67 | 0 | 0 | 0 | 0 | 33 | 0 | 6 |

**Zuverlässigkeit** der angezeigten Wahrscheinlichkeit der wahrscheinlichsten Klasse

| angezeigt | n roh | roh: richtig | n kalibriert | kalibriert: richtig |
|---|---|---|---|---|
| 0.0–0.3 | 683 | 0.30 | 213 | 0.28 |
| 0.3–0.4 | 1424 | 0.43 | 935 | 0.33 |
| 0.4–0.5 | 809 | 0.51 | 828 | 0.46 |
| 0.5–0.6 | 435 | 0.60 | 778 | 0.57 |
| 0.6–0.7 | 280 | 0.70 | 597 | 0.64 |
| 0.7–0.8 | 75 | 0.71 | 315 | 0.74 |
| 0.8–1.0 | 7 | 0.43 | 47 | 0.62 |

**Export** `surface_rf_fixed.json.gz`: 1.0 MB, sha256 e6715df5df2fb38a…; reines Python vs. scikit-learn: grösste Abweichung 7.38e-07, gleiche Klasse 100.00 %

## Pulver-Schwellen der App nachjustieren (ohne ML)

Heute: POWDER_DD_MIN = 0.01, POWDER_DENSITY_MAX = 200. Gitter: dd [0.01, 0.1, 0.2, 0.3, 0.5, 0.7], Dichte [150.0, 175.0, 200.0]. Je Testwinter die Schwellen mit der besten balanc. Trefferquote auf den übrigen Wintern.

| Testwinter | gewählt (dd, Dichte) | heute: Treffer / balanc. | gewählt: Treffer / balanc. |
|---|---|---|---|
| 2022/23 | 0.01, 200 | 0.377 / 0.226 | 0.377 / 0.226 |
| 2023/24 | 0.01, 200 | 0.511 / 0.268 | 0.511 / 0.268 |
| 2024/25 | 0.7, 175 | 0.438 / 0.381 | 0.435 / 0.379 |
| 2025/26 | 0.01, 200 | 0.466 / 0.292 | 0.466 / 0.292 |
| **alle** | | 0.451 / 0.287 | 0.450 / 0.287 |

Auf allen vier Wintern beste Schwellen: dd 0.01, Dichte 200

**App-Label mit diesen Schwellen** (Zeilen beobachtet, % je Zeile; Schwellen auf denselben Daten gewählt, leicht optimistisch)

| beob. \\ vorhergesagt | powder | crust | wet | hard | faceted | thin | none | n |
|---|---|---|---|---|---|---|---|---|
| powder | 95 | 2 | 0 | 0 | 0 | 2 | 0 | 1434 |
| crust | 66 | 25 | 5 | 0 | 0 | 2 | 1 | 728 |
| wet | 35 | 25 | 30 | 0 | 0 | 3 | 6 | 202 |
| hard | 88 | 8 | 1 | 0 | 0 | 1 | 0 | 745 |
| faceted | 95 | 3 | 1 | 0 | 0 | 1 | 0 | 423 |
| thin | 33 | 21 | 7 | 0 | 0 | 34 | 6 | 175 |
| none | 67 | 0 | 0 | 0 | 0 | 17 | 17 | 6 |

