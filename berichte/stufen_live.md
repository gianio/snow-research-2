# Stufenmodell für die App: nur Live-Merkmale

Nur Kennzahlen (Treffer − Fehlalarm, Mittel der 5 Klassen). Gleiche Ziele und Aufteilungen für alle Varianten.
Ziele: 95352, davon mit IMIS-Station (≤ 40 km, ± 800 m) für die Frost-Tau-Zyklen: 83106.

| Variante | Zeit | Ort + Zeit | Winter |
|---|---:|---:|---:|
| Stufenmodell, alle Merkmale (Referenz) | +0.51 | +0.45 | +0.49 |
| Live-Merkmale | +0.43 | +0.36 | +0.41 |
| Live-Merkmale + Frost-Tau-Zyklen | +0.49 | +0.42 | +0.47 |
| App heute (ski6 mit RF) | +0.22 | +0.22 | +0.21 |

95 %-Intervalle (Zeit A, B; über Testtage gezogen):

- Zeit A: live_zy-voll [-0.03, -0.01]; live_zy-app [+0.26, +0.30]; live_zy-live [+0.06, +0.08]
- Zeit B: live_zy-voll [-0.03, -0.01]; live_zy-app [+0.26, +0.29]; live_zy-live [+0.05, +0.07]

## Je Klasse (Zeit, Mittel A/B)

| | locker (Neuschnee) | locker (kantig) | feucht | tragfähig | brüchig |
|---|---:|---:|---:|---:|---:|
| Stufenmodell, alle Merkmale (Referenz) | +0.65 | +0.52 | +0.54 | +0.51 | +0.34 |
| Live-Merkmale | +0.52 | +0.46 | +0.43 | +0.44 | +0.27 |
| Live-Merkmale + Frost-Tau-Zyklen | +0.61 | +0.51 | +0.53 | +0.48 | +0.33 |
| App heute (ski6 mit RF) | +0.37 | +0.00 | +0.32 | +0.39 | +0.00 |

## Je Winter (ein Winter Test, die anderen Training)

| Winter | Test | Stufenmodell, alle Merkmale (Referenz) | Live-Merkmale | Live-Merkmale + Frost-Tau-Zyklen | App heute (ski6 mit RF) |
|---|---:|---:|---:|---:|---:|
| 2020/21 | 18827 | +0.50 | +0.45 | +0.48 | +0.28 |
| 2021/22 | 17050 | +0.52 | +0.48 | +0.51 | +0.25 |
| 2022/23 | 15143 | +0.48 | +0.43 | +0.48 | +0.22 |
| 2023/24 | 18873 | +0.46 | +0.24 | +0.40 | +0.10 |
| 2024/25 | 15463 | +0.51 | +0.46 | +0.50 | +0.24 |
| 2025/26 | 8009 | +0.53 | +0.47 | +0.52 | +0.26 |
| 2026/27 | 1987 | +0.42 | +0.37 | +0.40 | +0.12 |

## Nachführung mit früheren Meldungen der Umgebung (für die App)

Parameter auf allen Out-of-fold-Werten gewählt: D 5 km, Z 600 m, T 24 h, andere Seite × 0.3, Stärke 4.0. In der App zählen Meldungen der Nutzer mit halbem Gewicht (Quelle App, schema.QUELLEN), bis eine Prüfung mit App-Meldungen anderes zeigt.


Für jedes Ziel zählen frühere Meldungen bis 72 h und 30 km. Die Parameter werden auf der einen Hälfte gewählt und auf der anderen geprüft.

Gewählte Parameter: Test B: D 5 km, Z 600 m, T 24 h, andere Exposition × 0.3, Stärke 4.0; Test A: D 5 km, Z 1200 m, T 24 h, andere Exposition × 0.3, Stärke 4.0

| Test | Ziele | Modell allein | Modell + Meldungen | nur Meldungen (sonst Modell) |
|---|---:|---:|---:|---:|
| B | 38481 | +0.49 | **+0.56** | +0.47 |
| A | 36312 | +0.50 | **+0.56** | +0.47 |

### Nach Anzahl früherer Meldungen im Umkreis von 10 km (24 h)

| Meldungen | Ziele | Modell | mit Meldungen | Gewinn |
|---|---:|---:|---:|---:|
| 0 | 16695 | +0.46 | +0.50 | +0.03 |
| 1–2 | 29771 | +0.49 | +0.57 | +0.08 |
| 3–5 | 21509 | +0.51 | +0.58 | +0.07 |
| 6–14 | 6813 | +0.51 | +0.59 | +0.07 |
| 15+ | 5 | | | |

### Nach Distanz der nächsten früheren Meldung (bis 72 h)

| Distanz | Ziele | Modell | mit Meldungen | Gewinn |
|---|---:|---:|---:|---:|
| 0–1 km | 46032 | +0.51 | +0.60 | +0.09 |
| 1–3 km | 7254 | +0.46 | +0.51 | +0.05 |
| 3–10 km | 13163 | +0.45 | +0.48 | +0.03 |
| 10–30 km | 6934 | +0.47 | +0.48 | +0.01 |
| keine | 0 | | | |

### Nach Alter der jüngsten Meldung im Umkreis von 10 km

| Alter | Ziele | Modell | mit Meldungen | Gewinn |
|---|---:|---:|---:|---:|
| 0–3 h | 19434 | +0.52 | +0.59 | +0.07 |
| 3–12 h | 11890 | +0.46 | +0.51 | +0.04 |
| 12–24 h | 15186 | +0.50 | +0.58 | +0.08 |
| 24–72 h | 19582 | +0.48 | +0.57 | +0.09 |
| keine | 357 | +0.46 | +0.46 | -0.01 |

### Wenn nur ein Teil der Meldungen da wäre (z. B. App mit weniger Meldern)

| Anteil der Meldungen | Modell | mit Meldungen | Gewinn |
|---|---:|---:|---:|
| 5 % | +0.49 | +0.50 | +0.01 |
| 10 % | +0.49 | +0.50 | +0.01 |
| 25 % | +0.49 | +0.52 | +0.03 |
| 50 % | +0.49 | +0.54 | +0.04 |
| 100 % | +0.49 | +0.56 | +0.07 |

Mass: Treffer − Fehlalarm, Mittel über die Klassen. «Gewinn» = mit Meldungen minus Modell allein.


## Modell für die App

Trainiert auf 95352 Zielen (2020: 18827, 2021: 17050, 2022: 15143, 2023: 18873, 2024: 15463, 2025: 8009, 2026: 1987); 68 Merkmale; scikit-learn 1.5.2, als JSON-Bäume exportiert (Gegenprobe gegen scikit-learn: max. Abweichung 2.2e-16).
Merkmale: ge.*, kl.*, kx.*, va.*, zy.*.

