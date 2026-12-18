# Stufenmodell: Abdeckung, Forcing-Test, Einsichten

Nur zusammengefasste Zahlen. Vorhersagen out of fold (Zeit-Aufteilung, 2-Wochen-Blöcke).

## Forcing-Test: wie viel bringen Meldungen von heute?

Für jedes Ziel zählen die Meldungen **davor** (bis 72 h, bis 30 km; nicht die eigene, nicht dieselbe 50-m-Zelle). Die Parameter werden auf der einen Hälfte gewählt und auf der anderen geprüft.

Gewählte Parameter: Test B: D 5 km, Z 600 m, T 24 h, andere Exposition × 0.3, Stärke 4.0; Test A: D 5 km, Z 1200 m, T 24 h, andere Exposition × 0.3, Stärke 4.0

| Test | Ziele | Modell allein | Modell + Meldungen | nur Meldungen (sonst Modell) |
|---|---:|---:|---:|---:|
| B | 38481 | +0.51 | **+0.53** | +0.39 |
| A | 36312 | +0.52 | **+0.54** | +0.40 |

### Nach Anzahl früherer Meldungen im Umkreis von 10 km (24 h)

| Meldungen | Ziele | Modell | mit Meldungen | Gewinn |
|---|---:|---:|---:|---:|
| 0 | 27360 | +0.50 | +0.51 | +0.01 |
| 1–2 | 26227 | +0.51 | +0.54 | +0.03 |
| 3–5 | 16186 | +0.52 | +0.55 | +0.03 |
| 6–14 | 5016 | +0.52 | +0.57 | +0.05 |
| 15+ | 4 | | | |

### Nach Distanz der nächsten früheren Meldung (bis 72 h)

| Distanz | Ziele | Modell | mit Meldungen | Gewinn |
|---|---:|---:|---:|---:|
| 0–1 km | 14268 | +0.51 | +0.57 | +0.06 |
| 1–3 km | 11769 | +0.50 | +0.54 | +0.04 |
| 3–10 km | 30863 | +0.52 | +0.53 | +0.01 |
| 10–30 km | 15785 | +0.52 | +0.52 | +0.01 |
| keine | 0 | | | |

### Nach Alter der jüngsten Meldung im Umkreis von 10 km

| Alter | Ziele | Modell | mit Meldungen | Gewinn |
|---|---:|---:|---:|---:|
| 0–3 h | 19414 | +0.54 | +0.57 | +0.04 |
| 3–12 h | 11850 | +0.46 | +0.49 | +0.03 |
| 12–24 h | 12709 | +0.53 | +0.55 | +0.03 |
| 24–72 h | 12498 | +0.48 | +0.52 | +0.03 |
| keine | 429 | +0.44 | +0.46 | +0.02 |

### Wenn nur ein Teil der Meldungen da wäre (z. B. App mit weniger Meldern)

| Anteil der Meldungen | Modell | mit Meldungen | Gewinn |
|---|---:|---:|---:|
| 5 % | +0.51 | +0.51 | +0.00 |
| 10 % | +0.51 | +0.52 | +0.00 |
| 25 % | +0.51 | +0.52 | +0.01 |
| 50 % | +0.51 | +0.53 | +0.02 |
| 100 % | +0.51 | +0.54 | +0.02 |

Mass: Treffer − Fehlalarm, Mittel über die Klassen. «Gewinn» = mit Meldungen minus Modell allein.

