# Forcing-Test: drei Varianten

Nur Kennzahlen. Gleiche Out-of-fold-Vorhersagen (Zeit-Blöcke) für alle Varianten; Parameter je Variante auf der einen Hälfte gewählt, auf der anderen geprüft.

| Variante | welche Meldungen zählen | Modell allein | Modell + Meldungen | Gewinn | nur Meldungen | Ziele mit Meldung ≤ 10 km / 24 h |
|---|---|---:|---:|---:|---:|---:|
| ohne_ort | frühere Meldungen (auch gleicher Tag), nicht dieselbe 50-m-Zelle | +0.51 | **+0.54** | +0.02 | +0.40 | 63 % |
| mit_ort | frühere Meldungen, auch dieselbe 50-m-Zelle (nur echt früher, nie die eigene Meldung) | +0.51 | **+0.57** | +0.05 | +0.47 | 78 % |
| vortage | nur Meldungen der Vortage, auch dieselbe Zelle (wie Phase 2) | +0.51 | **+0.56** | +0.05 | +0.44 | 59 % |

## Forcing-Test, Variante «ohne_ort»: frühere Meldungen (auch gleicher Tag), nicht dieselbe 50-m-Zelle

Für jedes Ziel zählen frühere Meldungen bis 72 h und 30 km. Die Parameter werden auf der einen Hälfte gewählt und auf der anderen geprüft.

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

## Forcing-Test, Variante «mit_ort»: frühere Meldungen, auch dieselbe 50-m-Zelle (nur echt früher, nie die eigene Meldung)

Für jedes Ziel zählen frühere Meldungen bis 72 h und 30 km. Die Parameter werden auf der einen Hälfte gewählt und auf der anderen geprüft.

Gewählte Parameter: Test B: D 5 km, Z 300 m, T 24 h, andere Exposition × 0.3, Stärke 4.0; Test A: D 5 km, Z 600 m, T 24 h, andere Exposition × 0.3, Stärke 4.0

| Test | Ziele | Modell allein | Modell + Meldungen | nur Meldungen (sonst Modell) |
|---|---:|---:|---:|---:|
| B | 38481 | +0.51 | **+0.56** | +0.47 |
| A | 36312 | +0.52 | **+0.57** | +0.47 |

### Nach Anzahl früherer Meldungen im Umkreis von 10 km (24 h)

| Meldungen | Ziele | Modell | mit Meldungen | Gewinn |
|---|---:|---:|---:|---:|
| 0 | 16695 | +0.49 | +0.51 | +0.02 |
| 1–2 | 29771 | +0.51 | +0.57 | +0.07 |
| 3–5 | 21509 | +0.53 | +0.59 | +0.06 |
| 6–14 | 6813 | +0.54 | +0.60 | +0.06 |
| 15+ | 5 | | | |

### Nach Distanz der nächsten früheren Meldung (bis 72 h)

| Distanz | Ziele | Modell | mit Meldungen | Gewinn |
|---|---:|---:|---:|---:|
| 0–1 km | 46032 | +0.54 | +0.61 | +0.07 |
| 1–3 km | 7254 | +0.46 | +0.50 | +0.05 |
| 3–10 km | 13163 | +0.46 | +0.49 | +0.02 |
| 10–30 km | 6934 | +0.49 | +0.49 | +0.00 |
| keine | 0 | | | |

### Nach Alter der jüngsten Meldung im Umkreis von 10 km

| Alter | Ziele | Modell | mit Meldungen | Gewinn |
|---|---:|---:|---:|---:|
| 0–3 h | 19434 | +0.54 | +0.60 | +0.06 |
| 3–12 h | 11890 | +0.46 | +0.50 | +0.04 |
| 12–24 h | 15186 | +0.53 | +0.59 | +0.06 |
| 24–72 h | 19582 | +0.50 | +0.57 | +0.07 |
| keine | 357 | +0.46 | +0.47 | +0.01 |

### Wenn nur ein Teil der Meldungen da wäre (z. B. App mit weniger Meldern)

| Anteil der Meldungen | Modell | mit Meldungen | Gewinn |
|---|---:|---:|---:|
| 5 % | +0.51 | +0.52 | +0.00 |
| 10 % | +0.51 | +0.52 | +0.01 |
| 25 % | +0.51 | +0.53 | +0.02 |
| 50 % | +0.51 | +0.55 | +0.04 |
| 100 % | +0.51 | +0.57 | +0.05 |

Mass: Treffer − Fehlalarm, Mittel über die Klassen. «Gewinn» = mit Meldungen minus Modell allein.

## Forcing-Test, Variante «vortage»: nur Meldungen der Vortage, auch dieselbe Zelle (wie Phase 2)

Für jedes Ziel zählen frühere Meldungen bis 72 h und 30 km. Die Parameter werden auf der einen Hälfte gewählt und auf der anderen geprüft.

Gewählte Parameter: Test B: D 2 km, Z 1200 m, T 48 h, andere Exposition × 0.3, Stärke 2.0; Test A: D 2 km, Z 1200 m, T 24 h, andere Exposition × 0.3, Stärke 4.0

| Test | Ziele | Modell allein | Modell + Meldungen | nur Meldungen (sonst Modell) |
|---|---:|---:|---:|---:|
| B | 38481 | +0.51 | **+0.56** | +0.44 |
| A | 36312 | +0.52 | **+0.56** | +0.45 |

### Nach Anzahl früherer Meldungen im Umkreis von 10 km (24 h)

| Meldungen | Ziele | Modell | mit Meldungen | Gewinn |
|---|---:|---:|---:|---:|
| 0 | 30526 | +0.49 | +0.51 | +0.02 |
| 1–2 | 28293 | +0.52 | +0.58 | +0.07 |
| 3–5 | 13847 | +0.55 | +0.60 | +0.05 |
| 6–14 | 2127 | +0.50 | +0.58 | +0.08 |
| 15+ | 0 | | | |

### Nach Distanz der nächsten früheren Meldung (bis 72 h)

| Distanz | Ziele | Modell | mit Meldungen | Gewinn |
|---|---:|---:|---:|---:|
| 0–1 km | 45279 | +0.53 | +0.60 | +0.07 |
| 1–3 km | 6423 | +0.46 | +0.49 | +0.03 |
| 3–10 km | 11061 | +0.45 | +0.46 | +0.00 |
| 10–30 km | 4511 | +0.47 | +0.47 | +0.00 |
| keine | 0 | | | |

### Nach Alter der jüngsten Meldung im Umkreis von 10 km

| Alter | Ziele | Modell | mit Meldungen | Gewinn |
|---|---:|---:|---:|---:|
| 0–3 h | 0 | | | |
| 3–12 h | 195 | +0.50 | +0.57 | +0.06 |
| 12–24 h | 24482 | +0.53 | +0.58 | +0.06 |
| 24–72 h | 37657 | +0.51 | +0.56 | +0.06 |
| keine | 429 | +0.48 | +0.49 | +0.01 |

### Wenn nur ein Teil der Meldungen da wäre (z. B. App mit weniger Meldern)

| Anteil der Meldungen | Modell | mit Meldungen | Gewinn |
|---|---:|---:|---:|
| 5 % | +0.51 | +0.52 | +0.00 |
| 10 % | +0.51 | +0.52 | +0.01 |
| 25 % | +0.51 | +0.53 | +0.02 |
| 50 % | +0.51 | +0.54 | +0.03 |
| 100 % | +0.51 | +0.56 | +0.05 |

Mass: Treffer − Fehlalarm, Mittel über die Klassen. «Gewinn» = mit Meldungen minus Modell allein.

