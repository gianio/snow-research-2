# Pixel-Modell 25 m (Prototyp Prättigau): Prüfung

Zeitraum 2024-12-01 bis 2025-04-30. Gebiet 40 × 40 km um Grüsch, 25 m. Nur öffentliche Daten.

## Oberflächentemperatur an den IMIS-Schneestationen

17 Stationen, 59873 Station-Stunden mit Schnee. «nachgeführt»: Korrektur aus den ANDEREN Stationen (die geprüfte Station kennt das Modell nicht).

| | mittlerer Fehler (alle) | Verzerrung | Nacht (20–05 UTC) | Mittag (09–15 UTC) | Tauen gleich erkannt |
|---|---:|---:|---:|---:|---:|
| Modell (Energiebilanz) | 2.8 °C | -1.7 °C | 3.0 °C | 2.3 °C | 94 % |
| Modell + Nachführung (Leave-one-out) | 1.8 °C | -0.5 °C | 1.8 °C | 1.7 °C | 95 % |

| Station | Höhe | Fehler roh | Fehler nachgeführt |
|---|---:|---:|---:|
| La Fuorcla | 2325 m | 2.4 °C | 2.5 °C |
| Bärentälli | 2558 m | 2.4 °C | 1.4 °C |
| Hanengretji | 2455 m | 3.1 °C | 1.4 °C |
| Luksch Alp | 2290 m | 2.1 °C | 1.3 °C |
| Fitteren | 2162 m | 2.5 °C | 2.0 °C |
| Flüelapass | 2394 m | 2.9 °C | 1.7 °C |
| Madrisa | 2147 m | 2.5 °C | 1.3 °C |
| Gatschiefer | 2299 m | 2.9 °C | 1.7 °C |
| Bärgtälli | 1974 m | 4.0 °C | 3.3 °C |
| Kreuzweg | 2290 m | 2.8 °C | 1.0 °C |
| Plang Bi | 2495 m | 3.7 °C | 2.6 °C |
| Davos Stilli (SLF) | 1563 m | 2.9 °C | 1.6 °C |
| Wildsee | 2468 m | 2.5 °C | 1.5 °C |
| Schaftäli | 2166 m | 2.1 °C | 1.3 °C |
| Alp Calasa | 2064 m | 1.9 °C | 1.7 °C |
| Weissfluhjoch | 2536 m | 3.7 °C | 1.7 °C |
| Pülschezza | 2677 m | 2.9 °C | 2.2 °C |

## Wind an den IMIS-Windstationen (jede Station aus den anderen)

8 Windstationen, 9126 Station-Stunden (jede 3. Stunde).

| | mittlerer Fehler | Verzerrung | Verfrachtungs-Wind (> 8 m/s) gleich erkannt |
|---|---:|---:|---:|
| nur Interpolation | 2.4 m/s | -2.2 m/s | 91 % |
| mit Geländeanpassung (MicroMet) | 2.5 m/s | -2.2 m/s | 91 % |

Quellen: MeteoSwiss Satellit (stündlich, Direkt- und Streustrahlung ohne Horizont, Langwelle), SLF IMIS (CC BY 4.0), swisstopo swissALTIregio.

