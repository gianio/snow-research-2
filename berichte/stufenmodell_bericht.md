# Stufenmodell Schneeoberfläche: Prüfung und Freigabe

Nur zusammengefasste Zahlen. Stufen: 1 Physik (Tor «kein Schnee») · 2 Grobklasse gelernt · 3 Feinklasse mit Regeln.

- Modellstand App-Repo: `608d454c6847f7730df9538dfa26fea5b6108ef4`, Merkmal-Version 1, Stufen-Version 2
- Zielzeilen geprüft: 23472 (sf: 23472); Winter: 2024/25: 15463, 2025/26: 8009
- davon trainierbar: 23472; Grobklassen: brüchig 4738, feucht 3344, locker (kantig) 2586, locker (Neuschnee) 9364, tragfähig 3440

## Freigabe: ✅ JA

| Tor | Bedingung | Ergebnis |
|---|---|---|
| daten | mind. 2000 Trainingsziele, jede Grobklasse mind. 100 | ✅ erfüllt |
| zeit | Zeit-Test: besser als die App um mind. +0.03, unteres 95 %-Ende > 0 (jeder Fold) | ✅ erfüllt |
| ort_zeit | Ort+Zeit-Test (strengste Trennung): im Mittel besser als die App | ✅ erfüllt |
| winter | jeder ganze Winter als Test: mind. so gut wie die App (ab 2 Wintern) | ✅ erfüllt |
| klassen | keine Grobklasse fällt weg: Treffer je Klasse mind. 20 % (Zeit-Test) | ✅ erfüllt |
| tor | Physik-Tor «kein Schnee» höchstens 5 % falsch, wo Beobachter Schnee melden | ✅ erfüllt |
| profile | Untergrund (Profile): tragfähig / brüchig mind. so gut wie die App (ab 50 Profilen) | – (noch keine Daten) |
| vorgaenger | nicht schlechter als das letzte freigegebene Modell (−0.02 Toleranz, Zeit-Test) | – (noch keine Daten) |

## Übersicht (Mittel über die Folds, Treffer − Fehlalarm)

| Modell | Zeit | Ort+Zeit | Winter |
|---|---:|---:|---:|
| Stufenmodell (neu) | +0.49 | +0.41 | +0.47 |
| Stufenmodell ohne Klassen der alten Modelle | +0.49 | – | – |
| App heute (ski6 mit RF) | +0.22 | +0.22 | +0.23 |
| Regelwerk (snowclass) | +0.17 | +0.17 | +0.17 |
| Kombination (Karte 3) | +0.17 | +0.16 | +0.18 |
| immer die häufigste Klasse | +0.00 | +0.00 | +0.00 |

### zeit A (Training 9424, Test 9082)

| Modell | Mittel | Unterschied zur App | locker (Neuschnee) | locker (kantig) | feucht | tragfähig | brüchig |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stufenmodell (neu) | **+0.50** | +0.28 [+0.26, +0.30] | +0.72 (83 %/11 %) | +0.43 (49 %/6 %) | +0.42 (49 %/7 %) | +0.57 (66 %/9 %) | +0.36 (47 %/11 %) |
| Stufenmodell ohne Klassen der alten Modelle | **+0.51** | +0.28 [+0.26, +0.31] | +0.72 (83 %/11 %) | +0.44 (50 %/6 %) | +0.43 (50 %/7 %) | +0.58 (67 %/9 %) | +0.36 (46 %/11 %) |
| App heute (ski6 mit RF) | **+0.22** | – | +0.50 (79 %/29 %) | +0.00 (0 %/0 %) | +0.40 (59 %/19 %) | +0.00 (0 %/0 %) | +0.20 (44 %/24 %) |
| Regelwerk (snowclass) | **+0.17** | -0.05 [-0.07, -0.03] | +0.37 (71 %/34 %) | +0.00 (0 %/0 %) | +0.31 (49 %/17 %) | +0.00 (0 %/0 %) | +0.17 (44 %/27 %) |
| Kombination (Karte 3) | **+0.16** | -0.06 [-0.07, -0.04] | +0.36 (84 %/48 %) | +0.00 (0 %/0 %) | +0.32 (45 %/12 %) | +0.00 (0 %/0 %) | +0.13 (33 %/19 %) |
| immer die häufigste Klasse | **+0.00** | -0.22 [-0.24, -0.20] | +0.00 (100 %/100 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) |

Quelle sf: Stufen +0.50, App +0.22 (n = 9082)

Physik-Tor «kein Schnee» trotz gemeldetem Schnee: 5 % (gewählt: beide < 5 cm; Varianten: nur SNOWPACK < 5 cm 7 %, nur SNOWPACK < 1 cm 4 %, beide < 5 cm 5 %, beide < 2 cm 3 %)

### zeit B (Training 9082, Test 9424)

| Modell | Mittel | Unterschied zur App | locker (Neuschnee) | locker (kantig) | feucht | tragfähig | brüchig |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stufenmodell (neu) | **+0.48** | +0.25 [+0.23, +0.28] | +0.64 (75 %/10 %) | +0.46 (55 %/8 %) | +0.51 (61 %/10 %) | +0.37 (42 %/5 %) | +0.39 (54 %/15 %) |
| Stufenmodell ohne Klassen der alten Modelle | **+0.48** | +0.25 [+0.23, +0.28] | +0.64 (75 %/10 %) | +0.48 (57 %/8 %) | +0.52 (62 %/10 %) | +0.36 (41 %/5 %) | +0.39 (54 %/15 %) |
| App heute (ski6 mit RF) | **+0.23** | – | +0.41 (73 %/32 %) | +0.00 (0 %/0 %) | +0.35 (50 %/15 %) | +0.37 (58 %/21 %) | -0.01 (5 %/6 %) |
| Regelwerk (snowclass) | **+0.18** | -0.05 [-0.07, -0.03] | +0.33 (68 %/35 %) | +0.00 (0 %/0 %) | +0.22 (29 %/7 %) | +0.33 (70 %/37 %) | +0.00 (0 %/0 %) |
| Kombination (Karte 3) | **+0.17** | -0.05 [-0.06, -0.04] | +0.28 (78 %/50 %) | +0.00 (0 %/0 %) | +0.29 (37 %/8 %) | +0.29 (51 %/22 %) | +0.00 (1 %/0 %) |
| immer die häufigste Klasse | **+0.00** | -0.23 [-0.24, -0.20] | +0.00 (100 %/100 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) |

Quelle sf: Stufen +0.48, App +0.23 (n = 9424)

Physik-Tor «kein Schnee» trotz gemeldetem Schnee: 5 % (gewählt: beide < 5 cm; Varianten: nur SNOWPACK < 5 cm 6 %, nur SNOWPACK < 1 cm 4 %, beide < 5 cm 5 %, beide < 2 cm 3 %)

### winter 2024 (Training 8009, Test 15463)

| Modell | Mittel | Unterschied zur App | locker (Neuschnee) | locker (kantig) | feucht | tragfähig | brüchig |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stufenmodell (neu) | **+0.45** | +0.25 | +0.65 (78 %/13 %) | +0.33 (39 %/6 %) | +0.43 (52 %/8 %) | +0.46 (55 %/8 %) | +0.36 (51 %/15 %) |
| App heute (ski6 mit RF) | **+0.20** | – | +0.41 (74 %/33 %) | +0.00 (0 %/0 %) | +0.38 (53 %/14 %) | +0.00 (0 %/0 %) | +0.18 (46 %/27 %) |
| Regelwerk (snowclass) | **+0.16** | -0.03 | +0.33 (69 %/36 %) | +0.00 (0 %/0 %) | +0.22 (29 %/7 %) | +0.10 (20 %/10 %) | +0.16 (43 %/27 %) |
| Kombination (Karte 3) | **+0.14** | -0.05 | +0.28 (80 %/52 %) | +0.00 (0 %/0 %) | +0.34 (41 %/8 %) | -0.00 (0 %/0 %) | +0.11 (33 %/22 %) |
| immer die häufigste Klasse | **+0.00** | -0.20 | +0.00 (100 %/100 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) |

Quelle sf: Stufen +0.45, App +0.20 (n = 15463)

Physik-Tor «kein Schnee» trotz gemeldetem Schnee: 5 % (gewählt: beide < 5 cm; Varianten: nur SNOWPACK < 5 cm 6 %, nur SNOWPACK < 1 cm 4 %, beide < 5 cm 5 %, beide < 2 cm 3 %)

### winter 2025 (Training 15463, Test 8009)

| Modell | Mittel | Unterschied zur App | locker (Neuschnee) | locker (kantig) | feucht | tragfähig | brüchig |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stufenmodell (neu) | **+0.49** | +0.23 | +0.71 (81 %/10 %) | +0.40 (48 %/7 %) | +0.49 (56 %/7 %) | +0.48 (57 %/9 %) | +0.37 (49 %/12 %) |
| App heute (ski6 mit RF) | **+0.26** | – | +0.53 (78 %/25 %) | +0.01 (3 %/1 %) | +0.37 (56 %/19 %) | +0.39 (61 %/22 %) | +0.00 (0 %/0 %) |
| Regelwerk (snowclass) | **+0.19** | -0.08 | +0.38 (73 %/36 %) | +0.00 (0 %/0 %) | +0.33 (49 %/15 %) | +0.00 (0 %/0 %) | +0.22 (46 %/24 %) |
| Kombination (Karte 3) | **+0.21** | -0.05 | +0.40 (83 %/44 %) | +0.00 (0 %/0 %) | +0.32 (43 %/12 %) | +0.33 (52 %/19 %) | +0.00 (0 %/0 %) |
| immer die häufigste Klasse | **+0.00** | -0.26 | +0.00 (100 %/100 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) |

Quelle sf: Stufen +0.49, App +0.26 (n = 8009)

Physik-Tor «kein Schnee» trotz gemeldetem Schnee: 5 % (gewählt: beide < 5 cm; Varianten: nur SNOWPACK < 5 cm 7 %, nur SNOWPACK < 1 cm 4 %, beide < 5 cm 5 %, beide < 2 cm 3 %)

Zellen je Klasse: Treffer − Fehlalarm (Treffer / Fehlalarm).
