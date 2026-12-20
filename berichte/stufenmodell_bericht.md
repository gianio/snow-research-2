# Stufenmodell Schneeoberfläche: Prüfung und Freigabe

Nur zusammengefasste Zahlen. Stufen: 1 Physik (Tor «kein Schnee») · 2 Grobklasse gelernt · 3 Feinklasse mit Regeln.

- Modellstand App-Repo: `608d454c6847f7730df9538dfa26fea5b6108ef4`, Merkmal-Version 1, Stufen-Version 2
- Zielzeilen geprüft: 95352 (sf: 95352); Winter: 2020/21: 18827, 2021/22: 17050, 2022/23: 15143, 2023/24: 18873, 2024/25: 15463, 2025/26: 8009, 2026/27: 1987
- davon trainierbar: 95352; Grobklassen: brüchig 15745, feucht 16004, locker (kantig) 8417, locker (Neuschnee) 40718, tragfähig 14468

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
| vorgaenger | nicht schlechter als das letzte freigegebene Modell (−0.02 Toleranz, Zeit-Test) | ✅ erfüllt |

## Übersicht (Mittel über die Folds, Treffer − Fehlalarm)

| Modell | Zeit | Ort+Zeit | Winter |
|---|---:|---:|---:|
| Stufenmodell (neu) | +0.51 | +0.45 | +0.49 |
| Stufenmodell ohne Klassen der alten Modelle | +0.51 | – | – |
| App heute (ski6 mit RF) | +0.22 | +0.22 | +0.21 |
| Regelwerk (snowclass) | +0.11 | +0.11 | +0.13 |
| Kombination (Karte 3) | +0.17 | +0.17 | +0.16 |
| immer die häufigste Klasse | +0.00 | +0.00 | +0.00 |

### zeit A (Training 38481, Test 36312)

| Modell | Mittel | Unterschied zur App | locker (Neuschnee) | locker (kantig) | feucht | tragfähig | brüchig |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stufenmodell (neu) | **+0.52** | +0.30 [+0.28, +0.32] | +0.65 (75 %/11 %) | +0.52 (61 %/8 %) | +0.54 (64 %/10 %) | +0.54 (61 %/7 %) | +0.34 (42 %/9 %) |
| Stufenmodell ohne Klassen der alten Modelle | **+0.52** | +0.31 [+0.29, +0.32] | +0.65 (75 %/10 %) | +0.53 (62 %/9 %) | +0.55 (65 %/10 %) | +0.54 (61 %/7 %) | +0.34 (43 %/8 %) |
| App heute (ski6 mit RF) | **+0.22** | – | +0.36 (81 %/45 %) | +0.00 (0 %/0 %) | +0.34 (48 %/13 %) | +0.39 (54 %/15 %) | +0.00 (0 %/0 %) |
| Regelwerk (snowclass) | **+0.15** | -0.07 [-0.09, -0.05] | +0.23 (77 %/53 %) | +0.00 (0 %/0 %) | +0.24 (29 %/5 %) | +0.27 (50 %/23 %) | +0.00 (0 %/0 %) |
| Kombination (Karte 3) | **+0.17** | -0.05 [-0.06, -0.04] | +0.25 (86 %/61 %) | +0.00 (0 %/0 %) | +0.30 (39 %/9 %) | +0.27 (38 %/11 %) | +0.01 (1 %/0 %) |
| immer die häufigste Klasse | **+0.00** | -0.22 [-0.24, -0.20] | +0.00 (100 %/100 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) |

Quelle sf: Stufen +0.52, App +0.22 (n = 36312)

Physik-Tor «kein Schnee» trotz gemeldetem Schnee: 4 % (gewählt: beide < 5 cm; Varianten: nur SNOWPACK < 5 cm 5 %, nur SNOWPACK < 1 cm 3 %, beide < 5 cm 4 %, beide < 2 cm 3 %)

### zeit B (Training 36312, Test 38481)

| Modell | Mittel | Unterschied zur App | locker (Neuschnee) | locker (kantig) | feucht | tragfähig | brüchig |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stufenmodell (neu) | **+0.51** | +0.29 [+0.28, +0.31] | +0.65 (74 %/9 %) | +0.51 (60 %/9 %) | +0.54 (64 %/9 %) | +0.49 (57 %/8 %) | +0.35 (45 %/11 %) |
| Stufenmodell ohne Klassen der alten Modelle | **+0.51** | +0.29 [+0.28, +0.31] | +0.65 (74 %/9 %) | +0.52 (61 %/9 %) | +0.54 (64 %/10 %) | +0.48 (56 %/8 %) | +0.35 (45 %/11 %) |
| App heute (ski6 mit RF) | **+0.22** | – | +0.39 (84 %/45 %) | +0.00 (0 %/0 %) | +0.29 (39 %/10 %) | +0.40 (57 %/17 %) | +0.00 (0 %/0 %) |
| Regelwerk (snowclass) | **+0.07** | -0.14 [-0.16, -0.13] | +0.11 (96 %/86 %) | +0.00 (0 %/0 %) | +0.26 (32 %/6 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) |
| Kombination (Karte 3) | **+0.18** | -0.03 [-0.04, -0.03] | +0.32 (88 %/57 %) | +0.00 (0 %/0 %) | +0.25 (31 %/6 %) | +0.34 (48 %/14 %) | +0.01 (1 %/0 %) |
| immer die häufigste Klasse | **+0.00** | -0.22 [-0.23, -0.20] | +0.00 (100 %/100 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) |

Quelle sf: Stufen +0.51, App +0.22 (n = 38481)

Physik-Tor «kein Schnee» trotz gemeldetem Schnee: 4 % (gewählt: beide < 5 cm; Varianten: nur SNOWPACK < 5 cm 5 %, nur SNOWPACK < 1 cm 3 %, beide < 5 cm 4 %, beide < 2 cm 3 %)

### winter 2020 (Training 76525, Test 18827)

| Modell | Mittel | Unterschied zur App | locker (Neuschnee) | locker (kantig) | feucht | tragfähig | brüchig |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stufenmodell (neu) | **+0.50** | +0.22 | +0.68 (80 %/12 %) | +0.46 (55 %/9 %) | +0.54 (61 %/7 %) | +0.59 (67 %/8 %) | +0.25 (31 %/6 %) |
| App heute (ski6 mit RF) | **+0.28** | – | +0.51 (91 %/40 %) | +0.00 (0 %/0 %) | +0.35 (42 %/7 %) | +0.55 (68 %/13 %) | +0.00 (0 %/0 %) |
| Regelwerk (snowclass) | **+0.08** | -0.20 | +0.14 (98 %/84 %) | +0.00 (0 %/0 %) | +0.26 (31 %/6 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) |
| Kombination (Karte 3) | **+0.23** | -0.05 | +0.41 (93 %/52 %) | +0.00 (0 %/0 %) | +0.29 (34 %/5 %) | +0.46 (57 %/11 %) | +0.00 (0 %/0 %) |
| immer die häufigste Klasse | **+0.00** | -0.28 | +0.00 (100 %/100 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) |

Quelle sf: Stufen +0.50, App +0.28 (n = 18827)

Physik-Tor «kein Schnee» trotz gemeldetem Schnee: 0 % (gewählt: beide < 5 cm; Varianten: nur SNOWPACK < 5 cm 0 %, nur SNOWPACK < 1 cm 0 %, beide < 5 cm 0 %, beide < 2 cm 0 %)

### winter 2021 (Training 78302, Test 17050)

| Modell | Mittel | Unterschied zur App | locker (Neuschnee) | locker (kantig) | feucht | tragfähig | brüchig |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stufenmodell (neu) | **+0.52** | +0.27 | +0.69 (76 %/7 %) | +0.53 (64 %/11 %) | +0.48 (56 %/7 %) | +0.60 (70 %/11 %) | +0.31 (39 %/8 %) |
| App heute (ski6 mit RF) | **+0.25** | – | +0.42 (88 %/47 %) | +0.00 (0 %/0 %) | +0.36 (45 %/9 %) | +0.46 (61 %/15 %) | +0.00 (0 %/0 %) |
| Regelwerk (snowclass) | **+0.06** | -0.18 | +0.09 (97 %/88 %) | +0.00 (0 %/0 %) | +0.23 (29 %/5 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) |
| Kombination (Karte 3) | **+0.21** | -0.04 | +0.34 (90 %/56 %) | +0.00 (0 %/0 %) | +0.33 (39 %/6 %) | +0.37 (49 %/13 %) | +0.01 (2 %/1 %) |
| immer die häufigste Klasse | **+0.00** | -0.25 | +0.00 (100 %/100 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) |

Quelle sf: Stufen +0.52, App +0.25 (n = 17050)

Physik-Tor «kein Schnee» trotz gemeldetem Schnee: 2 % (gewählt: beide < 5 cm; Varianten: nur SNOWPACK < 5 cm 2 %, nur SNOWPACK < 1 cm 1 %, beide < 5 cm 2 %, beide < 2 cm 1 %)

### winter 2022 (Training 80209, Test 15143)

| Modell | Mittel | Unterschied zur App | locker (Neuschnee) | locker (kantig) | feucht | tragfähig | brüchig |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stufenmodell (neu) | **+0.48** | +0.26 | +0.58 (68 %/10 %) | +0.51 (63 %/12 %) | +0.57 (68 %/11 %) | +0.41 (46 %/5 %) | +0.33 (44 %/11 %) |
| App heute (ski6 mit RF) | **+0.22** | – | +0.36 (82 %/46 %) | +0.00 (0 %/0 %) | +0.35 (49 %/14 %) | +0.37 (51 %/14 %) | +0.00 (0 %/0 %) |
| Regelwerk (snowclass) | **+0.17** | -0.05 | +0.31 (68 %/37 %) | +0.00 (0 %/0 %) | +0.23 (28 %/5 %) | +0.30 (67 %/38 %) | +0.00 (0 %/0 %) |
| Kombination (Karte 3) | **+0.15** | -0.07 | +0.23 (84 %/61 %) | +0.00 (0 %/0 %) | +0.31 (38 %/7 %) | +0.21 (34 %/14 %) | +0.00 (0 %/0 %) |
| immer die häufigste Klasse | **+0.00** | -0.22 | +0.00 (100 %/100 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) |

Quelle sf: Stufen +0.48, App +0.22 (n = 15143)

Physik-Tor «kein Schnee» trotz gemeldetem Schnee: 10 % (gewählt: beide < 5 cm; Varianten: nur SNOWPACK < 5 cm 12 %, nur SNOWPACK < 1 cm 7 %, beide < 5 cm 10 %, beide < 2 cm 7 %)

### winter 2023 (Training 76479, Test 18873)

| Modell | Mittel | Unterschied zur App | locker (Neuschnee) | locker (kantig) | feucht | tragfähig | brüchig |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stufenmodell (neu) | **+0.46** | +0.36 | +0.61 (69 %/8 %) | +0.56 (67 %/11 %) | +0.58 (70 %/13 %) | +0.22 (26 %/3 %) | +0.35 (48 %/13 %) |
| App heute (ski6 mit RF) | **+0.10** | – | +0.18 (77 %/59 %) | +0.00 (0 %/0 %) | +0.21 (33 %/12 %) | +0.11 (26 %/14 %) | +0.00 (1 %/0 %) |
| Regelwerk (snowclass) | **+0.20** | +0.10 | +0.34 (68 %/33 %) | +0.00 (0 %/0 %) | +0.32 (39 %/6 %) | +0.34 (67 %/33 %) | +0.00 (0 %/0 %) |
| Kombination (Karte 3) | **+0.08** | -0.02 | +0.15 (88 %/73 %) | +0.00 (0 %/0 %) | +0.20 (28 %/8 %) | +0.07 (13 %/7 %) | +0.00 (0 %/0 %) |
| immer die häufigste Klasse | **+0.00** | -0.10 | +0.00 (100 %/100 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) |

Quelle sf: Stufen +0.46, App +0.10 (n = 18873)

Physik-Tor «kein Schnee» trotz gemeldetem Schnee: 3 % (gewählt: beide < 5 cm; Varianten: nur SNOWPACK < 5 cm 4 %, nur SNOWPACK < 1 cm 2 %, beide < 5 cm 3 %, beide < 2 cm 2 %)

### winter 2024 (Training 79889, Test 15463)

| Modell | Mittel | Unterschied zur App | locker (Neuschnee) | locker (kantig) | feucht | tragfähig | brüchig |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stufenmodell (neu) | **+0.51** | +0.28 | +0.62 (68 %/6 %) | +0.53 (63 %/10 %) | +0.55 (66 %/11 %) | +0.54 (63 %/9 %) | +0.33 (43 %/10 %) |
| App heute (ski6 mit RF) | **+0.24** | – | +0.38 (77 %/39 %) | +0.00 (0 %/0 %) | +0.38 (53 %/14 %) | +0.41 (61 %/20 %) | -0.00 (0 %/0 %) |
| Regelwerk (snowclass) | **+0.15** | -0.09 | +0.25 (75 %/51 %) | +0.00 (0 %/0 %) | +0.22 (29 %/7 %) | +0.28 (54 %/26 %) | +0.00 (0 %/0 %) |
| Kombination (Karte 3) | **+0.18** | -0.05 | +0.25 (83 %/57 %) | +0.00 (0 %/0 %) | +0.34 (42 %/8 %) | +0.31 (46 %/15 %) | +0.00 (1 %/0 %) |
| immer die häufigste Klasse | **+0.00** | -0.24 | +0.00 (100 %/100 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) |

Quelle sf: Stufen +0.51, App +0.24 (n = 15463)

Physik-Tor «kein Schnee» trotz gemeldetem Schnee: 5 % (gewählt: beide < 5 cm; Varianten: nur SNOWPACK < 5 cm 6 %, nur SNOWPACK < 1 cm 4 %, beide < 5 cm 5 %, beide < 2 cm 3 %)

### winter 2025 (Training 87343, Test 8009)

| Modell | Mittel | Unterschied zur App | locker (Neuschnee) | locker (kantig) | feucht | tragfähig | brüchig |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stufenmodell (neu) | **+0.53** | +0.27 | +0.70 (77 %/7 %) | +0.49 (58 %/9 %) | +0.55 (62 %/7 %) | +0.49 (58 %/9 %) | +0.40 (52 %/12 %) |
| App heute (ski6 mit RF) | **+0.26** | – | +0.54 (79 %/26 %) | +0.00 (0 %/0 %) | +0.37 (56 %/19 %) | +0.38 (61 %/23 %) | +0.00 (0 %/0 %) |
| Regelwerk (snowclass) | **+0.20** | -0.06 | +0.38 (73 %/36 %) | +0.00 (0 %/0 %) | +0.33 (49 %/15 %) | +0.27 (52 %/25 %) | +0.00 (0 %/0 %) |
| Kombination (Karte 3) | **+0.21** | -0.05 | +0.40 (83 %/43 %) | +0.00 (0 %/0 %) | +0.32 (44 %/12 %) | +0.33 (52 %/19 %) | +0.00 (0 %/0 %) |
| immer die häufigste Klasse | **+0.00** | -0.26 | +0.00 (100 %/100 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) |

Quelle sf: Stufen +0.53, App +0.26 (n = 8009)

Physik-Tor «kein Schnee» trotz gemeldetem Schnee: 5 % (gewählt: beide < 5 cm; Varianten: nur SNOWPACK < 5 cm 7 %, nur SNOWPACK < 1 cm 4 %, beide < 5 cm 5 %, beide < 2 cm 3 %)

### winter 2026 (Training 93365, Test 1987)

| Modell | Mittel | Unterschied zur App | locker (Neuschnee) | locker (kantig) | feucht | tragfähig | brüchig |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stufenmodell (neu) | **+0.42** | +0.30 | +0.52 (64 %/12 %) | +0.58 (68 %/10 %) | +0.49 (66 %/18 %) | +0.04 (5 %/1 %) | +0.48 (57 %/9 %) |
| App heute (ski6 mit RF) | **+0.12** | – | +0.21 (72 %/50 %) | +0.00 (0 %/0 %) | +0.33 (60 %/27 %) | +0.05 (12 %/7 %) | +0.01 (1 %/0 %) |
| Regelwerk (snowclass) | **+0.05** | -0.07 | +0.05 (67 %/62 %) | +0.00 (0 %/0 %) | +0.16 (30 %/14 %) | +0.03 (22 %/19 %) | +0.00 (0 %/0 %) |
| Kombination (Karte 3) | **+0.07** | -0.05 | +0.08 (75 %/67 %) | +0.00 (0 %/0 %) | +0.31 (46 %/15 %) | -0.02 (7 %/9 %) | -0.00 (0 %/0 %) |
| immer die häufigste Klasse | **+0.00** | -0.12 | +0.00 (100 %/100 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) |

Quelle sf: Stufen +0.42, App +0.12 (n = 1987)

Physik-Tor «kein Schnee» trotz gemeldetem Schnee: 10 % (gewählt: beide < 5 cm; Varianten: nur SNOWPACK < 5 cm 15 %, nur SNOWPACK < 1 cm 4 %, beide < 5 cm 10 %, beide < 2 cm 4 %)

Zellen je Klasse: Treffer − Fehlalarm (Treffer / Fehlalarm).
