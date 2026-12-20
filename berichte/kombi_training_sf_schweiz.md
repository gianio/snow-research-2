# Kombination Variante A + Regelwerk, trainiert und geprüft an den SF-Oberflächenmeldungen

Ganze Schweiz, Winter 2024/25 und 2025/26. Nur zusammengefasste Zahlen.

- Kategorien: locker (Neuschnee), locker (kantig), feucht, tragfähig, brüchig (Reif, Wind, andere weggelassen)
- Ziel: Meldung x genannte Exposition, an der exakten 50-m-Zelle, zur Meldestunde
- Ziele mit allen Karten: 23656
- Aufteilung: 2-Wochen-Blöcke ab 1.9., abwechselnd Training / Test, die ersten 3 Tage jedes Blocks fallen weg; über Kreuz (A: ungerade Blöcke Test, B: gerade Blöcke Test)
- Nur auf Training angepasst: Zuordnung Klasse -> Kategorie (alle Karten), Parameter der abgestimmten Kombination, gelerntes Modell (Einstellungen vorab fest)
- Mass: **Treffer − Fehlalarm** je Kategorie (0 = Raten, 1 = perfekt), Mittel über die Kategorien mit n ≥ 10. Klammer: 95 %-Intervall des Unterschieds zur App (Bootstrap über Testtage).

## Fold A (Training 9491, Test 9149)

Abgestimmte Kombination: {"lwc": 4.0, "loose": 0.6, "crust": 0.5, "light": 0.85}

| Karte | Treffer − Fehlalarm (Mittel) | Unterschied zur App | ausgewogen richtig | richtig | locker (Neuschnee) | locker (kantig) | feucht | tragfähig | brüchig |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Variante A wie in der App (ski6 mit RF) | **+0.22** | – | 36 % | 47 % | +0.50 (79 %/29 %) | +0.00 (0 %/0 %) | +0.40 (59 %/19 %) | +0.00 (0 %/0 %) | +0.20 (44 %/24 %) |
| Reine SNOWPACK-Klassen (ski18) | **+0.15** | -0.07 [-0.08, -0.05] | 31 % | 45 % | +0.38 (88 %/50 %) | +0.00 (0 %/0 %) | +0.25 (36 %/10 %) | +0.00 (0 %/0 %) | +0.14 (33 %/19 %) |
| Regelbasiert (snowclass) | **+0.17** | -0.05 [-0.07, -0.03] | 33 % | 42 % | +0.37 (71 %/34 %) | +0.00 (0 %/0 %) | +0.32 (49 %/17 %) | +0.00 (0 %/0 %) | +0.17 (44 %/27 %) |
| Kombination (fest, wie Karte 3) | **+0.16** | -0.06 [-0.07, -0.04] | 32 % | 45 % | +0.36 (83 %/48 %) | +0.00 (0 %/0 %) | +0.33 (45 %/12 %) | +0.00 (0 %/0 %) | +0.14 (33 %/19 %) |
| Kombination abgestimmt | **+0.19** | -0.03 [-0.05, -0.02] | 34 % | 44 % | +0.39 (72 %/34 %) | +0.00 (0 %/0 %) | +0.37 (51 %/14 %) | +0.00 (0 %/0 %) | +0.17 (47 %/29 %) |
| Gelerntes Modell (beide Quellen) | **+0.50** | +0.28 [+0.26, +0.30] | 59 % | 65 % | +0.72 (83 %/11 %) | +0.44 (51 %/6 %) | +0.43 (50 %/8 %) | +0.57 (66 %/9 %) | +0.36 (46 %/10 %) |
| Vergleich: immer die häufigste Kategorie | **+0.00** | -0.22 | 20 % | 39 % | +0.00 (100 %/100 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) |

## Fold B (Training 9149, Test 9491)

Abgestimmte Kombination: {"lwc": 4.0, "loose": 1.5, "crust": 2.0, "light": 0.85}

| Karte | Treffer − Fehlalarm (Mittel) | Unterschied zur App | ausgewogen richtig | richtig | locker (Neuschnee) | locker (kantig) | feucht | tragfähig | brüchig |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Variante A wie in der App (ski6 mit RF) | **+0.23** | – | 37 % | 45 % | +0.42 (73 %/32 %) | +0.00 (0 %/0 %) | +0.35 (50 %/15 %) | +0.37 (58 %/21 %) | -0.01 (5 %/6 %) |
| Reine SNOWPACK-Klassen (ski18) | **+0.16** | -0.06 [-0.08, -0.05] | 32 % | 44 % | +0.31 (82 %/51 %) | +0.00 (0 %/0 %) | +0.22 (30 %/7 %) | +0.28 (50 %/22 %) | +0.00 (0 %/0 %) |
| Regelbasiert (snowclass) | **+0.18** | -0.05 [-0.07, -0.03] | 34 % | 41 % | +0.34 (69 %/35 %) | +0.00 (0 %/0 %) | +0.22 (29 %/7 %) | +0.33 (70 %/37 %) | +0.00 (0 %/0 %) |
| Kombination (fest, wie Karte 3) | **+0.17** | -0.05 [-0.06, -0.04] | 33 % | 43 % | +0.28 (78 %/50 %) | +0.00 (0 %/0 %) | +0.29 (37 %/8 %) | +0.29 (51 %/22 %) | +0.00 (1 %/0 %) |
| Kombination abgestimmt | **+0.18** | -0.05 [-0.06, -0.03] | 34 % | 44 % | +0.29 (78 %/49 %) | +0.00 (0 %/0 %) | +0.34 (44 %/10 %) | +0.28 (48 %/21 %) | +0.00 (0 %/0 %) |
| Gelerntes Modell (beide Quellen) | **+0.49** | +0.26 [+0.23, +0.29] | 58 % | 62 % | +0.64 (74 %/10 %) | +0.50 (58 %/8 %) | +0.52 (61 %/10 %) | +0.37 (42 %/5 %) | +0.41 (55 %/14 %) |
| Vergleich: immer die häufigste Kategorie | **+0.00** | -0.23 | 20 % | 39 % | +0.00 (100 %/100 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) | +0.00 (0 %/0 %) |

## Mittel beider Folds

| Karte | Treffer − Fehlalarm | ausgewogen richtig | richtig |
|---|---:|---:|---:|
| Variante A wie in der App (ski6 mit RF) | **+0.22** | 37 % | 46 % |
| Reine SNOWPACK-Klassen (ski18) | **+0.16** | 32 % | 44 % |
| Regelbasiert (snowclass) | **+0.17** | 33 % | 42 % |
| Kombination (fest, wie Karte 3) | **+0.17** | 33 % | 44 % |
| Kombination abgestimmt | **+0.18** | 34 % | 44 % |
| Gelerntes Modell (beide Quellen) | **+0.49** | 59 % | 64 % |
| Vergleich: immer die häufigste Kategorie | **+0.00** | 20 % | 39 % |

Zellen je Kategorie: Treffer − Fehlalarm (Treffer / Fehlalarm). Testkategorien: locker (Neuschnee) 9434, locker (kantig) 2597, feucht 3366, tragfähig 3469, brüchig 4790 (alle Folds).
