# Stufenmodell: Abdeckung, Forcing-Test, Einsichten

Nur zusammengefasste Zahlen. Vorhersagen out of fold (Zeit-Aufteilung, 2-Wochen-Blöcke).

## Weitere Einsichten

### Verwechslungen (Zeile: gemeldet, Spalte: vorhergesagt, Anteil der Zeile)

| gemeldet \ vorhergesagt | locker (Neuschnee) | locker (kantig) | feucht | tragfähig | brüchig |
|---|---:|---:|---:|---:|---:|
| locker (Neuschnee) (32016) | 75 % | 9 % | 9 % | 2 % | 5 % |
| locker (kantig) (6788) | 13 % | 60 % | 5 % | 6 % | 15 % |
| feucht (11839) | 13 % | 4 % | 64 % | 9 % | 10 % |
| tragfähig (11694) | 5 % | 7 % | 11 % | 59 % | 19 % |
| brüchig (12456) | 9 % | 15 % | 13 % | 19 % | 44 % |

### Wie sicher ist das Modell? (höchste Wahrscheinlichkeit gegen Anteil richtig)

| Wahrscheinlichkeit | Ziele | Anteil richtig |
|---|---:|---:|
| 0.0–0.3 | 688 | 29 % |
| 0.3–0.4 | 6841 | 36 % |
| 0.4–0.5 | 12762 | 44 % |
| 0.5–0.6 | 13054 | 53 % |
| 0.6–0.7 | 11050 | 63 % |
| 0.7–0.8 | 9925 | 73 % |
| 0.8–1.0 | 20473 | 90 % |

Liegt «Anteil richtig» deutlich unter der Wahrscheinlichkeit, ist das Modell zu sicher (Folge des Klassen-Ausgleichs im Training); deutlich darüber: zu vorsichtig.

### Wichtigkeit der Merkmalsgruppen (Verlust, wenn die Gruppe zufällig vertauscht wird; Zeit-Fold B)

| Gruppe | Verlust Treffer − Fehlalarm |
|---|---:|
| SNOWPACK (Variante A) (29 Merkmale) | -0.07 |
| snowclass-Zustand (36 Merkmale) | -0.35 |
| Geländeformen (3 Merkmale) | -0.01 |
| Gelände der Zelle (8 Merkmale) | -0.05 |
| Exposition, Monat, Stunde (6 Merkmale) | -0.08 |
| Klassen der alten Modelle (6 Merkmale) | -0.02 |

### Ohne Monat und Stunde als Merkmal

Treffer − Fehlalarm mit Monat und Stunde: +0.51, ohne: +0.51. Kaum Unterschied = das Modell lernt den Schnee, nicht den Kalender der Beobachter.

