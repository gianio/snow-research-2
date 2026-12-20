# Windverfrachtung: letzte 7 Tage und Test an SF-Meldungen

Nur Stationen und Anteile. Index wie in der App (variant_a/wind.py): 0 = kein Transport, ≥ 0.45 = windbeeinflusst.

- Windstationen mit Daten: 73; stärkste Verfrachtung der 7 Tage: Gross Windgällen (3187 m) 0.99, Chesselhorn (2980 m) 0.99, Cho d'Valetta (2490 m) 0.99, Ruchi (3103 m) 0.98, Gonda Cotschna (2405 m) 0.98, Bänzlauistock (2528 m) 0.98, Motto Crostel (2299 m) 0.97, Schwarzmönch (2673 m) 0.95
- Modell (ICON-CH1, 10 m) gegen gemessenen Grat-Wind, Station-Tage: r = 0.51; gleiche Antwort «Verfrachtung ja/nein»: 65 % (n = 448). Modell im Mittel +0.16 gegenüber Messung.

| Index (24 h) | Meldungen | unregelmässig (Wind) | tragfähig | brüchig | locker (Neuschnee) |
|---|---:|---:|---:|---:|---:|
| 0.00–0.05 | 100882 | 11 % | 15 % | 15 % | 29 % |
| 0.05–0.15 | 17824 | 15 % | 10 % | 13 % | 33 % |
| 0.15–0.30 | 14624 | 16 % | 9 % | 12 % | 34 % |
| 0.30–0.45 | 10937 | 18 % | 9 % | 11 % | 35 % |
| 0.45–0.65 | 12609 | 21 % | 8 % | 10 % | 33 % |
| 0.65–1.00 | 22587 | 29 % | 7 % | 10 % | 30 % |

Alle: unregelmässig (Wind) 15 %, tragfähig 12 %, brüchig 13 %, locker (Neuschnee) 31 %. Regel der App (Index ≥ 0.45 = windbeeinflusst) für «unregelmässig (Wind)»: Treffer 34 %, Fehlalarm 17 %, Treffer − Fehlalarm +0.17.

![Windverfrachtung](wind_test.png)
