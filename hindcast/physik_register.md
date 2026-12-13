# Physik-Register (Phase 1): Hypothesen, Ketten, Tests

Jede Physik-Änderung an SNOWPACK wird an der **ganzen Kette** ihrer Hypothese bewertet, nicht an Klassen.
Auswertung: `physik_stationen.py` (Stationen, Workflow «Stations-Hindcast IMIS») und
`physik_profile.py` (SLF-Profile und beobachtete Oberflächen, Workflow «ML-Pilot», Schalter `physik_exps`).

| H | Hypothese | Kette (Ursache → Folgen) | Wahrheiten | Kennzahlen |
|---|---|---|---|---|
| H1 | Oberfläche nachts zu kalt | Langwelle → Oberflächentemperatur (klar, windstill) → Gradient 0–20 cm → Oberflächenreif, locker-kantig → Wiedergefrieren | SwissMetNet (Langwelle), IMIS (TSS, TS25/50/100), Profile (Temperaturen), SF | ilwr, tss_*, ts, temp_*, grad_0_20, SURFACE_HOAR, LOOSE_FACETS |
| H2 | Masse / Niederschlag | Niederschlag → Neuschnee 24 h → Schneehöhe, Wasserwert → Ausaperung | IMIS (HS), Profile (HS, SWE) | hs, hn24, swe_rel, ausaperung_tage |
| H3 | Neuschnee-Dichte, Setzung | Setzung 72 h nach Schneefall → Dichte nach Tiefe → wie lange Neuschnee locker bleibt | IMIS, Profile, SF | setzung72, rho_*, rho_mean, LOOSE_NEW_SNOW |
| H4 | Schmelzen, Wasser, Kruste | Schmelzstunden nach Tageszeit → nass oben → tragfähig / brüchig → Tiefe und Dicke der ersten harten Schicht | IMIS (TSS), Profile, SF | melt_*, wet_top, hard_depth, hard_thick, MOIST, HARD, BREAKABLE |
| H5 | Wind fehlt | Sturm → windgeprägte Oberfläche, Härte und Dichte oben | SF, Profile | UNEVEN (nicht abgebildet), hard_0_5, rho_0_5 |
| H6 | Sonne, Albedo | Albedo mittags → Schmelzen Süd gegen Nord | IMIS (RSWR), SF | albedo, MOIST nach Exposition |
| H7 | Antrieb (ICON) | Luft, Langwelle gegen Messung | IMIS, SwissMetNet | ta, ilwr_* |

**Schwere:** Verzerrung im Verhältnis zur Messunsicherheit (≥ 2× gross, ≥ 1× mittel) × Ski-Relevanz × Häufigkeit.

**Zuordnung Antrieb oder Physik:** Stationen mit ICON-Antrieb (`c_kt_p120`) gegen gemessenen Antrieb (`c_kt_obs`).

**Übernahme einer Änderung:** Die Kette verbessert sich in die erwartete Richtung, gesichert im Prüf-Winter
(Kalibrieren 2022/23–2024/25, Prüfen 2025/26; SF: 2024/25 / 2025/26) und bestätigt in einer zweiten Wahrheit;
keine andere Kette wird über die Toleranz schlechter.

## Ergebnis Schritt 1+2 (Basis c_kt_p120, Stations-Lauf 48890116580, Profil-Lauf 48890116509)

Reihenfolge nach Schwere × Ski-Relevanz × Häufigkeit. «Antrieb oder Physik» aus dem Vergleich ICON-Antrieb gegen gemessenen Antrieb (c_kt_obs).

| # | Fehler | Zahlen | Antrieb oder Physik | Prüfung in Schritt 3/4 |
|---|---|---|---|---|
| 1 | Oberflächenreif an der Oberfläche nie erkannt | 0 % von 3'895 SF-Reifmeldungen | **Auslesefehler**: SNOWPACK meldet Reif als Zusatzwert in .pro 0513 (660) und 0514 (Grösse); Hindcast und App schneiden ihn ab | Marker jetzt übernommen (Lauf nach 5608026); Vorschlag für die App |
| 2 | Schmelzen hält nachmittags/abends zu lange | Anteil Stunden Oberfläche ≥ −0.3 °C: 15–17 UTC 46 % statt 32 %, 18–20 UTC 37 % statt 19 % | Physik (mit gemessenem Antrieb noch stärker: 52 % / 41 %) | s_richards, s_alb_ogs, s_rain05/20 |
| 3 | Klare windstille Nacht: Oberfläche zu kalt | TSS −3.4 °C (MAE 5.6); Profile: Oberfläche −3.3 °C, Gradient 0–20 cm −14.6 K/m | Physik: Langwelle klar nur −2 W/m², gemessener Antrieb schlechter (−5.7 °C) → stabile Schichtung, Austausch zu schwach | NEUTRAL zu warm (+2.0) und HS −8 cm; Zwischenlösung (Mindestaustausch) prüfen |
| 4 | Brüchige / harte Schicht zu dünn und zu tief | erste harte Schicht +8.4 cm tiefer, −6.7 cm dünner; SF BREAKABLE 17 % Treffer, HARD 45 % | Physik (Krustenbildung, Wasser) | s_richards, s_rain05/20, Krustendicke an Stationen |
| 5 | Dichte: Neuschnee zu locker, Altschnee zu dicht | 0–5 cm −77 kg/m³, 20–50 cm +47 kg/m³; Wasserwert ×1.31 bei richtiger HS | Physik (Neuschneedichte, Setzung) + Niederschlag ×1.2 | s_zwart, s_kojima, s_p130 |
| 6 | Nass an Südhängen verpasst | SF MOIST Süd 26 %, ab 12 UTC 27 % | offen (Exposition, Zeit) | s_alb_ogs, Strahlung am Hang |
| 7 | Windgeprägte Oberfläche fehlt | SF UNEVEN 5'492 Meldungen (14 %), im Modell nicht abgebildet | fehlende Physik (H5) | s_erosion, Windgeschichte |
| 8 | Albedo mittags zu hoch | +0.10 (gemessener Antrieb +0.07) | unsicher: Messung = RSWR / Modell-Einstrahlung | s_alb_ogs |
| 9 | Lufttemperatur ICON | −0.5 °C (MAE 1.2) | Antrieb | – |
| 10 | Schneehöhe / Ausaperung | HS +4 cm (MAE 33), Ausaperung +3.3 Tage | Antrieb (Niederschlag am Ort) | s_p130 |
| – | klein | Langwelle gesamt +2 W/m², Schneetemperatur 25–100 cm +0.2 °C, Setzung 72 h −0.6 cm, Härte −0.4 Stufen | – | – |

## Ergebnis Schritt 3 (Stationen): Empfindlichkeitslauf 48901465478, Bericht 48902382471

574 Station-Winter, 6489 Läufe, ICON-Antrieb. Zellen: Verzerrung (Modell − Messung).

| Kennzahl | Basis | s_alb_ogs | s_erosion | s_kojima | s_metam_nied¹ | s_p130 | s_richards | s_z0_01 | s_zwart |
|---|---|---|---|---|---|---|---|---|---|
| TSS alle (°C) | −1.0 | −0.7 | −1.2 | −0.8 | −0.5 | −1.0 | −1.2 | −0.7 | −1.0 |
| TSS Nacht klar + windstill | **−3.4** | −2.8 | −3.8 | **−2.5** | −2.6 | −3.4 | −4.1 | **−2.6** | −3.3 |
| Schneehöhe (cm) | +4.0 | +1.3 | **−36.4** | **−18.8** | +4.5 | +14.5 | +3.3 | −6.0 | +4.9 |
| Neuschnee 24 h (cm) | +1.4 | +1.2 | −2.6 | −3.2 | +2.3 | +3.0 | +1.3 | +1.3 | −3.0 |
| Setzung 72 h (cm) | −0.6 | −0.7 | −1.7 | −0.6 | −0.3 | −0.8 | −0.5 | −0.9 | +3.1 |
| Ausaperung (Tage) | +3.3 | +2.6 | **−12.5** | +7.1 | +3.0 | +5.7 | +2.3 | −1.6 | +2.9 |
| Albedo mittags | **+0.10** | +0.08 | +0.10 | +0.10 | +0.08 | +0.10 | +0.10 | +0.10 | +0.10 |
| Schmelzstunden 18–20 UTC (gem. 19 %) | 37 % | 39 % | 35 % | 38 % | 40 % | 37 % | 39 % | 36 % | 38 % |

¹ s_metam_nied: nur rund ein Drittel der Läufe vorhanden (NIED bricht oft ab), Zahlen auf kleinerer Menge.

Ohne Wirkung: s_rain05, s_rain20 (THRESH_RAIN wird ignoriert, weil der Antrieb PSUM_PH aus der Feuchttemperatur mitliefert; echter Test = `wetbulb_center_c` verschieben), s_hoar_vw5 (TSS/HS praktisch gleich; Wirkung nur auf Reif, hier nicht messbar).

Lesart:
- **Kalte klare Nächte (Fehler 3):** Kojima (−2.5) und z0 = 0.01 m (−2.6) mildern um rund 1 °C, ohne NEUTRAL-Überschiessen. Kojima kostet aber 19 cm Schneehöhe (Setzung zu stark) → nicht übernehmen. z0 = 0.01 m: HS −6 cm, Ausaperung −1.6 Tage statt +3.3 → **Kandidat für Schritt 4**.
- **Schmelzen abends (Fehler 2):** Keine Variante behebt es (35–40 % statt 19 %). Weder Albedo, Wassertransport noch Rauigkeit → Ursache liegt eher in der Energiebilanz am Abend (Langwelle aus, latente Wärme, Wärmeleitung der obersten Schicht) oder in der TSS-Definition bei nassem Schnee. Eigene Untersuchung nötig.
- **Albedo (Fehler 8):** Schmucki-OGS senkt nur auf +0.08 und erhöht die Schmelzstunden → nicht übernehmen.
- **Erosion, Kojima, Zwart:** verschlechtern Masse bzw. Setzung → verwerfen.
- **Richards:** Nächte kälter (−4.1) → verwerfen.

## Ergebnis Schritt 3 (Profile + beobachtete Oberflächen): ML-Pilot 48932188822

Gleiche Ziele für alle Varianten (Winter 2024–2026): 461 SLF-Profile, 13'256 beobachtete Oberflächen. Basis = Lauf 48903027505 **mit Reif-Marker**; die s_*-Läufe entstanden vor dem Marker (Reif dort 0 %).

| Kennzahl | Basis | s_alb_ogs | s_kojima | s_metam_nied | s_richards | s_z0_01 | s_zwart |
|---|---|---|---|---|---|---|---|
| HS Profile (cm) | −3.8 | −4.5 | −29.5 | −3.7 | −4.5 | −12.8 | −2.8 |
| Wasserwert-Verhältnis | +0.35 | +0.36 | +0.45 | +0.41 | +0.25 | **+0.21** | +0.38 |
| mittlere Dichte (kg/m³) | +40 | +43 | +100 | +47 | **+13** | +34 | +51 |
| Härte 20–50 cm | −0.33 | −0.31 | **+1.57** | −0.23 | −0.28 | −0.29 | −0.40 |
| T Oberfläche (°C) | −3.4 | −3.3 | −3.1 | −3.0 | −3.4 | −3.0 | −3.4 |
| Gradient 0–20 cm (K/m) | −13.0 | −12.8 | −9.5 | −9.6 | −13.1 | −12.7 | −11.1 |
| erste harte Schicht: Tiefe / Dicke | +6.6 / −7.1 | +5.6 / −6.9 | (alles hart) | +8.9 / −6.8 | +7.1 / −7.1 | +6.3 / −7.3 | +4.9 / −6.1 |
| SF HARD Treffer / Fehlalarm | 38 / 14 % | **46 / 15 %** | 48 / 20 % | 46 / 15 % | 38 / 15 % | 40 / 14 % | 44 / 17 % |
| SF BREAKABLE | 13 / 9 % | 16 / 9 % | 10 / 7 % | 14 / 8 % | 12 / 7 % | 14 / 8 % | 15 / 9 % |
| SF MOIST (Süd) | 47 % (28 %) | 47 (26) | 47 (28) | 47 (26) | 44 (31) | 44 (24) | 45 (28) |
| SF LOOSE_FACETS | 31 / 17 % | 31 / 16 % | 36 / 18 % | 36 / 15 % | 33 / 17 % | 31 / 16 % | 34 / 19 % |

**Oberflächenreif (Basis mit Marker):** Treffer 11 % / Fehlalarm 4 % (vorher 0 / 0). Gross 14 % (Nord 19 %), klein 9 %, Süd 0 %. Der Auslesefehler ist behoben; die verbleibende Untererkennung ist Physik (Reifbildung zu selten) → s_hoar_vw5 mit Marker nachrechnen.

Lesart: Richards senkt die Dichte-Überschätzung deutlich (+40 → +13) und den Wasserwert (+0.35 → +0.25), macht an den Stationen aber die Nächte kälter. Kojima zerstört die Härte (alles hart) → verwerfen. z0 = 0.01 m senkt den Wasserwert am stärksten, kostet in den (meist schattigen) Profillagen aber 9 cm HS.

## Ergebnis Schritt 4 Runde 1 (Stationen): Lauf 48926958844

| Kennzahl | Basis | z0 0.005 | z0 0.01 | z0 0.01 + elem 0.2 cm | z0 0.01 + nocomb | z0 0.02 | wb 0.5 | wb 1.5 |
|---|---|---|---|---|---|---|---|---|
| TSS Nacht klar + windstill | −3.4 | −3.1 | −2.6 | **−2.6** | −2.6 | −2.0 | −3.4 | −3.4 |
| TSS alle | −1.0 | −0.9 | −0.7 | −0.7 | −0.7 | −0.4 | −1.0 | −1.1 |
| HS (cm) | +4.0 | +0.3 | −6.0 | **−2.7** | −5.9 | −14.4 | +1.5 | +6.1 |
| Ausaperung (Tage) | +3.3 | +1.5 | −1.6 | **+0.8** | −1.7 | −5.6 | +2.1 | +4.6 |
| Schmelzen 18–20 UTC (gem. 19 %) | 37 % | 37 % | 36 % | **34 %** | 36 % | 35 % | 38 % | 36 % |

- COMBINE_ELEMENTS = FALSE wirkt nicht (gleich wie z0 0.01 allein).
- Feine Neuschnee-Elemente (0.2 cm) holen bei z0 0.01 rund 3 cm HS und 2 Tage Ausaperung zurück → **bester Kompromiss bisher: z0 0.01 + elem 0.2 cm**.
- Feuchttemperatur-Mittelpunkt: kleine Wirkung auf HS (±2.5 cm), keine auf TSS; 0.5 °C passt leicht besser.
- Schmelzen abends bleibt bei allen Varianten 15–18 Punkte zu hoch → Diagnose Messung vs. Physik läuft.

### Schmelzen abends: Messung oder Physik? (Neuauswertung 48934457188)

| Stunde UTC | gem. ≥ −0.3 | gem. ≥ −0.5 | gem. ≥ −1.0 | Modell ≥ −0.3 | Modell ≥ −1.0 |
|---|---|---|---|---|---|
| 11–13 | 47 % | 53 % | 62 % | 50 % | 55 % |
| 13–15 | 44 % | 50 % | 58 % | 52 % | 56 % |
| 15–17 | 35 % | 40 % | 48 % | 46 % | 50 % |
| 18–20 | 22 % | 25 % | 32 % | 37 % | 39 % |

- Gemessene TSS mittags reicht bis +0.6 °C (90 %) bzw. +1.1 °C (95 %): Die IMIS-Infrarotmessung streut etwa ±0.5 °C um 0 °C.
- Wenn das Modell abends schmilzt, misst die Station im Median −0.3 °C (25 % bei −1.2 °C): In der Hälfte der Fälle liegt die Oberfläche tatsächlich nahe 0 °C.
- Bei gleicher Schwelle für Messung und Modell (−1.0 °C) bleibt am Abend ein Überschuss von +7 Punkten (39 % gegen 32 %), mittags praktisch keiner.
- **Neubewertung Fehler 2: von „gross“ auf „mittel“.** Etwa die Hälfte des Abend-Fehlers ist Messstreuung. Der Rest (Modell friert abends etwas zu langsam wieder) hat in der Rangliste jetzt tiefere Priorität als die kalten klaren Nächte, die Krusten und die Dichte.

## Ergebnis Schritt 4 Runde 2 (Stationen): Lauf 48934537522

r2_best = z0 0.01 + elem 0.2 cm + Feuchttemperatur-Mittelpunkt 0.5 °C (plus ilwr_cloud/ilwr_k 0.8/terrain_lw/precip 1.2 wie Basis). r2_rich/r2_ogs/r2_hoar5 = r2_best + je ein Zusatz.

| Kennzahl | Basis | s4 (z0 0.01 + elem) | r2_best | r2_rich | r2_ogs | r2_hoar5 |
|---|---|---|---|---|---|---|
| TSS Nacht klar + windstill | −3.4 | −2.6 | −2.5 | −3.1 | **−2.0** | = r2_best |
| TSS alle / Mittag | −1.0 / −1.1 | −0.7 / −1.0 | −0.7 / −1.0 | −0.8 / −1.0 | **−0.4 / −0.7** | = r2_best |
| TSS Luft < −10 °C | −0.9 | −0.2 | −0.2 | −0.2 | −0.0 | = r2_best |
| HS (cm) | +4.0 | **−2.7** | −5.0 | −6.6 | −7.5 | = r2_best |
| Ausaperung (Tage) | +3.3 | +0.8 | **+0.0** | −2.4 | −0.6 | = r2_best |
| Albedo mittags | +0.10 | +0.10 | +0.10 | +0.10 | **+0.08** | = r2_best |
| Schmelzen 18–20 UTC (gem. 22 %) | 37 % | **34 %** | 35 % | 38 % | 36 % | = r2_best |

- Feuchttemperatur 0.5 °C zusammen mit z0 0.01 kostet weitere 2.3 cm HS (−2.7 → −5.0); allein war es eine Verbesserung, kombiniert schiesst es unter null. An den Stationen ist s4 (Mittelpunkt 1.0 °C) besser.
- Schmucki-Albedo (OGS) bringt die beste Oberflächentemperatur in allen Gruppen (klare Nacht −2.0, Mittag −0.7) und die kleinste Albedo-Verzerrung, kostet aber 2.5 cm HS durch mehr Schmelze.
- Richards macht an den Stationen alles etwas schlechter (kältere Nächte, −1.6 cm HS, Ausaperung 2.4 Tage zu früh).
- HOAR_THRESH_VW 5 m/s ändert an den Stationen nichts (erwartet: wirkt nur auf die Reifbildung, nicht auf TSS/HS). Bewertung über die Profile.

## Ergebnis Schritt 4 Runde 2 (Profile + beobachtete Oberflächen): ML-Pilot 48966231927 / 48968660917

2068 SLF-Profile, 38'764 beobachtete Oberflächen (Winter 2024/25 und 2025/26), gleiche Ziele für alle Varianten.

| Kennzahl | Basis | s4 (z0 0.01 + elem) | r2_best (+ wb 0.5) | r2_rich | r2_ogs | r2_hoar5 |
|---|---|---|---|---|---|---|
| HS (cm) | **−1.3** | −5.2 | −7.6 | −8.3 | −9.4 | = r2_best |
| Wasserwert-Verhältnis | +0.33 | +0.28 | +0.16 | **+0.11** | +0.17 | = r2_best |
| mittlere Dichte (kg/m³) | +38 | +42 | +40 | **+24** | +45 | = r2_best |
| Dichte 0–5 cm | −77 | −64 | −63 | −74 | **−56** | = r2_best |
| T Oberfläche / 20 cm (°C) | −3.9 / −0.8 | −3.4 / −0.4 | −3.3 / −0.4 | −3.3 / −0.2 | **−3.0 / −0.1** | = r2_best |
| erste harte Schicht: Tiefe | +8.5 | +8.3 | +7.3 | +7.3 | **+5.1** | = r2_best |
| Härte 0–5 cm (Stufen) | −0.34 | −0.30 | −0.27 | −0.29 | **−0.16** | = r2_best |
| SF HARD | 45 / 13 % | 45 / 13 % | 46 / 14 % | 45 / 13 % | **56 / 17 %** | = r2_best |
| SF BREAKABLE | 17 / 9 % | 21 / 12 % | 22 / 13 % | 19 / 12 % | 24 / 14 % | = r2_best |
| SF MOIST (Süd) | 38 % (26) | 38 (28) | 38 (29) | **44 (39)** | 39 (29) | = r2_best |
| SF SURFACE_HOAR | 11 / 3 % | 12 / 3 % | 12 / 3 % | 7 / 2 % | 10 / 3 % | 12 / 4 % |
| SF LOOSE_NEW_SNOW (alle Elemente oben) | 50 / 17 % | 42 / 15 % | 40 / 14 % | 41 / 14 % | 39 / 13 % | 40 / 14 % |
| SF LOOSE_NEW_SNOW (dicken-gewichtet) | 70 / 25 % | 68 / 23 % | 67 / 22 % | 66 / 22 % | 66 / 21 % | 67 / 22 % |

- **Neuschnee-Rückgang ist ein Übersetzungs-Artefakt:** Die alte Regel verlangt, dass *jedes* Element in den obersten 2 cm frischer Neuschnee ist. Mit 0.2-cm-Elementen fällt dort öfter eine dünne ältere Schicht hinein. Dicken-gewichtet (≥ 50 % der obersten 2 cm) bleibt Treffer − Fehlalarm bei allen Varianten bei 45 Punkten. Die App rechnet die Pulverauflage ohnehin über die Dicke (classify.py, powder_depth_cm) und ist davon nicht betroffen.
- **HOAR_THRESH_VW 5 m/s:** ohne Wirkung → verwerfen.
- **Schmucki-Albedo (OGS):** in beiden Wahrheiten die beste Energiebilanz (Stationen klare Nacht −2.0 °C, Profile Oberfläche −3.0 °C), beste Krusten (Tiefe +5.1 cm, HARD +11 Punkte bei +4 Fehlalarm), beste Dichte oben. Kosten: HS −2.5 cm (Stationen) bzw. −4 cm (Profile), mittlere Dichte +3 bis +7. Die Bewertung aus Schritt 3 („nicht übernehmen“) wird damit revidiert → Runde 3 r3_ogs (ohne Feuchttemperatur 0.5 °C).
- **Richards:** stärkster Gewinn bei Dichte, Wasserwert und Nässe Süd; an den Stationen aber kältere Nächte, Ausaperung 2.4 Tage zu früh, Reif 7 % statt 12 % → nicht übernehmen, als offene Frage (Dichte) festhalten.
- **Feuchttemperatur 0.5 °C:** senkt den Wasserwert deutlich (+0.28 → +0.16), aber auch HS an Stationen (−2.7 → −5.0) und Profilen (−5.2 → −7.6); in der zweiten Wahrheit nicht bestätigt → nicht übernehmen.
- **Grundkonflikt:** Der Wasserwert ist bei fast richtiger Schneehöhe zu hoch, weil der Altschnee zu dicht ist (20–50 cm +46 kg/m³). Mehr Niederschlag würde HS ausgleichen, den Wasserwert aber verschlechtern. Der richtige Hebel ist die Setzung im Altschnee (offen für eine spätere Runde).

## Prüfwinter 2025/26 allein (Stationen 48970426961, Profile 48970426932)

Übernahmeregel verlangt, dass die Verbesserung im Prüfwinter hält. Im Prüfwinter liegt schon die Basis bei der Schneehöhe tief (Stationen −6.3 cm, Profile −5.5 cm; in den Kalibrier-Wintern zu hoch).

| Kennzahl (Prüfwinter) | Basis | s4 (z0 0.01 + elem) | r2_best | r2_rich | r2_ogs |
|---|---|---|---|---|---|
| TSS Nacht klar + windstill | −1.9 | −1.1 | −1.1 | −1.8 | **−0.7** |
| TSS alle | −0.4 | −0.1 | −0.0 | −0.2 | +0.2 |
| HS Stationen (cm) | **−6.3** | −13.1 | −14.4 | −16.8 | −17.2 |
| Ausaperung (Tage) | **−2.0** | −4.0 | −4.7 | −7.3 | −6.3 |
| HS Profile (cm) | **−5.5** | −10.3 | −12.9 | −14.2 | −14.4 |
| Wasserwert-Verhältnis | +0.22 | +0.16 | +0.03 | −0.02 | **+0.01** |
| mittlere Dichte | +37 | +41 | +39 | **+22** | +43 |
| T Profil 0 / 10 / 20 cm | −3.6 / −1.1 / −1.0 | −3.1 / −0.8 / −0.6 | −3.0 / −0.8 / −0.7 | −3.0 / −0.6 / −0.5 | **−2.8 / −0.5 / −0.5** |
| erste harte Schicht: Tiefe | +8.5 | +8.2 | +7.2 | +6.7 | **+5.3** |
| SF HARD | 54 / 15 % | 53 / 15 % | 53 / 16 % | 51 / 14 % | **59 / 18 %** |
| SF LOOSE_NEW_SNOW (dicken-gew.) | 69 / 24 % | 68 / 22 % | 66 / 21 % | 65 / 21 % | 65 / 20 % |
| Schmelzen 18–20 UTC (gem. 18 %) | 38 % | **34 %** | 35 % | 39 % | 36 % |

- Die Energiebilanz-Gewinne halten im Prüfwinter (H1 in beiden Wahrheiten besser).
- **Aber die Schneehöhe wird im Prüfwinter um 5–7 cm schlechter** (Toleranz 3 cm). Über alle Winter verbessert z0 0.01 die Stations-HS (+4.0 → −2.7), weil die Basis dort zu hoch lag; im Prüfwinter verschiebt dieselbe Änderung eine schon zu tiefe HS weiter nach unten. Die Basis-HS-Verzerrung schwankt also von Winter zu Winter (Antrieb), die Physik-Änderung verschiebt konstant um rund −7 cm.
- **Entscheid nach Regel: s4 wird noch nicht übernommen.** Die H2-Kette wird im Prüfwinter über die Toleranz schlechter.
- Gleichzeitig ist der Wasserwert zu hoch und die mittlere Dichte +37 kg/m³: Der Schnee ist im Modell zu dicht, nicht zu wenig. Runde 3: r3_ogs (Albedo) und **r3_visc (Viskosität CALIBRATION statt DEFAULT)**, um die Setzung im Altschnee zu bremsen und damit HS ohne zusätzliche Masse zurückzuholen.

## Ergebnis Schritt 4 Runde 3 (Stationen 48972904790, Profile 48984399359)

r3_ogs = z0 0.01 + elem 0.2 cm + Schmucki-Albedo (Feuchttemperatur 1.0 °C wie Basis). r3_visc = z0 0.01 + elem 0.2 cm + VISCOSITY_MODEL CALIBRATION.

| Kennzahl (alle Winter / Prüfwinter 2025/26) | Basis | s4 | r3_ogs | r3_visc |
|---|---|---|---|---|
| TSS Nacht klar + windstill | −3.4 / −1.9 | −2.6 / −1.1 | **−2.0 / −0.7** | +3.6 / +4.9 |
| HS Stationen (cm) | +4.0 / **−6.3** | −2.7 / −13.1 | −5.1 / −15.4 | −79 / −88 |
| Ausaperung (Tage) | +3.3 / **−2.0** | +0.8 / −4.0 | +0.5 / −5.0 | −20 / −34 |
| Albedo mittags | +0.10 / +0.08 | +0.10 / +0.08 | **+0.08 / +0.06** | – |
| HS Profile (cm) | −1.4 / **−5.5** | −5.2 / −10.3 | −6.8 / −11.8 | −71 / −74 |
| Wasserwert-Verhältnis | +0.33 / +0.22 | +0.28 / +0.16 | +0.27 / +0.14 | – |
| mittlere Dichte | +38 / +37 | +42 / +41 | +46 / +46 | +518 |
| T Profil Oberfläche | −3.9 / −3.6 | −3.4 / −3.1 | **−3.0 / −2.8** | – |
| erste harte Schicht: Tiefe | +8.5 / +8.6 | +8.3 / +8.3 | **+6.2 / +5.8** | – |
| SF HARD (alle Winter) | 45 / 13 % | 45 / 13 % | **56 / 16 %** | 67 / 76 % |
| SF BREAKABLE (alle Winter) | 17 / 9 % | 21 / 12 % | 25 / 13 % | 0 / 3 % |
| SF Neuschnee dicken-gew. | 70 / 25 % | 69 / 23 % | 68 / 22 % | 35 / 6 % |

- **r3_visc verwerfen:** Die CALIBRATION-Viskosität verdichtet den Schnee in dieser Konfiguration fast zu Eis (+518 kg/m³, HS −79 cm).
- **r3_ogs** ist die beste Variante für H1 (Energie) und H4 (Kruste), in beiden Wahrheiten und im Prüfwinter. Ohne Feuchttemperatur 0.5 °C kostet sie 2–3 cm weniger HS als r2_ogs.
- **Übernahmeregel nicht erfüllt:** Die HS im Prüfwinter wird um 6–9 cm schlechter (Toleranz 3 cm). Gleiches Muster wie s4.

### Stand nach Runde 3: Grundkonflikt

Jede Änderung, die die Energiebilanz verbessert (mehr turbulenter Austausch, tiefere Albedo), kostet konstant 5–9 cm HS. Wasserwert und Dichte zeigen, dass der Schnee im Modell nicht zu wenig, sondern zu dicht ist (Prüfwinter r2_ogs: Wasserwert +1 %, HS −14 cm). Der passende Hebel ist eine langsamere Setzung im Altschnee. Diese lässt sich in SNOWPACK nicht über die ini einstellen (Viskositäts-Faktoren `visc_*_fudge` sind im Quellcode Laws_sn.cc fest), die Alternativmodelle KOJIMA und CALIBRATION verdichten viel zu stark.

Optionen:
1. **Setzung im Quellcode bremsen** (SNOWPACK-Patch im Hindcast-Build, z. B. Viskosität im Altschnee ×1.3/×1.6), dann r3_ogs damit nachrechnen. Wenn das HS zurückholt, ohne Dichte/Wasserwert zu verschlechtern, erfüllt die Kombination die Regel. Für die App hiesse das: eigener SNOWPACK-Build mit Patch.
2. **r3_ogs trotz HS-Verlust übernehmen** (Abweichung von der Regel, bewusst entschieden).
3. **Keine Physik-Änderung übernehmen**, nur Reif-Auslese-Fix und Übersetzungs-Erkenntnisse an die App weitergeben.

## Festlegung für Phase 2 (Entscheid Nutzer, 2026-12-12)

Ein auf den beobachteten Oberflächen trainiertes Modell bleibt **vorerst intern**: Training und Bewertung nur im Hindcast-Lauf, kein trainiertes Modell ins Repo, in Artefakte oder in die App.

## Runde 4 (bisher ungetestete Stellschrauben, auf der Basis): Stationen 49018032390, Profile 49018032322 / Auswertung 49043139424

s5_hoar_rh090 (Reif ab 90 % Feuchte): ein Teillauf hing über 2.5 h, Lauf abgebrochen → nicht ausgewertet.

| Kennzahl (alle Winter / Prüfwinter) | Basis | Schlögl einfach | Schlögl mehrfach | Holtslag | Richardson | BELLAIRE | PAHAUT |
|---|---|---|---|---|---|---|---|
| TSS Nacht klar + windstill | −3.4 / −1.9 | **−3.0 / −1.6** | −4.2 / −3.0 | −3.2 / −1.9 | −5.1 / −3.5 | −3.4 / −1.9 | −3.4 / −1.9 |
| HS Stationen | +4.0 / −6.3 | +7.3 / −2.6 | +18.8 / +10.1 | +10.7 / +1.2 | +7.6 / −2.3 | +4.4 / −5.8 | +4.9 / −4.3 |
| HS Profile | −1.5 / −5.8 | +0.6 / −2.9 | +8.5 / +7.0 | +3.7 / +0.6 | +2.8 / −1.1 | −0.8 / −4.4 | −1.0 / −4.8 |
| Wasserwert | +0.33 / +0.19 | +0.38 / +0.26 | +0.51 / +0.45 | +0.40 / +0.32 | +0.39 / +0.27 | +0.34 / +0.24 | **+0.31 / +0.16** |
| Dichte 0–5 cm | −77 / −75 | −79 | −84 | −79 | −76 | −88 | **−56 / −58** |
| erste harte Schicht: Tiefe | +8.5 / +8.6 | +8.9 | +9.8 | +9.0 | +8.2 | +9.6 | **+6.1 / +5.9** |
| SF Reif | 11 / 3 % | 17 / 5 % | 34 / 10 % | **23 / 7 %** | 1 / 0 % | 12 / 3 % | 12 / 3 % |
| SF Neuschnee (dicken-gew.) | 70 / 25 % | 69 / 25 % | 70 / 25 % | 70 / 25 % | 69 / 25 % | 69 / 25 % | **73 / 24 %** |
| Neuschnee 24 h / Setzung 72 h (Stationen) | +1.4 / −0.6 | +1.3 / −0.5 | +1.5 / −0.2 | +1.4 / −0.5 | +1.5 / −0.6 | +3.3 / −2.0 | −2.7 / +2.9 |

- **PAHAUT** (Neuschneedichte) verbessert Neuschnee oben (−77 → −56 kg/m³), Kruste (+8.5 → +6.1 cm), Neuschnee-Erkennung und Wasserwert, ohne HS-Verlust; Neuschnee 24 h und Setzung 72 h an Stationen ändern sich um 2–3 cm (innerhalb Toleranz). → **übernahmefähig**.
- **Holtslag / Schlögl einfach** geben HS zurück (Gegenstück zu z0 0.01) und verbessern Reif stark (11 → 23 % bzw. 17 %), erhöhen aber den Wasserwert (Holtslag Prüfwinter +0.19 → +0.32, über Toleranz). → nur in Kombination mit z0/OGS sinnvoll (Runde 5/6).
- Schlögl mehrfach, Richardson, BELLAIRE: verworfen.

## Runde 5 (Stationen 49025265200): z0 0.01 + elem + Stabilitätsmodell

| Kennzahl (alle Winter / Prüfwinter) | Basis | r3_ogs | r5_holt | **r5_holt_ogs** | r5_schl_ogs |
|---|---|---|---|---|---|
| TSS Nacht klar + windstill | −3.4 / −1.9 | −2.0 / −0.7 | −2.6 / −1.3 | **−2.0 / −0.9** | −1.6 / −0.5 |
| HS Stationen | +4.0 / −6.3 | −5.1 / −15.4 | +8.3 / −0.5 | **+5.3 / −3.0** | +0.4 / −9.5 |
| Ausaperung | +3.3 / −2.0 | +0.5 / −5.0 | +6.3 / +3.1 | +6.0 / +2.3 | +2.6 / −2.1 |
| Albedo | +0.10 / +0.08 | +0.08 / +0.06 | +0.11 / +0.09 | +0.08 / +0.06 | +0.08 / +0.06 |

r5_holt_ogs erfüllt an den Stationen die Übernahmeregel (alle Verschlechterungen innerhalb Toleranz). Runde 6 = Runde 5 + PAHAUT (Stationen 49045424420, Profile 49045456807).

### Runde 5 an den Profilen (Profil-Lauf 49036311065, Auswertung 49051049181)

| Kennzahl (alle Winter / Prüfwinter) | Basis | r3_ogs | Holtslag | PAHAUT | r5_holt_ogs | r5_schl_ogs |
|---|---|---|---|---|---|---|
| HS Profile (cm) | −1.5 / −5.9 | −7.0 / −12.2 | +3.6 / +0.4 | −1.1 / −4.8 | **+0.3 / −2.5** | −3.5 / −7.5 |
| Wasserwert Modell / Profil | +0.33 / +0.19 | +0.27 / +0.12 | +0.39 / +0.32 | +0.32 / +0.17 | **+0.45 / +0.38** | +0.31 / +0.14 |
| mittlere Dichte (kg/m³) | +39 / +38 | +46 / +46 | +43 / +45 | +40 / +42 | +54 / +56 | +50 / +48 |
| Oberfläche (°C) | −3.9 / −3.6 | −3.0 / −2.8 | −3.8 / −3.5 | −3.9 / −3.6 | −3.0 / −2.8 | −2.8 / −2.7 |
| Gradient 0–20 cm (K/m) | −16.2 / −13.1 | −15.2 / −12.4 | −15.6 / −12.8 | −15.1 / −12.2 | −14.5 / −11.7 | −14.5 / −11.8 |
| erste harte Schicht: Tiefe (cm) | +8.6 / +8.7 | +6.2 / +5.9 | +9.1 / +8.8 | +6.2 / +6.1 | +5.6 / +5.3 | +5.3 / +5.4 |
| harte Schicht vorhanden: erkennt / Fehlalarm | 59 / 61 % | 68 / 66 % | 60 / 64 % | 52 / 59 % | 70 / 70 % | 71 / 70 % |
| SF Reif | 11 / 3 % (6 / 1 %) | 11 / 3 % | 23 / 7 % (14 / 3 %) | 12 / 3 % | 21 / 6 % (12 / 3 %) | 15 / 4 % (8 / 2 %) |
| SF Neuschnee (dicken-gew.) | 70 / 25 % | 67 / 22 % | 70 / 25 % | 73 / 24 % | 67 / 22 % | 67 / 22 % |
| SF BREAKABLE | 17 / 9 % | 25 / 13 % | 17 / 10 % | 17 / 10 % | 28 / 15 % | 29 / 15 % |
| SF MOIST | 37 / 7 % | 39 / 7 % | 39 / 7 % | 37 / 6 % | 42 / 8 % | 40 / 7 % |
| SF HARD | 45 / 13 % | 55 / 16 % | 43 / 13 % | 47 / 14 % | 56 / 16 % | 54 / 16 % |

(SF-Zeilen: Treffer / Fehlalarm alle Winter; in Klammern Prüfwinter, wo nötig.)

- **r5_holt_ogs löst den HS-Konflikt, erzeugt aber einen neuen beim Wasserwert:** Die HS stimmt jetzt an Stationen *und* Profilen,
  der Wasserwert steigt aber um 12 Punkte (Prüfwinter +19 Punkte) und die mittlere Dichte um 15 kg/m³. Das ist über der Toleranz
  (±10 %). Holtslag fügt Masse zu (mehr Ablagerung in stabilen Nächten, darum auch mehr Reif), die Höhe kommt aber nicht als
  lockerer Schnee dazu, sondern als zu dichter.
- **r5_schl_ogs** hält den Wasserwert (sogar leicht besser), verliert aber 2 cm HS an den Profilen und 3.2 cm im Prüfwinter an den Stationen (Grenzfall).
- **Grundbefund:** Schon die Basis hat bei fast richtiger HS +33 % Wasserwert (mittlere Dichte +39 kg/m³). Die Masse/Dichte-Kette (H3 Setzung,
  Niederschlagsfaktor ×1.2) ist das eigentliche Problem; jede Änderung, die HS über mehr Masse zurückgibt, verschlechtert den Wasserwert.

## Runde 6 an den Stationen (49045424420): Runde 5 + Neuschneedichte PAHAUT

| Kennzahl (alle Winter / Prüfwinter) | Basis | r5_holt_ogs | r5_schl_ogs | r6_holt_ogs_pah | r6_schl_ogs_pah |
|---|---|---|---|---|---|
| TSS Nacht klar + windstill | −3.4 / −1.9 | −2.0 / −0.9 | −1.6 / −0.5 | −2.0 / −0.9 | **−1.6 / −0.5** |
| HS Stationen | +4.0 / −6.3 | +5.3 / −3.0 | +0.4 / −9.5 | +5.3 / −3.7 | **+0.9 / −8.1** |
| Ausaperung (Tage) | +3.3 / −2.0 | +6.0 / +2.3 | +2.6 / −2.1 | +4.9 / +0.1 | **+2.1 / −3.3** |
| Neuschnee 24 h | +1.4 / −1.4 | +1.0 / −1.6 | +0.9 / −1.7 | −2.9 / −3.8 | −2.9 / −3.8 |
| Setzung 72 h | −0.6 / +1.3 | −0.6 / +1.3 | −0.7 / +1.1 | +2.8 / +3.7 | +2.7 / +3.6 |
| Albedo | +0.10 / +0.08 | +0.08 / +0.06 | +0.08 / +0.06 | +0.08 / +0.06 | +0.08 / +0.06 |
| Schmelzen 15–17 UTC (gem. 35 %) | 46 % | 48 % | 48 % | 49 % | 48 % |

- Beide r6-Varianten bestehen an den Stationen: alle Verschlechterungen innerhalb der Toleranz (HS ≤ 3 cm, Ausaperung ≤ 3 Tage).
  r6_schl_ogs_pah bleibt im Prüfwinter mit −8.1 cm (Basis −6.3) jetzt knapp innerhalb; PAHAUT gibt dort 1.4 cm zurück.
- Setzung 72 h +3.7 im Prüfwinter (Basis +1.3): 2.4 cm schlechter, innerhalb Toleranz, aber am Rand.

### Runde 6 an den Profilen (Profil-Lauf 49045456807, Auswertung 49059283297)

| Kennzahl (alle Winter / Prüfwinter) | Basis | PAHAUT | r5_holt_ogs | r5_schl_ogs | r6_holt_ogs_pah | **r6_schl_ogs_pah** |
|---|---|---|---|---|---|---|
| HS Profile (cm) | −1.5 / −5.8 | −1.0 / −4.7 | +0.3 / −2.4 | −3.5 / −7.4 | +1.2 / −1.9 | −3.5 / −7.5 |
| Wasserwert Modell / Profil | +0.33 / +0.21 | +0.32 / +0.19 | +0.46 / +0.39 | +0.31 / +0.16 | +0.37 / +0.28 | **+0.28 / +0.16** |
| mittlere Dichte (kg/m³) | +39 / +38 | +40 / +42 | +54 / +57 | +50 / +49 | +54 / +56 | +50 / +53 |
| Dichte 0–5 cm | −77 / −75 | −56 / −58 | −65 / −67 | −60 / −66 | −46 / −50 | **−42 / −50** |
| Dichte 20–50 cm | +46 / +41 | +40 / +35 | +56 / +49 | +59 / +54 | +51 / +47 | +53 / +49 |
| Oberfläche (°C) | −3.9 / −3.6 | −3.9 / −3.6 | −3.0 / −2.8 | −2.8 / −2.7 | −2.8 / −2.7 | **−2.7 / −2.6** |
| Gradient 0–20 cm (K/m) | −16.2 / −13.0 | −15.1 / −12.2 | −14.4 / −11.7 | −14.5 / −11.8 | −12.4 / −10.1 | −12.7 / −10.4 |
| erste harte Schicht: Tiefe (cm) | +8.6 / +8.7 | +6.2 / +6.1 | +5.6 / +5.3 | +5.3 / +5.4 | +3.0 / +3.2 | +3.2 / +3.5 |
| harte Schicht vorhanden: erkennt / Fehlalarm | 59 / 61 % | 52 / 59 % | 70 / 70 % | 71 / 70 % | 65 / 69 % | 66 / 68 % |
| SF Neuschnee (dicken-gew.) | 70 / 25 % | 73 / 24 % | 68 / 22 % | 67 / 22 % | 69 / 21 % | 69 / 21 % |
| SF Reif (Prüfwinter) | 11 / 3 % (6 / 1 %) | 12 / 3 % | 21 / 6 % (12 / 3 %) | 15 / 4 % (8 / 2 %) | 21 / 6 % (12 / 3 %) | 14 / 4 % (8 / 2 %) |
| SF MOIST | 37 / 7 % | 37 / 6 % | 43 / 8 % | 41 / 7 % | 42 / 7 % | 41 / 7 % |
| SF HARD | 45 / 13 % | 47 / 14 % | 56 / 16 % | 55 / 16 % | 58 / 18 % | 57 / 18 % |
| SF BREAKABLE | 17 / 9 % | 17 / 10 % | 28 / 15 % | 29 / 15 % | 28 / 17 % | 28 / 17 % |

- PAHAUT in der Kombination wirkt stärker als allein: Neuschnee oben −77 → −42 kg/m³, Kruste +8.6 → +3.2 cm, Gradient −16 → −13 K/m,
  und der Wasserwert der Holtslag-Variante fällt von +0.46 auf +0.37.

## Entscheid Phase 1 (Runde 6)

**Übernommen als neue Hindcast-Basis: `r6_schl_ogs_pah`**
(`ROUGHNESS_LENGTH = 0.01`, `MINIMUM_L_ELEMENT = 0.001`, `HEIGHT_NEW_ELEM = 0.002`, `ALBEDO_PARAMETERIZATION = SCHMUCKI_OGS`,
`ATMOSPHERIC_STABILITY = MO_SCHLOEGL_UNI`, `HN_DENSITY = PARAMETERIZED`, `HN_DENSITY_PARAMETERIZATION = PAHAUT`; Rest wie c_kt_p120).

Prüfung nach Übernahmeregel:

| Kette | erwartete Richtung, Prüfwinter | zweite Wahrheit | Ergebnis |
|---|---|---|---|
| H1 Nacht zu kalt | Stationen TSS klar+windstill −1.9 → −0.5 °C | Profile Oberfläche −3.6 → −2.6 °C, Gradient −13.0 → −10.4 K/m | **besser, bestätigt** |
| H3 Neuschnee zu locker | Profile 0–5 cm −75 → −50 kg/m³ | SF Neuschnee Treffer − Fehlalarm 45 → 49 Punkte (Prüfwinter) | **besser, bestätigt** |
| H4 Kruste zu tief | Profile +8.7 → +3.5 cm | SF HARD 53/15 → 61/18 %, BREAKABLE 18/9 → 28/17 % (Prüfwinter) | **besser, bestätigt** |
| H6 Albedo | Stationen +0.08 → +0.06 | SF MOIST 37/7 → 41/8 % | besser |
| H1 Reif | SF Reif 6/1 → 8/2 % | – | leicht besser |

Nebenwirkungen (Prüfwinter, Toleranz in Klammern):
- HS Stationen −6.3 → −8.1 cm (1.8 ≤ 3), HS Profile −5.8 → −7.5 cm (1.7 ≤ 3); über alle Winter Stationen +4.0 → +0.9 (besser).
- Ausaperung −2.0 → −3.3 Tage (1.3 ≤ 3). Wasserwert +0.21 → +0.16 (besser).
- Neuschnee 24 h −1.4 → −3.8 cm (2.4 ≤ 3), Setzung 72 h +1.3 → +3.6 cm (2.3 ≤ 3): **am Rand**.
- Mittlere Dichte +38 → +53 kg/m³ und Dichte 20–50 cm +41 → +49: schlechter. Keine feste Toleranz festgelegt; folgt rechnerisch
  aus tieferer HS bei fast gleicher Masse. Bleibt als offener Fehler 5 (Altschnee zu dicht).
- Harte Schicht vorhanden: Fehlalarm 62 → 71 % bei Erkennung 63 → 67 % (Treffer − Fehlalarm gleich).
- Schmelzen 15–17 UTC 46 → 48 % (gemessen 35 %): leicht schlechter.

**Warum nicht Holtslag (`r6_holt_ogs_pah`)?** Sie besteht die Regel ebenfalls (Wasserwert Prüfwinter +7 Punkte ≤ 10) und ist bei HS
(Profile −1.9 statt −7.5) und Reif (21 statt 14 %) besser. Sie holt die HS aber über zusätzliche Masse in ein Modell, das schon zu viel
Wasserwert hat (+0.28 statt +0.16 im Prüfwinter). Schlögl ist physikalisch konsistenter; Holtslag bleibt die Alternative, falls
Reif wichtiger ist als Wasserwert.

Offen: Altschnee zu dicht (Setzung), nur über SNOWPACK-Quellcode lösbar; Reif-Feuchteschwelle (s5_hoar_rh090) nicht ausgewertet.

## Runde 7 an den Stationen (49086915195): r6_schl_ogs_pah + Richards-Wassertransport

Vergleich gegen die übernommene Basis r6_schl_ogs_pah (alle Winter / Prüfwinter 2025/26):

| Kennzahl | r6_schl_ogs_pah | r7_rich | Toleranz | Urteil |
|---|---|---|---|---|
| Schneehöhe (cm) | +0.9 / −8.1 | −1.2 / −11.8 | ±3 cm | Prüfwinter −3.7 cm schlechter, **verletzt** |
| Ausaperung (Tage) | +2.1 / −3.3 | +1.0 / −4.9 | 3 Tage | Prüfwinter 1.6 Tage früher, im Rahmen, aber falsche Richtung |
| Schmelzen 18–20 UTC (gemessen 18–22 %) | 37 % | 43 % | – | schlechter (zu viel nasse Oberfläche abends) |
| Schmelzen 15–17 UTC (gemessen 35 %) | 49 % | 54 % | – | schlechter |
| Oberflächentemperatur Nacht klar + windstill | −1.6 / −0.5 | −2.3 / −1.2 | – | schlechter |
| Neuschnee 24 h, Setzung 72 h | unverändert | unverändert | – | – |

Richards hält das Wasser länger oben: die Oberfläche bleibt abends häufiger nass, die
Schneedecke verliert mehr Masse. Beides geht in die falsche Richtung. **Nicht übernommen**
(Stationen allein reichen für das Urteil; die Profile laufen noch für die Härte-Varianten).

### Runde 7 an den Profilen (Profil-Lauf 49086915279, Auswertung 49114886928)

Werte: alle Winter / Prüfwinter 2025/26. Oberflächen: Treffer / Fehlalarm.

| Kennzahl | r6_schl_ogs_pah | r7_rich | r7_hard_bel | r7_hard_asarc |
|---|---|---|---|---|
| Schneehöhe (cm) | −3.4 / −7.2 | −5.0 / −9.1 | = Basis | = Basis |
| Wasserwert Modell/Profil | +0.29 / +0.18 | +0.23 / +0.05 | = Basis | = Basis |
| mittlere Dichte (kg/m³) | +50 / +52 | +34 / +33 | = Basis | = Basis |
| Dichte 0–5 cm | −42 / −50 | −60 / −69 | = Basis | = Basis |
| Härte 0–5 / 10–20 / 20–50 cm (Stufen, alle) | −0.15 / −0.30 / −0.29 | −0.15 / −0.11 / −0.17 | +0.13 / +0.26 / +0.27 | +0.41 / +0.76 / +0.91 |
| Streuung Härte 20–50 cm | 0.87 | 0.95 | **0.73** | 1.04 |
| Tiefe erste harte Schicht (cm) | +3.1 / +3.4 | +3.3 / +3.6 | +2.5 / +2.6 | +2.0 / +1.3 (aber Fehlalarm 94 %) |
| nass oben im Profil: erkennt / Fehlalarm | 64 / 20 % | 60 / 16 % | = Basis | = Basis |
| SF MOIST | 41/7 · 42/8 | **50/10 · 50/10** | = Basis | = Basis |
| SF MOIST Süd | 32 % · 33 % | **46 % · 48 %** | = Basis | = Basis |
| SF HARD | 57/18 · 61/18 | 57/18 · 60/18 | 57/17 · 61/18 | 71/31 · 75/32 |
| SF BREAKABLE | 28/17 · 28/17 | 24/16 · 25/16 | 28/18 · 28/18 | 16/11 · 16/12 |
| SF Oberflächenreif | 14/4 · 8/2 | 10/3 · 6/2 | = Basis | = Basis |

**Härte-Parametrisierung** (BELLAIRE, ASARC) ist in SNOWPACK nur Diagnose: Masse, Dichte,
Temperatur und Kornform bleiben bitgleich. BELLAIRE kippt die Härte von leicht zu weich
auf leicht zu hart, bei etwas kleinerer Streuung in der Tiefe. ASARC ist deutlich zu hart.
Für die Oberflächenklassen bringt keine der beiden etwas: HARD und BREAKABLE bleiben bei
BELLAIRE gleich, ASARC verschiebt nur von BREAKABLE nach HARD (mehr Fehlalarm).
**Nicht übernommen.** Folgerung: die Härte-Fehler kommen nicht aus der Umrechnung, sondern
aus Dichte und Korn darunter.

**Richards** ist zwiespältig: bei den beobachteten Oberflächen erkennt es nass deutlich
besser (MOIST 41 → 50 % Treffer bei 7 → 10 % Fehlalarm, Südhänge 32 → 46 %), in beiden
Wintern. Gleichzeitig verliert es Schneehöhe (Prüfwinter −3.7 cm an den Stationen,
−1.9 cm an den Profilen), die Stationen zeigen abends zu oft nasse Oberfläche, und im
Profil sinkt «nass oben erkannt» von 64 auf 60 %. Nach der Regel (zweite Wahrheit
widerspricht, Schneehöhe ausserhalb Toleranz) **nicht übernommen**. Der Befund heisst aber:
die Nass-Information steckt im Wassertransport. Kandidat für ein späteres eigenes
Oberflächen-Modul (Feuchte der obersten Zentimeter getrennt vom Massenhaushalt).
