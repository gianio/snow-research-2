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
