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
