# Vorschlag: Hindcast-Vergleich snow-mapper-v17 (Variant A) ↔ SLF-Profile ↔ gipfelbuch

Ziel: Das eigene Modell **snow-mapper-v17, Variant A** wird für die Winter **2024/25 und 2025/26**
nachgerechnet und verglichen mit

- **SLF-Beobachterprofilen** (quantitativ, Schicht für Schicht: Kornform, Korngrösse, Handhärte,
  Feuchte, Temperatur, HS, Dichte wo gemessen)
- **gipfelbuch-Berichten** (qualitativ: Oberflächentyp aus "Schnee oben/unten" und Freitext)

> Frühere Fassungen dieses Dokuments gingen vom Zentralasien-Snowmapper (ERA5 → TopoPyScale → FSM) aus.
> Das ist nicht das Modell, um das es geht, und ist hiermit ersetzt.

## 1. Was Variant A ist (Stand `snow-mapper-v17@6f11e66`)

- **SNOWPACK** (SLF) an virtuellen Hängen: ca. 135 Wetterpunkte (~15 km) × Höhenbänder 600–3300 m
  (300 m) × 8 Expositionen × Neigung 0/20/38/45° → ca. 14 000 SNOWPACK-Läufe.
- **Antrieb**: Open-Meteo, Modelle gespleisst ICON-CH1 → ICON-CH2 → ICON-D2 (für vergangene Daten
  über die *Historical-Forecast*-API), ERA5-Archiv nur als letzter Rückfall; live zusätzlich das
  eigene MeteoSchweiz-OGD-Archiv. Temperatur pro Band über das Druckflächenprofil.
- **Eine Schneedecke pro Saison** ab 1. September; `variant-a-season.yml` baut eine Saison in
  Monatsschritten nach (`run_variant_a.py --advance-only --season-replay`).
- **Schon vorhanden und wiederverwendbar**:
  `variant_a/slf_profiles.py` (Holen und Parsen der SLF-Profile), `variant_a/community.py`
  (Zuordnung Bericht → virtueller Hang), `variant_a/classify.py` (18+5 Skiqualitäts-Klassen),
  `variant_a/imis.py` / `drift.py` (HS-Abgleich mit IMIS).

## 2. Welche Wetterdaten für den Hindcast?

**Dieselben wie im Live-Betrieb: Open-Meteo Historical Forecast (ICON-CH1/CH2/D2), ERA5 nur für Lücken.**

Live ist der Antrieb der Vergangenheit eine Kette kurzer ICON-Prognosen, also fast eine Analyse.
Die Historical-Forecast-API liefert genau diese Art Daten für vergangene Tage. Ein ERA5-Hindcast
(25 km, glättet orographischen Niederschlag) würde ein anderes Modell-Setup testen als das, was
die App zeigt.

Einschränkungen:
- Ältere Tage sind nicht für jedes Modell verfügbar, deshalb ändert sich der Mix über zwei Jahre.
  Der Forcing-Log (`model_label`, `notes`) wird pro Punkt mitgeschrieben und im Report nach Quelle
  aufgeschlüsselt.
- Für eine kommerzielle App gelten die Open-Meteo-Lizenzbedingungen (siehe
  `docs/wetterarchiv-meteoschweiz.md` im Modell-Repo). Ein interner Hindcast zur Validierung ist
  davon getrennt zu sehen.

## 3. Beobachtungen

### SLF-Profile (getestet)
- Quelle wie in `slf_profiles.py`: `snow-maps-sds.slf.ch/public/sds/map/SDS7D/v2/<datum>/geojson`
  (Profile der 7 Tage bis Datum) und `…/profile/v2/<id>/de/pdf`.
- **Historie reicht mindestens bis Januar 2024 zurück** (getestet: 15.12.2024 → 48, 15.02.2025 → 64,
  15.01.2024 → 77 Profile pro 7-Tage-Fenster). Erwartet: **ca. 3 000–4 000 Profile** für beide Winter.
- Nur PDF (ca. 340 kB, mit Textebene). JSON/CAAML gibt es an diesem Endpunkt nicht (404).
  Der bestehende Parser liest Kopf, Schichten (Kornform aus dem IACS-Symbolfont, Grösse, Härte,
  Feuchte) und Schichthöhen aus dem Härtepolygon.
- Dichte ist oft nicht gemessen (`Mittl. Dichte: --`). Hauptgrössen sind deshalb Kornform,
  Korngrösse, Handhärte, Feuchte, Temperatur und HS.

### gipfelbuch
- Stand der gelieferten DB: 5 280 Skitouren (Okt 2024 – Nov 2026). Detailseiten fehlen bei 5 267
  (Scraper-Fehler, behoben). Nachholen mit `--reset-empty-details` und dann
  `--details-only` (ca. 6 h bei 4 s Abstand).
- Ort: Gipfelname + Höhe → swissNAMES3D; 613 Berichte haben GPS.
- Klassen aus Text (regelbasiert) in den Kategorien von `community.py`/`slf_profiles.py`:
  `powder, crust, wet, hard, faceted, thin, none` (+ `drift`, `scoured`).
- Exposition fehlt meist. Deshalb wird über die 8 Expositionen des Bandes ausgewertet (Treffer an
  irgendeiner / an der Mehrheit) bzw. aus dem Routentext gelesen ("Nordhang", "Südflanke").

## 4. Pipeline

```
 A  sds-fetch      SLF-Metadaten + PDFs 2024-09-01..2026-07-01  -> Cache (einmalig)
 B  parse          PDFs -> obs_profiles.parquet (slf_profiles.parse)
 C  gb-normalize   gipfelbuch.db -> obs_surface.parquet (Ort, Höhe, Klasse, Konfidenz)
 D  targets        jede Beobachtung -> (Wetterpunkt, Band, Exposition, Neigung, Zeit)   [community.match]
 E  replay         pro Winter x Subregion: Season-Replay ab 1.9., nach jedem 30-Tage-Schritt
                   nur die Ziel-Läufe zu den Ziel-Zeiten aus den .pro ziehen, Rest löschen
 F  compare        Schicht- und Oberflächenvergleich, Kennzahlen
 G  report         report.md + CSV (nur Aggregate)
```

**Effizienz:**
- **E1. Nur ein Lauf pro Saison:** Jeder virtuelle Hang wird einmal durchgerechnet. Danach wird zu
  allen Beobachtungszeiten ausgelesen.
- **E2. Parallel nach Subregion und Winter:** Die Winter sind unabhängig, weil jeder am 1.9. auf
  blankem Boden startet. Die Subregionen laufen getrennt (`--only-tile`).
- **E3. Wenig Speicher:** Die `.pro` werden pro Schritt ausgedünnt (nur Ziel-Hang × Ziel-Zeit).
  Sonst wären es bei 14 000 Läufen × 600 Tagen mehrere zehn GB.
- **E4. Nur Hänge mit Beobachtung (optional):** Hänge ohne Beobachtung werden weggelassen. Das
  spart etwa 50–70 % SNOWPACK-Zeit, aber dann gibt es für diese Hänge keine Karte.

**Vergleich (F):**
- Profil ↔ Modell-Schichten:
  - Profile werden per DTW auf die relative Höhe ausgerichtet (Herla et al. 2021), weil HS nie exakt
    passt.
  - Gemessen werden: HS-Bias/MAE; Kornform-Übereinstimmung mit ICSSG-Ähnlichkeitsmatrix
    (Lehning et al. 2001); Handhärte-Fehler pro Schicht; Treffer/Fehlalarm für persistente
    Schwachschichten (FC/DH/SH) und Krusten (MF-cr/IF); Feuchte; Dichte, wo gemessen.
  - Auswertung getrennt nach Monat, Höhenband, Exposition und Antriebsquelle.
- Oberfläche (Profile **und** gipfelbuch):
  - Konfusionsmatrix und Trefferquote pro Kategorie, Cohen's κ.
  - Baseline ist die Klimatologie (häufigste Klasse je Monat und Höhe). Das Modell muss besser sein.

## 5. Ausführung und Daten

- Workflow in **diesem** Repo (`snow-research-2`), der `gianio/snow-mapper-v17` auf einem festen
  Commit auscheckt (öffentlich, kein Token nötig) und dessen SNOWPACK-Build-Cache-Schritt übernimmt.
- Die gipfelbuch-DB liegt bereits im Actions-Cache dieses Repos (`gipfelbuch-db-*`, Scrape-Workflow).
  Die SLF-PDFs kommen ebenfalls in den Cache (ca. 1–1.5 GB) oder nach R2.
- Rohdaten (Berichte, Profile) werden nie als Artefakt hochgeladen, nur Kennzahlen. Artefakte
  öffentlicher Repos sind für alle eingeloggten GitHub-Nutzer lesbar.

## 6. Compute-Minuten (GitHub `ubuntu-latest`, 4 vCPU)

Basis: Die Kommentarzeile in `variant-a-season.yml` nennt **ca. 50 s SNOWPACK pro simulierten Tag
für die nationale Matrix**. Ich habe sie nicht selbst gemessen (der verlinkte Run war von hier aus
nicht lesbar). Eine Saison 1.9.–30.6. ≈ 303 Tage.

### Test (Pilot): 1 Winter (2025/26), 1 Subregion (z. B. Mittelbünden/Davos)
| Schritt | Runner-Min. |
|---|---|
| Setup (SNOWPACK aus Cache, DEM, pip) | 5 |
| Forcing ca. 20 Wetterpunkte, 10 Monate | 5–10 |
| SNOWPACK: 50 s/Tag × 20/135 Punkte × 303 Tage | ≈ 37 |
| SLF-Profile der Region (ca. 300–500 PDFs, 1 s Abstand) + Parsen | 10–15 |
| gipfelbuch-Normalisierung + Matching + Vergleich + Report | 5–10 |
| **Summe** | **≈ 60–75** (ein Lauf, ca. 1 h) |

### Vollauf: 2 Winter, ganze Schweiz
| Schritt | Runner-Min. |
|---|---|
| SNOWPACK: 2 × 303 Tage × 50 s | ≈ 505 |
| Forcing 135 Punkte × 2 Winter | 40–80 |
| Setup, 14 Jobs (7 Subregionen × 2 Winter) à ca. 5 | 70 |
| SLF-PDFs ca. 3 500 (einmalig) + Parsen | 90–150 |
| Matching, Vergleich, Report | 20 |
| **Summe** | **≈ 750–850** (Spanne 600–1 100); mit E4 ca. 450 |

Laufzeit: Bei 14 parallelen Jobs dauert der Vollauf ca. 1–1.5 h. Ohne Aufteilen nach Subregion
wäre es ein Job pro Winter mit ca. 4.5 h, knapp unter dem 6-h-Limit.

**Kosten:** Beide Repos sind öffentlich. Standard-Runner sind dort kostenlos. Limits: 6 h/Job,
20 parallele Jobs, 10 GB Cache. Bei einem privaten Repo (Free-Plan 2 000 Min./Monat) bräuchte der
Pilot ca. 3–4 % des Kontingents und der Vollauf ca. 40 %.

**Zusätzlich:** Das Nachholen der gipfelbuch-Details (ca. 6 h) läuft über den bestehenden
Scrape-Workflow, in Tagesbudgets oder lokal.

## 7. Offene Punkte

1. Die Zahl "50 s pro Tag" mit dem `[timing]`-Output eines echten Season-Replays bestätigen.
2. `--only-tile` filtert im Live-/Replay-Pfad bereits die Wetterpunkte (`run_variant_a.py:320`). Neu im
   Modell-Repo braucht es nur das Ausdünnen der `.pro` auf Ziel-Hang × Ziel-Zeit (E3).
3. Wie weit zurück die Historical-Forecast-API ICON-CH1/CH2 liefert, im Pilot pro Monat ausweisen.
4. gipfelbuch-Details nachholen (siehe oben).
