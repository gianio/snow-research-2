# snow-research-2

Gedrosselter, inkrementeller Scraper für die Verhältnisberichte (Skitouren) von gipfelbuch.ch,
als Trainingsdaten für Snow-Mapper. Die robots.txt der Seite erlaubt das Crawling; der Scraper
identifiziert sich offen per User-Agent und hält sich an feste Limits.

**Daten gehören den Autoren und werden nicht in dieses Repo committet.**

## Drosselung
- ein Request zur Zeit, mindestens `--delay` Sekunden Abstand (Default 4 s, Minimum 1 s)
- 429/503: `Retry-After` wird respektiert, sonst 60 s, 120 s, 240 s … ; nach 5 Versuchen Abbruch
- Budgets pro Lauf: `--max-requests`, `--max-minutes`, `--max-details`
- abgebrochene Läufe sind fortsetzbar (offene Detailseiten bleiben `details_fetched=0`)

## Lokal: letzte 2 Jahre holen
```bash
pip install -r requirements.txt
export GIPFELBUCH_CONTACT="deine@mail.ch"

# 1) Liste bis zum Stichtag (ca. 10-20 min)
python gipfelbuch_scraper.py --since 2024-11-01 --no-details

# 2) Detailseiten (Schnee oben/unten, Volltext) - Nachtlauf, beliebig oft fortsetzbar
python gipfelbuch_scraper.py --details-only --max-minutes 480

# falls ältere Läufe Sperrseiten als "geholt" markiert haben: wieder öffnen, dann 2) erneut
python gipfelbuch_scraper.py --reset-empty-details

# 3) Export
python gipfelbuch_scraper.py --export gipfelbuch.jsonl
```

## Lokal mit Login (volle Detailseiten)
Ohne Anmeldung zeigt gipfelbuch nur ca. 5 Detailseiten, danach eine Login-Seite. Mit `--login`
meldet sich der Scraper mit deinem eigenen Konto an. Das Passwort wird abgefragt (nicht in der
Shell-History) oder aus `GIPFELBUCH_PASSWORD` gelesen. Drosselung und Budgets bleiben gleich.

```bash
pip install -r requirements.txt
export GIPFELBUCH_CONTACT="deine@mail.ch"     # für den User-Agent
export GIPFELBUCH_EMAIL="deine@mail.ch"       # Login

# leere Detailseiten aus früheren Läufen wieder öffnen
python gipfelbuch_scraper.py --db data/gipfelbuch.db --reset-empty-details

# Details angemeldet nachholen (fortsetzbar, ca. 6 h für ~5300 Berichte bei 4 s)
python gipfelbuch_scraper.py --db data/gipfelbuch.db --login --details-only --max-minutes 480

python gipfelbuch_scraper.py --db data/gipfelbuch.db --export data/gipfelbuch.jsonl
```
Kommt trotz Login eine leere Seite, meldet er sich einmal neu an. Nach 3 leeren Seiten in Folge
bricht er ab (nichts wird als geholt markiert). Bitte vorher klären, ob gipfelbuch.ch mit dem
automatisierten Abruf über ein Konto einverstanden ist.

## GitHub Action
`.github/workflows/scrape.yml` läuft täglich um 02:17 UTC (60 min Budget, holt nur Neues und
arbeitet offene Detailseiten ab). Manuell über *Actions → gipfelbuch scrape → Run workflow*
mit `since` für einen Backfill. Secret `GIPFELBUCH_CONTACT` mit deiner Mail anlegen.
Die DB liegt nur im Actions-Cache.

## Modellvergleich (Vorschlag)
Siehe [docs/pipeline_modellvergleich.md](docs/pipeline_modellvergleich.md).

## Validierung gegen SLF-Profile (`hindcast/`)
Rechnet snow-mapper-v17 / Variant A für die Winter 2024/25 und 2025/26 an den Hängen nach, an denen
SLF-Beobachterprofile liegen, und vergleicht Schicht für Schicht: Kornform, Handhärte, Korngrösse,
Dichte, Schneehöhe, Schwachschichten, Krusten, Oberflächenklasse.

| Datei | Aufgabe |
|---|---|
| `hindcast/control.json` | **Kontrollfile**: Winter, Subregionen, Modell-Commit, Limits. Ändern + pushen startet den Lauf |
| `sds_profiles.py` | SLF-Profile holen (PDF, Cache) und lesen; schreibt Profile (JSONL), Schichttabelle (CSV), Kontrollzahlen |
| `run_model.py` | Profile → virtuelle Hänge, Antrieb wie im Modell, ein SNOWPACK-Lauf pro Hang ab 1.9. |
| `compare.py` | Kennzahlen pro Profil (`rows.csv`) und Bericht (`report.md`) |
| `dashboard.py` | Dashboard (`dashboard.html`) mit Filtern, Diagrammen und Kontrollteil |
| `datafile.py` | Profildaten-Datei ver-/entschlüsseln |

Workflow *Validierung gegen SLF-Profile*: Profile pro Winter parallel, dann Modell pro Winter × Subregion
parallel (14 Jobs), dann Bericht + Dashboard (Artefakt `dashboard`).

**Experimente** (`hindcast/experiments/`): Bausteine, die eine ausgecheckte Kopie des Modells gezielt ändern
(`apply.py`, Liste in `experiments.json`). Im Kontrollfile unter `"experiments"` auswählen; alle laufen auf
denselben, einmal geholten Wetterdaten (Job `forcing`, Cache) und werden im Dashboard nebeneinander gezeigt.

| Experiment | Änderung |
|---|---|
| `baseline` | Modell unverändert |
| `ilwr_cloud` | Langwellige Einstrahlung aus der Bewölkung des Wettermodells statt aus der Sonnenstrahlung geschätzt |
| `wind_high` | über 2000 m Wind für SNOWPACK teilweise aus dem 700-hPa-Wind |
| `ilwr_wind` | beides |
| `ilwr_damped` | wie `ilwr_cloud`, Wolkenwirkung auf 60 % gedämpft |
| `hn_pahaut` | Neuschnee-Dichte nach Pahaut statt LEHNING_NEW (dichter) |
| `soil_flux_off` | ohne Bodenwärmestrom |
| `forcing_d2` | Antrieb nur ICON-D2 (holt eigene Wetterdaten) |
| `forcing_era5` | Antrieb nur ERA5 (holt eigene Wetterdaten) |

Was sich bewährt, wird als normaler Commit ins Modell-Repo übernommen.

**Welche Winter:** `"seasons": "auto"` prüft für jeden Winter im `season_range`, ob das Open-Meteo-Archiv
das Wettermodell aus `min_forcing` (z. B. `icon_d2`) im Dezember und Februar liefert, und rechnet nur
diese. Mit `min_forcing` ist der ERA5-Rückfall abgeschaltet (Baustein `no_era5`): Wetterpunkte ohne
ICON-Daten fallen weg, statt mit 25-km-Daten gerechnet zu werden. Die Prüfung steht in der
Job-Zusammenfassung des Setup-Jobs.

**Profildaten-Datei**: Mit dem Repo-Secret `PROFILE_DATA_KEY` (beliebiges langes Passwort) legt jeder
Profil-Job das Artefakt `schneeprofile-<winter>-verschluesselt` ab (JSONL + Schicht-CSV). Entschlüsseln:
```bash
pip install cryptography
python hindcast/datafile.py decrypt schneeprofile_2025.tar.gz.enc schneeprofile_2025.tar.gz
tar -xzf schneeprofile_2025.tar.gz
```
Ohne Secret bleiben die Profildaten nur im Actions-Cache. Lokal geht es auch direkt:
`python hindcast/sds_profiles.py --model-dir ../snow-mapper-v17 --start 2025-09-01 --end 2026-07-01 --out profiles.jsonl --layers-csv profile_layers.csv`

## ML-Pilot (`hindcast/ml_pilot.py`, Workflow *ML-Pilot Kornform*)
Lernt aus SNOWPACK-Schichten die beobachtete Kornform (pro Schicht, über die Schicht-Ausrichtung
zugeordnet) und die Oberflächenklasse (pro Profil). Verfahren: Random Forest (scikit-learn) und
Gradient Boosting (LightGBM). Training auf einem Winter, Test auf dem anderen; Messlatten sind
SNOWPACK allein und die Klimatologie. Gesteuert durch `hindcast/ml_control.json` (Quelllauf der
Modellprofile, Winter, Training/Test). Ergebnis: Job-Zusammenfassung und Artefakt `ml-pilot`.

## Tests
`python -m pytest tests` (offline, ohne Requests an die Seite)

## Schneeklassen-Engine gegen die beobachteten Schneeoberflächen (`hindcast/snowclass_check.py`)
Rechnet die Regelwerk-Engine `snowclass` aus snow-mapper-v17 an jeder beobachteten Schneeoberfläche
(SF, SLF Pro «Schneeoberfläche – Beschaffenheit», Nord / Süd / flach) nach: je Meldung und Exposition
ein passender Hang (35° Nord, 35° Süd, eben) in einem 1-km-Ausschnitt mit 50 m, gemessenes
MeteoSwiss-Wetter ab 1. September, Stationen automatisch je Ort. Verglichen wird die Klasse des
Regelwerks mit der beobachteten Kategorie (streng, grosszügig, grob), dazu Verwechslungstabelle und
Treffer pro Regel.

Die Erweiterungen dafür (Lauf an vielen Orten, Stationsdaten für Vorjahre) liegen hier in
`hindcast/snowclass_ext/`, nicht im App-Repo; aus snow-mapper-v17 wird nur die Engine gelesen
(`model_ref` im Kontrollfile).

Workflow *Schneeklassen-Engine gegen SF-Oberflächen* (`.github/workflows/snowclass-check.yml`),
gesteuert durch `hindcast/snowclass_control.json`. Die Meldungen kommen nur aus den Secrets `SF1..`
und bleiben im Runner; Ergebnisse je Meldung gehen nur verschlüsselt (`PROFILE_DATA_KEY`) zwischen
den Jobs. Öffentlich ist nur der Bericht mit zusammengefassten Zahlen (Artefakt `snowclass-sf-bericht`,
auch in der Job-Übersicht).
