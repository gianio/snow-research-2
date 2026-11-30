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

## GitHub Action
`.github/workflows/scrape.yml` läuft täglich um 02:17 UTC (60 min Budget, holt nur Neues und
arbeitet offene Detailseiten ab). Manuell über *Actions → gipfelbuch scrape → Run workflow*
mit `since` für einen Backfill. Secret `GIPFELBUCH_CONTACT` mit deiner Mail anlegen.
Die DB liegt nur im Actions-Cache.

## Modellvergleich (Vorschlag)
Siehe [docs/pipeline_modellvergleich.md](docs/pipeline_modellvergleich.md).

## Tests
`python -m pytest tests` (offline, ohne Requests an die Seite)
