# Vorschlag: Pipeline Modell ↔ Schneeprofile ↔ gipfelbuch (Winter 2024/25 + 2025/26)

Ziel: Die Snowmapper-Modellkette (ERA5 → TopoPyScale → FSM) wird für zwei Winter nachgerechnet und
Schicht für Schicht verglichen mit

- **Schneeprofilen** (quantitativ: Dichte, Kornform F, Korngrösse E, Härte, Temperatur über der Höhe)
- **gipfelbuch-Berichten** (qualitativ: Schnee oben/unten, Freitext)

Annahme: Die gipfelbuch-Daten (`gipfelbuch.jsonl` aus diesem Scraper) und die Profile liegen schon vor.
Beides wird **nicht** ins Repo committet, denn das Repo ist öffentlich.

---

## 1. Wichtigster Punkt: Was das Modell überhaupt liefern kann

| Grösse | FSM (Snowmapper) | SNOWPACK (SLF) |
|---|---|---|
| Schneehöhe HS, SWE | ja | ja |
| Dichte pro Schicht | ja, aber nur **max. 3 Schichten** (FSM2: `Nsmax`, Default 3) | ja, beliebig viele Schichten |
| Temperatur, Flüssigwasser pro Schicht | ja | ja |
| Korngrösse | FSM2 mit `SGRAIN=2` (Kornradius) | ja (E) |
| **Kornform (ICSSG: PP, DF, RG, FC, DH, SH, MF, IF)** | **nein** | **ja** (F1/F2, Härte, Schwachschichten) |

FSM rechnet also keine Kornformen. Einen echten Vergleich auf Ebene der Kornformen gibt es deshalb nur auf zwei Wegen:

- **A. FSM + diagnostische Klasse** (billig): Aus FSM-Zustandsgrössen wird regelbasiert eine Klasse abgeleitet:
  Neuschnee < 72 h → PP/DF; Gradient > 10 K/m über mehrere Tage → FC/DH; LWC > 0 in der Vorgeschichte → MF;
  Wind > Schwelle während Schneefall → windgepresst (RG, hohe Dichte); sonst RG.
  Damit wird *Snowmapper so wie es ist* bewertet.
- **B. SNOWPACK mit demselben TopoPyScale-Forcing** (teurer): Liefert echte ICSSG-Kornformen und ist der
  Referenzpunkt dafür, was ein Schichtmodell mit diesem Forcing überhaupt erreichen kann.
  TopoPyScale kann SNOWPACK-SMET direkt exportieren (`topo_export.to_snowpack`).

**Empfehlung:** Beides am gleichen Punkt und mit identischem Forcing rechnen. Dann trennt sich sauber,
welcher Fehler vom Forcing kommt (zeigt sich in beiden Modellen) und welcher von der Modellphysik
(zeigt sich nur in FSM). SNOWPACK aus Kostengründen nur an den Profilpunkten, siehe Abschnitt 4.

### Hypothese: "FSM ist schlechter als SNOWPACK an virtuellen Hängen"

Diese Hypothese lässt sich nur sauber testen, wenn Modell und Antrieb getrennt variiert werden.
SNOWPACK an IMIS-Stationen (operationell beim SLF, inkl. virtueller Hänge N/O/S/W 38°) wird mit
*gemessenem* Wetter vor Ort angetrieben, Snowmapper dagegen mit heruntergerechnetem ERA5. Ein
Unterschied kann also vom Modell **oder** vom Antrieb kommen. Deshalb drei Läufe an denselben Orten:

| Lauf | Modell | Antrieb | beantwortet |
|---|---|---|---|
| L1 | FSM | ERA5 → TopoPyScale | Snowmapper wie es ist |
| L2 | SNOWPACK | ERA5 → TopoPyScale | L1 vs L2 = Unterschied durch das **Modell** |
| L3 | SNOWPACK | IMIS-Messungen (flach + 4 virtuelle Hänge 38°) | L2 vs L3 = Unterschied durch den **Antrieb** |

L3 braucht die IMIS-Zeitreihen der zwei Winter. Die öffentliche SLF-API liefert nur 7 Tage, die
Historie kommt über den SLF-Datenservice (Bestellung). Aufwand L3: ca. 130 Schneestationen × 5 Hänge
× 2 Winter × 20 s ÷ 4 Kerne ≈ **110 Runner-Minuten**.

## 1b. Was die vorhandenen Profile hergeben (Beispiel Oberalppass, 26.11.2026)

Die Profile liegen als gerenderte SLF-Profilgrafik vor: Kopf mit Ort, Höhe, Exposition/Neigung,
Koordinaten, HS, Lufttemperatur; pro Schicht Kornform F (z. B. `+(/)` = PP(DF), `□` = FC, `⍝` = FCxr),
Korngrösse E, Handhärte R, Schwachstellen-Sterne (Nieten), Temperaturprofil, Rammprofil, Rutschblock (RB4@21cm).

- **Dichte fehlt oft** (`Mittl. Dichte: --`). Hauptgrössen für den Vergleich sind deshalb
  **Kornform, Korngrösse, Handhärte, Temperaturprofil und HS**. Dichte nur, wo gemessen.
- Härte und Nieten rechnet nur SNOWPACK (Härte, `lemons`/Strukturindex), FSM nicht.
- Eingabe: bevorzugt CAAML/XML der Profile; PDF mit Textebene ist parsbar; reine Bilder (PNG)
  nur per Bilderkennung und deutlich fehleranfälliger.

## 2. Forcing: Reanalyse, nicht Forecast

- **ERA5** über Copernicus CDS (Single Levels + Pressure Levels, stündlich), Box Alpen
  ca. 45.6–48.0 N / 5.8–10.7 E, Zeitraum 2024-08-01 bis 2026-07-31. Das ist dieselbe Quelle wie im
  Archivteil von Snowmapper. Datenvolumen ca. 1–2 GB, einmal holen und im Actions-Cache ablegen
  (Repo-Limit 10 GB).
- DEM: swissALTI3D oder Copernicus DEM 30 m, nur Ausschnitte um die Punkte (Horizont, Sky View Factor).
- Ein Forecast-Vergleich (IFS) ist ein separates zweites Experiment und nicht Teil dieses Tests.

## 3. Pipeline (Stufen, jede mit Cache, damit wiederholbar und fortsetzbar)

```
 profile/*.caaml|csv ─┐
                      ├─▶ 1 normalize ─▶ 2 points ─▶ 3 era5 ─▶ 4 downscale ─▶ 5a FSM ──┐
 gipfelbuch.jsonl  ───┘        │           (dedup)     (CDS)   (TopoPyScale)  5b SNOWPACK┤
                               │                                                        ▼
                               └──────────────── obs_layers / obs_surface ───────▶ 6 compare ─▶ 7 report
```

1. **normalize** (`pipeline/normalize.py`)
   - Profile → `obs_layers.parquet`: `profile_id, datum, lat, lon, z, aspect, slope, hs,
     layer_top, layer_bottom, rho, F1, F2, E, hardness, T`.
     Lesbar sind CAAML v6 (SLF und lawis exportieren das) und eine einfache CSV.
   - gipfelbuch → `obs_surface.parquet`: Ort = Gipfelkoordinate (Name + Höhe gegen swissNAMES3D;
     ohne Treffer wird der Bericht verworfen und gezählt), `z_oben = hoehe_m`, `z_unten` = Startpunkt,
     falls im Text vorhanden, sonst nur die obere Angabe auswerten.
   - **Text → Klasse** regelbasiert (Wörterbuch + Regex über `schnee_oben`, `schnee_unten`, `beschreibung`),
     kein LLM. Beispiel-Mapping:

     | gipfelbuch | Klasse | ICSSG-Nähe |
     |---|---|---|
     | Pulver, Powder | `trocken_neu` | PP/DF, ρ < 150 |
     | Pressschnee, Triebschnee, windgepresst | `windgepresst` | RG, ρ 250–400 |
     | Harsch, Bruchharsch, Deckel | `kruste` | MF-cr / IF an der Oberfläche |
     | Firn, Sulz | `firn_nass_oberfl` | MF, LWC > 0 tagsüber |
     | nass, faul, sumpfig | `nass` | MF, durchfeuchtet |
     | Schwimmschnee, zuckrig | `kantig` | FC/DH |
     | Eis, vereist | `eis` | IF |

     Jede Zuordnung erhält einen Konfidenzwert. Unklare Berichte werden als `unklar` geführt und nicht verworfen.

2. **points**: Hier wird der grösste Teil der Rechenzeit gespart. Simuliert wird nicht pro Beobachtung,
   sondern **einmal pro Ort über beide Winter am Stück**. Danach wird an jedem Beobachtungsdatum ausgelesen.
   - Profile: exakter Ort, Exposition und Neigung (Messfelder wiederholen sich → Dedup über 50 m / 50 Hm).
   - gipfelbuch: Gipfel werden gebinnt auf (ERA5-Zelle × 100-m-Höhenband) × 4 Expositionen (N/O/S/W, 30°).
     Die Exposition ist im Bericht nicht angegeben. Deshalb laufen alle 4 Expositionen, und im
     Vergleich wird die Klasse jeder Exposition und die beste Übereinstimmung ausgewiesen.
3. **era5**: CDS-Request asynchron. Ein Job schickt den Request ab, ein späterer Job holt die Daten.
   So kostet die Warteschlange keine Runner-Minuten. Danach Cache.
4. **downscale**: TopoPyScale im Punktmodus (`sampling: method: points`). Ausgabe: FSM-Forcing und SMET für SNOWPACK.
5. **models**: Matrix-Jobs über Punkt-Chunks (je ca. 300 Punkte), jeweils 4 Prozesse pro Runner.
   - 5a FSM2 (dieselbe Physik-Konfiguration wie Snowmapper), stündlich, Ausgabe täglich 12 UTC: Schichten, HS, LWC, T.
   - 5b SNOWPACK, 15-min-Schritt, `.pro`-Ausgabe nur an Beobachtungsdaten (`PROF_DAYS_BETWEEN` / Zeitliste)
     → wenig I/O.
6. **compare** (`pipeline/compare.py`)
   - **Profile ↔ Modell, Schichten:** Modell- und Messprofil werden mit Dynamic Time Warping auf die
     relative Höhe ausgerichtet (Ansatz von Herla et al. 2021, *snowprofile alignment*), weil HS nie exakt
     übereinstimmt.
     Kennzahlen: HS-Bias/RMSE; Dichte-RMSE pro ausgerichteter Schicht; Kornform-Übereinstimmung mit
     ICSSG-Ähnlichkeitsmatrix (Lehning et al. 2001); Treffer/Fehlalarm für persistente Schwachschichten
     (FC/DH/SH) und Krusten (MF/IF); Korngrösse E.
     Für FSM nur auf 3 Schichten plus diagnostische Klasse.
   - **gipfelbuch ↔ Modell, Oberfläche:** Klasse der obersten ~10 cm im Modell am Berichtsdatum (Mittag)
     gegen die Textklasse. Ausgabe: Konfusionsmatrix, Cohen's κ, getrennt nach Monat, Höhenband und
     oben/unten. Als Baseline dient die Klimatologie (häufigste Klasse je Monat und Höhe). Das Modell
     muss besser sein als diese Baseline.
7. **report**: `report.md` + CSV der Kennzahlen als Workflow-Artefakt. Nur aggregierte Zahlen, keine
   Rohberichte, weil das Repo öffentlich ist.

## 4. Rechenaufwand (GitHub Actions, `ubuntu-latest` = 4 vCPU)

**Status der Zahlen:** Die Laufzeiten pro Punkt sind **nicht gemessen**. Ein Build von FSM2 und SNOWPACK
war in der Session, in der dieser Vorschlag entstand, nicht möglich. Es sind Erfahrungswerte:
FSM ≈ 1 s pro Punkt für 2 Jahre stündlich, SNOWPACK ≈ 20 s pro Punkt und Winter bei 15-min-Schritt
(Spannweite ×0.5 bis ×2), TopoPyScale ≈ 2 s pro Punkt für 2 Jahre. Der Pilot misst sie und ersetzt diese Annahmen.

Mengengerüst (Annahme, bitte mit deinen Zahlen ersetzen):
2 000 Profile → ca. 1 600 Profilorte; ca. 10 000 gipfelbuch-Skitouren → ca. 800 Gipfel-Bins × 4 Expositionen
= 3 200 Punkte, plus ca. 800 Punkte für "unten" → **ca. 5 600 Simulationspunkte**.

### Pilot (der "Test"): Region Davos/Mittelbünden, Winter 2025/26
ca. 150 Profile + 300 gipfelbuch-Berichte → ca. 250 Punkte, FSM + SNOWPACK an allen Punkten.

| Schritt | Runner-Minuten |
|---|---|
| Setup + Build MeteoIO/SNOWPACK/FSM2 (danach gecacht) | 20 |
| ERA5 kleine Box, 1 Winter (asynchron; nur Download) | 10–30 |
| TopoPyScale 250 Punkte + DEM-Ausschnitte | 10 |
| FSM2 250 Punkte | 2 |
| SNOWPACK 250 × 20 s ÷ 4 Kerne | 21 |
| normalize + compare + report | 10 |
| **Summe Pilot** | **≈ 75–95 Runner-Minuten**, 1 Workflow-Lauf, ca. 1 h Laufzeit |

### Vollauf: 2 Winter, ganze Schweiz

| Variante | FSM | SNOWPACK | Summe Runner-Minuten |
|---|---|---|---|
| nur FSM (diagnostische Klassen) | 5 600 Punkte | – | **≈ 300** |
| **empfohlen:** FSM überall, SNOWPACK an Profilorten | 5 600 | 1 600 | **≈ 600** (300–900) |
| SNOWPACK überall | 5 600 | 5 600 | **≈ 1 250** (700–2 300) |

Aufschlüsselung der empfohlenen Variante: Setup 75 (20 Matrix-Jobs à ~3 min + Build), ERA5 ~90 (einmalig),
TopoPyScale ~70, FSM ~25, SNOWPACK 1 600 × 40 s ÷ 4 ≈ 270, compare/report ~30.

**Kosten:** Das Repo ist **öffentlich**. Auf Standard-Runnern sind Actions-Minuten für öffentliche Repos
kostenlos und nicht kontingentiert. Relevant sind nur die Limits: 6 h pro Job, 20 parallele Jobs
(Free-Plan) und 10 GB Cache. Wäre das Repo privat (Free-Plan: 2 000 min/Monat), würde der Pilot ca. 5 %
davon brauchen und der empfohlene Vollauf ca. 30 %.

## 5. Daten in Actions, ohne sie öffentlich zu machen

- Eingaben (gipfelbuch-DB, Profile) nicht ins Repo und nicht als Artefakt hochladen.
  Optionen: (a) gipfelbuch-DB kommt aus dem bestehenden Scrape-Cache (`gipfelbuch-db-*`), Profile
  verschlüsselt als Release-Asset bzw. Download mit Secret-Token; (b) privates Daten-Repo und Checkout mit Deploy-Key.
- Workflow-Artefakte eines öffentlichen Repos sind für alle eingeloggten GitHub-User lesbar.
  Deshalb nur aggregierte Kennzahlen hochladen.
- Secrets: `CDSAPI_KEY` (Copernicus), ggf. `PROFILE_DATA_TOKEN`.

## 6. Nächste Schritte

1. Format deiner Profildaten festlegen (CAAML oder CSV, welche Felder).
2. CDS-Key als Secret anlegen.
3. Pilot-Workflow `.github/workflows/model-compare.yml` (`workflow_dispatch`, Inputs: Region, Winter,
   `snowpack: true/false`) plus `pipeline/`-Module bauen.
4. Pilot laufen lassen → gemessene Zeiten pro Punkt in Abschnitt 4 eintragen und dann über den Vollauf entscheiden.
