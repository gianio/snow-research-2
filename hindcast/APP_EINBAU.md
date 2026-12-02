# Oberflächen-Korrektur (Random Forest) in snow-mapper-v17 einbauen

Stand: Modell trainiert auf den Wintern 2022/23–2025/26 (3,713 SLF-Profile mit Oberflächenklasse),
Lauf [46963110398](https://github.com/gianio/snow-research-2/actions/runs/46963110398), Artefakt `ml-pilot`.

## Was es bringt (jeder Winter einmal Test, Kalibrierung nur aus den übrigen Wintern)

| | Treffer | balanc. Treffer | hart erkannt | Harsch erkannt | nass erkannt |
|---|---|---|---|---|---|
| App-Label heute (`assess_ski_quality`) | 45 % | 0.29 | 0 % | 25 % | 30 % |
| App + Random Forest, kalibriert | 49 % | 0.36 | 13 % | 43 % | 43 % |

Die Wahrscheinlichkeiten sind kalibriert: angezeigte 55 % stimmen in 57 % der Fälle, 75 % in 76 %.
Reines Python rechnet wie scikit-learn (grösste Abweichung 8e-7, gleiche Klasse in 100 %).

## Dateien

1. Artefakt `ml-pilot` des Laufs oben herunterladen (Actions-Seite, unten „Artifacts“).
2. `surface_rf_app.py` -> `variant_a/surface_rf.py`
3. `surface_rf_raw.json.gz` -> `variant_a/data/surface_rf.json.gz`
   (`surface_rf_fixed.json.gz` nur, falls du das Härte-Vorzeichen in `classify.py` korrigierst, siehe unten.)

## Code-Änderungen (4 Stellen)

### 1. `variant_a/classify.py` – Temperatur, Alter und Härte mitlesen

```python
CODES_NEEDED = {"0501", "0502", "0503", "0505", "0506", "0508", "0509", "0512", "0513", "0515", "0534"}
```

**Wichtig: 0534 (Härte).** Der Zweig für 0534 steht schon in `parse_pro`, wird aber nie erreicht,
weil 0534 in `CODES_NEEDED` fehlt – die App rechnet heute mit Härte 0. Das Modell wurde mit der
echten (negativen) Härte trainiert; ohne 0534 bekäme es in der App andere Eingaben als im Training.
Am App-Label ändert das Einlesen nichts: Wegen des Vorzeichens (siehe unten) greift `hard > 0` weiterhin nie.

und in `parse_pro` neben den anderen Zweigen:

```python
                elif code == "0503":
                    current["temp"] = arr[:current.get("n", n)]
                elif code == "0505":
                    current["age"] = arr[:current.get("n", n)]
```

Im Training fehlte 0515 (Eisanteil, Default 0). In der App ist er da; das betrifft nur das
seltene Label `ice` und ist vernachlässigbar.

### 2. `variant_a/gridding.py` – sieben neue Metriken

```python
from .surface_rf import CLASSES as RF_CLASSES
METS = [ ...wie bisher..., "powder_facet"] + [f"rf_{c}" for c in RF_CLASSES]
```

Die Wahrscheinlichkeiten werden dann wie jede andere Metrik auf das Gitter bzw. die Pakete
übertragen (Mittel von Wahrscheinlichkeiten ist wieder eine Wahrscheinlichkeit).

### 3. `variant_a/matrix.py` – je Zeitschritt rechnen

Hang-Lage an den Worker mitgeben (`run_matrix`, Aufbau von `jobs`):

```python
    jobs = [(str(ini_dir / f"{r['id']}.ini"), end, layer_ts, prof_ts,
             (r["elev"], r["slope"], r["aspect"])) for r in runs]
```

`_run_and_digest`:

```python
    ini, end, layer_ts, prof_ts = args[:4]
    site = args[4] if len(args) > 4 else None
    ...
            out = _digest(pro[0], layer_ts, prof_ts, site) if pro else None
```

`_digest`:

```python
_RF = None


def _rf_model():
    global _RF
    if _RF is None:
        from . import surface_rf
        p = config.DATA_DIR / "surface_rf.json.gz"      # bzw. Pfad, wo die Datei liegt
        _RF = surface_rf.load(p) if p.exists() else False
    return _RF


def _digest(pro_path, layer_ts, prof_ts, site=None):
    ...
    rf = _rf_model() if site else None
    for i, dt in enumerate(layer_ts):
        t = near(dt)
        q = classify.assess_ski_quality(t)
        if rf:
            from . import surface_rf
            _, proba = surface_rf.predict(rf, t, q, site[0], site[1], site[2], dt.month)
            q.update({f"rf_{c}": v for c, v in proba.items()})
        met[i] = [q.get(k, 0.0) for k in METS]
```

Rechenzeit: rund 1 ms pro Hang und Zeitschritt (200 Bäume, reines Python). Bei 14,000 Hängen
und z. B. 30 Zeitschritten sind das etwa 7 min CPU, verteilt auf die Worker.

### 4. `variant_a/export.py` – an die App ausliefern

```python
PACK_METS = [ ...wie bisher...,
    ("rf_powder", 255.0), ("rf_crust", 255.0), ("rf_wet", 255.0), ("rf_hard", 255.0),
    ("rf_faceted", 255.0), ("rf_thin", 255.0), ("rf_none", 255.0),
]
```

Der Index (`mets`, `mul`) nennt die neuen Felder; das Frontend liest sie über den Namen.
Ein Byte je Klasse reicht (Auflösung 0.4 %).

## Anzeige im Frontend (Vorschlag)

- **Vorsichtig (empfohlen zum Start):** das bisherige Label bleibt (es ist feiner: Pulvertiefe,
  Harschtyp). Darunter: „Oberfläche laut Beobachtungen: Pulver 55 %, Harsch 25 %, hart 12 %“.
- **Übersteuern:** zeigt die korrigierte Klasse ≥ 0.6 und widerspricht sie dem Label, die
  korrigierte Klasse anzeigen. Vorher an einem Winter prüfen, wie oft das passiert.

## Härte-Vorzeichen (Befund, ohne Einfluss auf das Ergebnis)

SNOWPACK schreibt die Härte (0534) negativ; `classify.py` prüft `hard > 0 and hard >= CRUST_HARD_MIN`.
Das Härte-Kriterium für Harsch und das Label `hard_pack` greifen darum nie. Mit `abs(...)` ändert sich
das App-Label in den vier Wintern aber praktisch nicht (der Pulver-Test greift vorher). Wer es
korrigiert, nimmt `surface_rf_fixed.json.gz` statt `surface_rf_raw.json.gz`.

## Pulver-Schwellen (geprüft, kein Gewinn)

Strengere `POWDER_DD_MIN` (bis 0.7) und `POWDER_DENSITY_MAX` (bis 150) ändern das App-Label kaum:
Die oberste SNOWPACK-Schicht ist fast immer sehr leichter, junger Schnee. Eine Schwelle auf
Dichte oder Dendrizität kann das nicht trennen; der Random Forest nutzt dafür andere Signale
(Wassergehalt, Temperatur, Korngrösse, Lage).

## Neu trainieren

Jedes Frühjahr: neuen Winter in `hindcast/control.json` rechnen, dann in `hindcast/ml_control.json`
`source_runs` ergänzen und `surface_rf: true` pushen. Das Artefakt enthält Modell, Modul und Bericht.
Die Merkmalsliste ist im Modell gespeichert; passt sie nicht zum Modul, bricht `load()` mit einer
Meldung ab, statt falsch zu rechnen.
