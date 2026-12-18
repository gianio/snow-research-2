# Stufenmodell Schneeoberfläche

Ein Modell aus drei Stufen. Jede Stufe hat eine klare Aufgabe, und jede Datenquelle hat einen festen Platz.

```
                 Wetter (Prognose-Archiv, MeteoSwiss-Stationen) + Gelände (50 m)
                                         │
  Stufe 1  PHYSIK      SNOWPACK / Variante A (wie die App)   snowclass (eigene Oberflächenphysik)
                       └──────────── Kennwerte je Zelle und Stunde ────────────┘
                       Tor «kein Schnee»: SNOWPACK-Schneehöhe < 5 cm  (fest, nicht gelernt)
                                         │
  Stufe 2  GELERNT     Grobklasse (5): locker Neuschnee · locker kantig · feucht · tragfähig · brüchig
                       Eingang: alle Kennwerte der Stufe 1 + die Klassen der bestehenden Modelle
                       (App ski6 mit RF, ski18, Regelwerk, Kombination) → die alten Modelle arbeiten mit
                       Gelernt an: SF-Meldungen, SLF-Schneeprofile, App-Meldungen (gewichtet)
                                         │
  Stufe 3  REGELN      Feinklasse der App (8) innerhalb der Grobklasse, mit Begründung
                       feucht → Firn / Nassschnee · tragfähig → Kompakt / Windgepresst / Hart-Eis · …
                       Profile prüfen den Untergrund (dünne Kruste über weich = brüchig)
```

Warum so: SF-Meldungen beschreiben nur die Oberfläche in 5 Kategorien. Das lernt Stufe 2. Was SF nicht
sagt (Firn oder Nassschnee, Wind oder kompakt, Kruste über weichem Schnee), bleibt bei Physik und Regeln
(Stufe 3) und wird an Schneeprofilen und App-Meldungen geprüft. So wird das Modell durch mehr SF-Daten nicht
blind für Dinge, die SF gar nicht misst.

## Dateien

| Datei | Inhalt |
|---|---|
| `schema.py` | Klassen (grob, fein), Zuordnung jeder Quelle, Profil → Grobklasse (tragfähig / brüchig aus den Schichten), Prüfung jeder Zeile |
| `quellen.py` | Adapter: SF (Secrets), Profile (JSONL), App-Meldungen (Export aus Supabase) → Ziele |
| `merkmale.py` | Stufe 1 → Merkmale, nach Namen (fehlt etwas: NaN, nie verschoben) |
| `stufen.py` | Stufe 1 (Tor) und Stufe 3 (Feinklasse) mit allen Schwellen in `PARAM` |
| `modell.py` | Stufe 2: Training, Vorhersage über alle Stufen, verschlüsselt speichern / laden mit Versionsprüfung |
| `pruefung.py` | Aufteilungen, Kennzahlen, Tore, Bericht, Modellkarte |
| `../kombi.py run` | rechnet Stufe 1 für die Ziele einer Quelle (`--quelle sf|profil|app`) |
| `../stufenmodell.py` | `speicher` (zusammenführen), `pruefen` (Prüfung + Freigabe + Endmodell), `app-export` |
| `.github/workflows/stufenmodell.yml` | alles in einem Lauf |
| `tests/test_stufen.py` | Tests mit künstlichen Daten (laufen in jedem Prüflauf zuerst) |

## Ablauf

1. **Merkmale** (`kombi.py run`, teuer, einmal je Quelle und Winter): für jedes Ziel (Ort × Zeit × Exposition)
   SNOWPACK wie die App, snowclass, Klassen der alten Modelle. Ergebnis: Zeilen, verschlüsselt.
2. **Speicher** (`stufenmodell.py speicher`): alle Zeilen aller Läufe in einem Speicher. Prüft jede Zeile,
   entfernt Doppelte, neu gerechnete Winter ersetzen alte. Der Speicher wird bei jedem Lauf neu hochgeladen
   (Artefakt `stufen-speicher`, verschlüsselt), damit er nicht nach 90 Tagen verfällt.
3. **Prüfung und Freigabe** (`stufenmodell.py pruefen`): drei Test-Aufteilungen, Vergleich mit der App, Tore.
   Danach wird das Endmodell auf allen Trainingszeilen gelernt (verschlüsselt, Artefakt `stufen-modell-…`).

## Auswertungen (`stufenmodell.py auswerten`, in jedem Prüflauf)

| Bericht | Inhalt |
|---|---|
| `berichte/stufen_abdeckung.md` | wo Meldungen liegen (10-km-Zellen, Anteil der alpinen Schweiz) und wie gut das Modell je Region, Höhe, Exposition, Monat, Winter und Klasse ist |
| `berichte/stufen_forcing.md` | Test einer Stufe 4 «Meldungen von heute nachführen»: Gewinn je Meldedichte, Distanz, Alter, und wenn nur ein Teil der Meldungen da wäre |
| `berichte/stufen_einsichten.md` | Verwechslungen, Kalibrierung, Wichtigkeit der Merkmalsgruppen, Test ohne Monat und Stunde |
| Artefakt `stufen-auswertung-…-verschluesselt` | Karte der Abdeckung (10-km-Zellen), entschlüsseln mit `python hindcast/datafile.py decrypt abdeckung_karte.html.enc abdeckung_karte.html` |

## Wetter-Netz (Vergleich, `.github/workflows/wetternetz.yml`)

Ein neuronales Netz (1D-Faltungsnetz) liest die rohen Wetter-Zeitreihen je Ziel (72 h stündlich, 30 Tage täglich,
Saison-Summen; ERA5 über das Open-Meteo-Archiv, festes 20-km-Raster) und wird an SF trainiert. Verglichen mit
Gradient Boosting auf denselben Wetterdaten, dem Stufenmodell (Physik), Physik + Wetter und dem Mittel aus Netz und
Physik. Bericht: `berichte/wetternetz_vergleich.md`. Erst `schritt = holen`, nach einem Prüflauf `schritt = trainieren`.

## Prüfung und Tore

| Aufteilung | Was sie prüft |
|---|---|
| Zeit | 2-Wochen-Blöcke, abwechselnd Training / Test, 3 Tage Lücke (wie bisher) |
| Ort + Zeit | zusätzlich ganze Regionen getrennt: erkennt das Modell nur Orte / Beobachter wieder? |
| Winter | ein ganzer Winter als Test (ab 2 Wintern): hält es in einem neuen Winter? |

Ein Modell wird **freigegeben** nur, wenn alle Tore erfüllt sind (Liste in `pruefung.TORE`): genug Daten,
besser als die App im Zeit-Test (mit Bootstrap-Intervall), im Ort+Zeit-Test und in jedem ganzen Winter, keine
Klasse fällt weg, das Physik-Tor irrt selten, Profile (tragfähig / brüchig) nicht schlechter als die App, nicht
schlechter als das letzte freigegebene Modell. Die Modellkarte des freigegebenen Modells
(`berichte/stufenmodell_karte.json`) ist die Messlatte für das nächste.

## Neue SF-Winter dazugeben

Die SF-Daten liegen in zwei Secret-Gruppen (je eine gepackte Datei, auf bis zu 20 Secrets verteilt):

| Präfix | Winter | Format |
|---|---|---|
| `SF1…SF10` | 2024/25, 2025/26 | gzip |
| `SFX1…SFX11` | 2020/21 – 2023/24, 2026/27 (bis Dez.) | xz |

1. Die JSONL-Dateien des SLF (`slf_snow_surface_condition_winter_….jsonl`) ausserhalb des Repos packen:
   `python hindcast/sf_secrets_packen.py --out ~/sfx_secrets --prefix SFX dateien/*.jsonl`
   (alle Winter des Präfixes in einem Lauf; das Skript prüft die Rundreise und gibt nur Anzahlen aus).
2. Jeden Teil als Repository-Secret ablegen: `gh secret set SFX1 -R gianio/snow-research-2 < ~/sfx_secrets/SFX1.txt`
   usw., oder im Browser unter Settings → Secrets and variables → Actions. Danach den Ordner löschen.
   Werden es weniger Teile als vorher, die überzähligen Secrets löschen.
3. Workflow «Stufenmodell» von Hand starten: `quelle = sf`, `winter = 2020 2021 2022 2023` (nur die neuen).
   Der Lauf rechnet nur diese Winter, führt sie mit dem Speicher zusammen und prüft neu.

Für die Zukunft: ein Präfix fasst 20 × 45 KB ≈ 900 KB gepackt (rund 120'000 Meldungen). Ein neuer Winter
kommt entweder ins bestehende Präfix (alles neu packen) oder in ein neues (`surf_obs.PREFIXES` und die
Workflows ergänzen).

Hinweis: für Winter vor 2024 ist das Wetter-Archiv gröber (ICON-CH1 fehlt). Der Bericht zeigt jeden Winter
einzeln; wenn ein alter Winter die Prüfung verschlechtert, bekommt er ein tieferes Gewicht statt rauszufallen.

## Wo App-Meldungen hineinfliessen

| App-Meldung | Quelle | Grobklasse | Feinklasse | Gewicht |
|---|---|---|---|---|
| Meldeformular «Schneeart» (`reports.subtype`: fresh_powder, compact, firn, breakable_crust, wind_pressed, wet_snow, hard_ice, snow_free) | `app_typ` | eindeutig (`schema.FEIN_ZU_GROB`) | ja → prüft **Stufe 3** | 0.5 |
| Gezeichnete Zonen und Schnellmeldungen (Parser der App `variant_a/community.py`) | `app_zone` | Pulver, nass, kein Schnee eindeutig; «Sonnenkruste» nur als Menge {tragfähig, brüchig} | teilweise | 0.5 × Bestätigungen × Vertrauen |

- Feste 20 % der Meldungen (nach Meldungs-ID, wie live) sind **Holdout**: nie im Training, nur Prüfung.
- Meldungen kommen über `app-export` als Momentaufnahme (verschlüsselt), nie live in ein Training: jeder
  Lauf ist wiederholbar.
- Start: Workflow mit `quelle = app`, `winter = 2026`. Sobald die App-Meldungen im Bericht zeigen, dass sie
  zu SF passen, kann ihr Gewicht steigen.
- Damit eine Meldung möglichst viel nützt: genauer Ort, Exposition (N / S / flach wie SF) und die Schneeart.
  Eine Meldung ohne Exposition zählt als «flach».

## Schneeprofile

`quelle = profil` holt die SLF-Profile der gewählten Winter (Cache der Profil-Validierung, sonst neu vom
öffentlichen SLF-Dienst) und leitet die Oberfläche aus den Schichten ab (`schema.profil_grob`):
dünne Kruste (≤ 6 cm) über ≥ 10 cm weichem Schnee = brüchig, sonst tragfähig. Sie zählen im Training wie SF
und im Bericht separat («Quelle profil»): genau die Prüfung, ob «Kruste auf weich» besser wird oder nicht.

## Was öffentlich ist und was nicht

- Öffentlich (im Repo): Code, Bericht, Modellkarte, Speicher-Manifest – nur Anzahlen und Kennzahlen.
- Nur verschlüsselt (`PROFILE_DATA_KEY`): SF-Daten (Secrets), Zielzeilen, Speicher, App-Export, Profile, Modelle.
- Offen: ob ein Modell, das aus SF gelernt ist, in der öffentlichen App laufen darf. Bis das geklärt ist,
  bleibt das Modell hier (verschlüsselt); die App nutzt weiter ihr eigenes Modell.
