#!/usr/bin/env python3
"""Stufenmodell der Schneeoberfläche: Merkmalspeicher, Prüfung + Freigabe, App-Export.

  speicher   Merkmalszeilen aller Läufe (kombi.py run, jede Quelle) zu EINEM Speicher zusammenführen:
             prüfen (Schema), Doppelte entfernen (neuere gewinnen), Anzahlen ausgeben.
  pruefen    Prüfung über alle Aufteilungen, Tore, Bericht + Modellkarte (öffentlich, nur Kennzahlen),
             Endmodell auf allen Trainingszeilen (nur verschlüsselt).
  app-export App-Meldungen eines Zeitraums aus Supabase holen (Rohdaten; nur verschlüsselt ablegen).

Siehe hindcast/stufen/README.md.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from stufen import schema as S  # noqa: E402
from stufen import quellen as Q  # noqa: E402


def _key(r):
    if r.get("zid"):
        return r["zid"]
    return "|".join(str(r.get(k)) for k in ("quelle", "loc", "season", "date", "hour", "side", "obs", "grob"))


def _read(pattern):
    for f in sorted(glob.glob(pattern)):
        m = re.search(r"rows_(\d{4})_(\d+)\.jsonl$", f)
        region = int(m.group(2)) if m else None
        for line in open(f, encoding="utf-8"):
            if line.strip():
                yield Q.aus_kombi(json.loads(line), region)


def cmd_speicher(a):
    rows, n_in = {}, Counter()
    for pat in a.inputs:
        for r in _read(pat):
            n_in[r.get("quelle")] += 1
            rows[_key(r)] = r                      # spätere Eingaben ersetzen frühere
    # Neu gerechnete Winter (Zeilen mit fester Kennung) ersetzen die alten Zeilen derselben Quelle und
    # desselben Winters (vor dem Stufenmodell ohne Kennung gerechnet) ganz.
    neu = {(r["quelle"], r["season"]) for r in rows.values() if r.get("zid")}
    ersetzt = [k for k, r in rows.items() if not r.get("zid") and (r["quelle"], r["season"]) in neu]
    for k in ersetzt:
        del rows[k]
    good, bad = [], Counter()
    for r in rows.values():
        e = S.pruefe_zeile(r)
        if e:
            bad.update(e)
        else:
            good.append(r)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in good:
            f.write(json.dumps(r) + "\n")
    man = {"schema": S.SCHEMA_VERSION, "zeilen": len(good), "eingelesen": dict(n_in), "doppelt": sum(n_in.values()) - len(rows) - len(ersetzt), "ersetzt": len(ersetzt),
           "fehlerhaft": dict(bad),
           "je_quelle_winter": {f"{q}/{s}": n for (q, s), n in sorted(Counter((r["quelle"], r["season"]) for r in good).items())},
           "modellstaende": dict(Counter(r.get("model_ref", "vor-v1") for r in good))}
    print(json.dumps(man, indent=1))
    if a.manifest:
        Path(a.manifest).write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def cmd_pruefen(a):
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from stufen import modell as MD
    from stufen import pruefung as P
    rows = [json.loads(x) for x in open(a.rows, encoding="utf-8") if x.strip()]
    rows = [r for r in rows if not S.pruefe_zeile(r)]
    if a.nur_mit_allen:                     # wie das kombi-Training: nur Zeilen mit allen Karten
        rows = [r for r in rows if r.get("va") is not None and r.get("rules") is not None]
    print(f"{len(rows)} Zeilen", flush=True)
    vor = json.loads(Path(a.vorgaenger).read_text()) if a.vorgaenger and Path(a.vorgaenger).exists() else None
    erg, tore, frei = P.pruefe(rows, vorgaenger=vor if (vor or {}).get("freigabe") else None)
    info = {"model_ref": a.model_ref, "version": a.version}
    model = MD.trainiere(rows, info=info)
    md = P.bericht(rows, erg, tore, frei, info)
    karte = P.modellkarte(rows, erg, tore, frei, model, info)
    for p, txt in ((a.bericht, md), (a.karte, json.dumps(karte, indent=1, ensure_ascii=False) + "\n")):
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        Path(p).write_text(txt, encoding="utf-8")
    if a.modell:
        key = os.environ.get("PROFILE_DATA_KEY")
        if not key:
            raise SystemExit("PROFILE_DATA_KEY fehlt: Modell wird nie unverschlüsselt gespeichert")
        MD.speichere(model, a.modell, key)
        MD.lade(a.modell, key)              # Rundreise prüfen
    print(md)
    print("Freigabe:", "JA" if frei else "NEIN")


def cmd_auswerten(a):
    """Abdeckung + Forcing-Test (hindcast/stufen/abdeckung.py, forcing.py)."""
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from stufen import auswertung
    rows = [json.loads(x) for x in open(a.rows, encoding="utf-8") if x.strip()]
    rows = [r for r in rows if not S.pruefe_zeile(r)]
    if a.nur_mit_allen:
        rows = [r for r in rows if r.get("va") is not None and r.get("rules") is not None]
    auswertung.main(rows, Path(a.out))


def cmd_tests(a):
    """Einzeltests auf dem Speicher: forcing (drei Varianten), tss (IMIS-Oberflächentemperatur)."""
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    rows = [json.loads(x) for x in open(a.rows, encoding="utf-8") if x.strip()]
    rows = [r for r in rows if not S.pruefe_zeile(r) and r.get("va") is not None and r.get("rules") is not None]
    print(f"{len(rows)} Zeilen", flush=True)
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    for t in a.tests.split(","):
        try:
            if t == "forcing":
                from stufen import auswertung
                auswertung.forcing_varianten(rows, Path(a.out), log)
            elif t == "wind":
                import shutil
                from stufen import wind_test
                png = wind_test.main(Path(a.out), log)
                Path("berichte").mkdir(exist_ok=True)
                shutil.copy(png, Path("berichte") / png.name)      # Bild mit in den Bericht-Commit
            elif t == "zyklen":
                from stufen import tss_zyklen
                tss_zyklen.test(rows, Path(a.out), Path(a.cache), profile=a.profile or (), log=log)
            elif t == "live":
                from stufen import live_pruefung
                live_pruefung.main(rows, Path(a.cache), Path(a.out) / "stufen_live.md",
                                   Path("modelle") / "stufen_live.json.gz", log=log)
            elif t == "tss":
                from stufen import imis_tss
                imis_tss.test(rows, Path(a.out), Path(a.cache), log)
            else:
                print(f"unbekannter Test {t}")
        except Exception as e:                         # noqa: BLE001  (ein Test darf die anderen nicht stoppen)
            import traceback
            traceback.print_exc()
            Path(a.out).mkdir(parents=True, exist_ok=True)
            (Path(a.out) / f"test_{t}_fehler.md").write_text(f"# Test {t} abgebrochen\n\n{type(e).__name__}\n")


def cmd_tss_bc(a):
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from stufen import tss_bc_vergleich
    tss_bc_vergleich.main(a.rows, a.neu, a.out, log=lambda *x: print(*x, flush=True))


def cmd_imis_prep(a):
    from stufen import imis_snowpack
    q = imis_snowpack.vorbereiten(Path(a.cache), log=lambda *x: print(*x, flush=True))
    print(f"Stationen mit TSS: {len(q.codes)}")


def cmd_wetter_holen(a):
    from stufen import wetter as W
    n, tot = W.holen(a.season, Path(a.cache))
    print(f"Winter {a.season}: Wetter für {n} von {tot} Rasterzellen")
    W.sequenzen(a.season, Path(a.cache), Path(a.out))


def cmd_wetternetz(a):
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from stufen import wetternetz
    wetternetz.main(a.rows, sorted(glob.glob(a.seq)), a.out, budget_min=a.budget)


def cmd_app_export(a):
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from variant_a.community import sb_config
    url, key = sb_config()
    if not url:
        raise SystemExit("keine Supabase-Konfiguration")
    rows = Q.app_export(url, key, a.since, a.until)
    Path(a.out).write_text(json.dumps(rows), encoding="utf-8")
    z = Q.app(rows)
    print(f"App-Meldungen {a.since}..{a.until}: {len(rows)}; Ziele: "
          + ", ".join(f"{k}: {v}" for k, v in sorted(Counter(x.quelle for x in z).items())))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("speicher")
    s.add_argument("inputs", nargs="+", help="Glob-Muster der Zeilendateien, alt zuerst")
    s.add_argument("--out", required=True)
    s.add_argument("--manifest")
    p = sub.add_parser("pruefen")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--rows", required=True)
    p.add_argument("--bericht", required=True)
    p.add_argument("--karte", required=True)
    p.add_argument("--modell")
    p.add_argument("--vorgaenger")
    p.add_argument("--model-ref", default="?")
    p.add_argument("--version", default="dev")
    p.add_argument("--nur-mit-allen", action="store_true")
    w = sub.add_parser("auswerten")
    w.add_argument("--model-dir", required=True)
    w.add_argument("--rows", required=True)
    w.add_argument("--out", required=True)
    w.add_argument("--nur-mit-allen", action="store_true")
    tt = sub.add_parser("tests")
    tt.add_argument("--model-dir", required=True)
    tt.add_argument("--rows", required=True)
    tt.add_argument("--out", required=True)
    tt.add_argument("--tests", default="forcing,tss")
    tt.add_argument("--cache", default="data/imis")
    tt.add_argument("--profile", nargs="*", help="Profil-JSONL (Glob) für die Krusten-Prüfung")
    tb = sub.add_parser("tss-bc-vergleich")
    tb.add_argument("--model-dir", required=True)
    tb.add_argument("--rows", required=True)
    tb.add_argument("--neu", required=True)
    tb.add_argument("--out", required=True)
    ip = sub.add_parser("imis-prep")
    ip.add_argument("--cache", required=True)
    wh = sub.add_parser("wetter-holen")
    wh.add_argument("--season", type=int, required=True)
    wh.add_argument("--cache", required=True)
    wh.add_argument("--out", required=True)
    wn = sub.add_parser("wetternetz")
    wn.add_argument("--model-dir", required=True)
    wn.add_argument("--rows", required=True)
    wn.add_argument("--seq", required=True, help="Glob der Wetter-Dateien (npz)")
    wn.add_argument("--out", required=True)
    wn.add_argument("--budget", type=float, default=180.0)
    e = sub.add_parser("app-export")
    e.add_argument("--model-dir", required=True)
    e.add_argument("--since", required=True)
    e.add_argument("--until", required=True)
    e.add_argument("--out", required=True)
    a = ap.parse_args()
    {"speicher": cmd_speicher, "pruefen": cmd_pruefen, "auswerten": cmd_auswerten,
     "tests": cmd_tests, "tss-bc-vergleich": cmd_tss_bc, "imis-prep": cmd_imis_prep, "wetter-holen": cmd_wetter_holen, "wetternetz": cmd_wetternetz, "app-export": cmd_app_export}[a.cmd](a)


if __name__ == "__main__":
    main()
