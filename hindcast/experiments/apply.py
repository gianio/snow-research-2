#!/usr/bin/env python3
"""Experimente auf eine ausgecheckte Kopie von snow-mapper-v17 anwenden.

Ein Experiment ist eine Liste von Bausteinen (experiments.json). Jeder Baustein ist ein
Modul hier im Ordner mit EDITS = [(datei, alt, neu), ...]; "alt" muss genau einmal vorkommen,
sonst bricht es ab (das Modell hat sich geändert -> Baustein anpassen, nicht raten).
Der Baustein "fetch_cloud_cover" wird immer angewendet: er holt nur eine Variable mehr,
damit alle Experimente dieselben zwischengespeicherten Wetterdaten nutzen können.

  python hindcast/experiments/apply.py model ilwr_cloud [--also no_era5]
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALWAYS = ["fetch_cloud_cover", "gap_fill"]


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def apply(model_dir, experiment, extra=()):
    exps = json.load(open(HERE / "experiments.json"))
    if experiment not in exps:
        sys.exit(f"unbekanntes Experiment {experiment!r}; bekannt: {', '.join(exps)}")
    skip = set(exps[experiment].get("skip", []))          # z. B. forcing_era5 ohne no_era5
    extra = [p for p in extra if p not in skip]
    parts = ALWAYS + list(extra) + [p for p in exps[experiment]["parts"] if p not in ALWAYS and p not in extra]
    params = exps[experiment].get("params", {})
    for p in parts:
        mod = load(p)
        # Bausteine mit Stellgrösse: edits(params) statt fester EDITS (Teil C, Parametersuche)
        for rel, src in getattr(mod, "FILES", []):           # ganze Dateien ins Modell kopieren
            (Path(model_dir) / rel).write_text(Path(src).read_text())
        edits = mod.edits(params) if hasattr(mod, "edits") else mod.EDITS
        for rel, old, new in edits:
            f = Path(model_dir) / rel
            s = f.read_text()
            n = s.count(old)
            if n != 1:
                sys.exit(f"{p}: Stelle in {rel} {n}x gefunden (erwartet 1) - Modell geändert?")
            f.write_text(s.replace(old, new))
        print(f"  Baustein {p} angewendet")
    print(f"Experiment {experiment}: {exps[experiment]['beschreibung']}" + (f" {params}" if params else ""))


if __name__ == "__main__":
    # weitere Bausteine für alle Experimente: python apply.py model baseline --also no_era5
    extra = sys.argv[sys.argv.index("--also") + 1].split(",") if "--also" in sys.argv else []
    apply(sys.argv[1], sys.argv[2], [e for e in extra if e])
