#!/usr/bin/env python3
"""Gipfelbuch-Pilot: Schneeoberfläche aus dem Berichtstext lesen (regelbasiert, ohne LLM).

Je Bericht: welche Oberflächen werden genannt (Pulver, Harsch, Sulz, nass, hart/eisig, Bruchharsch,
windgepresst, wenig Schnee) und wo (oben / unten / ohne Ortsangabe). Ein Satz wird in Teilsätze
geschnitten; eine Höhen-Angabe im Teilsatz ("oben", "Gipfelhang", "im Wald", "unten", "ab 2000 m")
ordnet die Oberflächen darin zu. Ausgabe: Statistik + JSONL zum Abgleich mit dem Modell.

  python hindcast/gipfelbuch_pilot.py data/gipfelbuch.jsonl --out data/gipfelbuch_labels.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter

# Reihenfolge wichtig: spezifisch vor allgemein (Bruchharsch vor Harsch, Pulver vor ...)
SURF = [
    ("crust", r"bruchharsch|bruch-harsch|deckel|tragf[aä]hige?r? harsch|harsch(?!eisen)|verharscht|krust"),
    ("wet", r"sulz|firn(?!feld)|nass|faul|aufgeweicht|weich geworden|pappig|schwer(?:er)? schnee|sumpf"),
    ("hard", r"hart|eisig|vereist|gefroren|beinhart|pistenhart"),
    ("wind", r"windgepresst|verblasen|windharsch|gangeln|zastrugi|windgangeln|abgeblasen|gepresst"),
    ("powder", r"pulver|powder|neuschnee|lockerschnee|fluffig|leichter schnee"),
    ("thin", r"wenig schnee|steinig|apern|aper\b|apere|ausgeapert|dünne? (?:schnee)?(?:auflage|decke)|steine|tragen bis"),
]
NEG = r"\b(kein|keine|keinen|nicht|ohne|statt)\b"
UP = r"\boben\b|obere[nmr]?\b|gipfel|im oberen|weiter oben|ab \d{3,4} ?m|über \d{3,4} ?m|hochlagen|nordhang|nordh[aä]ng|schattig"
DOWN = r"\bunten\b|untere[nmr]?\b|im unteren|weiter unten|wald|talabfahrt|bis \d{3,4} ?m|unter \d{3,4} ?m|ausfahrt|forststra|südhang|sonnig"


def parse(text: str):
    text = (text or "").lower()
    hits = []
    for clause in re.split(r"[.;!?\n]|,\s*(?:aber|doch|dann|danach|weiter|im|ab|unten|oben)\b|\bdanach\b|\baber\b", text):
        pos = "oben" if re.search(UP, clause) else "unten" if re.search(DOWN, clause) else "?"
        if re.search(UP, clause) and re.search(DOWN, clause):
            pos = "?"
        for cls, pat in SURF:
            m = re.search(pat, clause)
            if not m:
                continue
            pre = clause[max(0, m.start() - 25):m.start()]
            if re.search(NEG, pre):
                continue
            hits.append({"cls": cls, "pos": pos, "word": m.group(0)})
    return hits


def main(a):
    R = [json.loads(l) for l in open(a.reports, encoding="utf-8")]
    out, n_any, n_pos = [], 0, 0
    cls_c, pos_c, combo = Counter(), Counter(), Counter()
    for r in R:
        txt = " ".join(filter(None, [r.get("schnee_oben"), r.get("schnee_unten"), r.get("beschreibung")])) \
            or r.get("preview_text") or ""
        h = parse(txt)
        if r.get("schnee_oben"):
            h += [{**x, "pos": "oben"} for x in parse(r["schnee_oben"])]
        if r.get("schnee_unten"):
            h += [{**x, "pos": "unten"} for x in parse(r["schnee_unten"])]
        if h:
            n_any += 1
        if any(x["pos"] != "?" for x in h):
            n_pos += 1
        for x in h:
            cls_c[x["cls"]] += 1
            pos_c[x["pos"]] += 1
        up = sorted({x["cls"] for x in h if x["pos"] == "oben"})
        dn = sorted({x["cls"] for x in h if x["pos"] == "unten"})
        if up and dn:
            combo[(",".join(up), ",".join(dn))] += 1
        out.append({"id": r.get("id"), "datum": r.get("datum"), "gipfel": r.get("gipfel"),
                    "hoehe_m": r.get("hoehe_m"), "region": r.get("region"), "land": r.get("land"),
                    "has_gps": r.get("has_gps"), "src": "detail" if r.get("schnee_oben") else "preview",
                    "hits": h, "text": txt[:400]})
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            for o in out:
                fh.write(json.dumps(o, ensure_ascii=False) + "\n")
    N = len(R)
    print(f"{N} Berichte; mit Oberfläche: {n_any} ({n_any / N:.0%}); davon mit Ortsangabe oben/unten: {n_pos} ({n_pos / N:.0%})")
    print("Nennungen je Klasse:", dict(cls_c.most_common()))
    print("Ort:", dict(pos_c))
    print("häufigste oben / unten:", combo.most_common(8))
    random.seed(a.seed)
    print("\nStichprobe zum Prüfen von Hand:")
    for o in random.sample([o for o in out if o["hits"]], a.sample):
        print(f"- {o['datum']} {o['gipfel']} ({o['hoehe_m']} m): " +
              "; ".join(f"{x['cls']}@{x['pos']}[{x['word']}]" for x in o["hits"]))
        print(f"    «{o['text'][:240]}»")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("reports")
    ap.add_argument("--out")
    ap.add_argument("--sample", type=int, default=12)
    ap.add_argument("--seed", type=int, default=3)
    main(ap.parse_args())
