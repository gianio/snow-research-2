"""Einheitliche Labels und die Zielzeile, für alle Quellen gleich.

Grobklassen (GROB) = die fünf SF-Kategorien + «kein Schnee». Stufe 2 lernt nur LERN (ohne kein Schnee:
das entscheidet die Physik in Stufe 1). Feinklassen (FEIN) = die 8 Klassen des Meldeformulars der App.

Jede Quelle bringt ihr eigenes Vokabular mit; hier steht, wie es auf GROB (und wenn möglich FEIN)
abgebildet wird. Ein Label kann eindeutig sein (`grob`) oder nur eine Menge erlaubter Klassen
(`grob_menge`, z. B. App-Zone «Kruste» = tragfähig oder brüchig). Training nutzt nur eindeutige
Labels; Mengen-Labels zählen in der Prüfung (Treffer, wenn die Vorhersage in der Menge liegt).

Eine neue Quelle = ein Eintrag in QUELLEN + ein Adapter in quellen.py. Sonst ändert sich nichts.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

SCHEMA_VERSION = 1

GROB = ["kein_schnee", "locker_neu", "locker_kantig", "feucht", "tragfaehig", "bruechig"]
LERN = GROB[1:]
GROB_DE = {"kein_schnee": "kein Schnee", "locker_neu": "locker (Neuschnee)", "locker_kantig": "locker (kantig)",
           "feucht": "feucht", "tragfaehig": "tragfähig", "bruechig": "brüchig"}

FEIN = ["fresh_powder", "compact", "firn", "breakable_crust", "wind_pressed", "wet_snow", "hard_ice", "snow_free"]
FEIN_DE = {"fresh_powder": "Frischer Powder", "compact": "Kompakt/Race", "firn": "Firn",
           "breakable_crust": "Bruchharsch", "wind_pressed": "Windgepresst", "wet_snow": "Nassschnee",
           "hard_ice": "Hart/Eis", "snow_free": "Schneefrei"}

# Feinklasse -> Grobklasse (eindeutig). Firn = aufgeweichter Sulz zur Firnzeit -> feucht;
# gefrorener Sulz am Morgen meldet man als Hart/Eis.
FEIN_ZU_GROB = {"fresh_powder": "locker_neu", "compact": "tragfaehig", "firn": "feucht",
                "breakable_crust": "bruechig", "wind_pressed": "tragfaehig", "wet_snow": "feucht",
                "hard_ice": "tragfaehig", "snow_free": "kein_schnee"}
# Welche Feinklassen innerhalb einer Grobklasse möglich sind (Stufe 3 wählt nur daraus).
GROB_ZU_FEIN = {"kein_schnee": ["snow_free"], "locker_neu": ["fresh_powder"], "locker_kantig": ["fresh_powder"],
                "feucht": ["firn", "wet_snow"], "tragfaehig": ["compact", "wind_pressed", "hard_ice"],
                "bruechig": ["breakable_crust"]}

# ------------------------------------------------------------------ Quellen
# label: Quell-Vokabular -> Grobklasse (str) oder Menge (tuple) oder None (nicht verwendbar)
# gewicht: Grundgewicht im Training (SF = 1). Neue, unsichere Quellen tiefer einsteigen lassen.
QUELLEN = {
    "sf": {
        "titel": "SLF-Beobachter, Oberfläche (SF, nicht öffentlich)",
        "label": {"LOOSE_NEW_SNOW": "locker_neu", "LOOSE_FACETS": "locker_kantig", "MOIST": "feucht",
                  "HARD": "tragfaehig", "BREAKABLE": "bruechig",
                  # weggelassen (Entscheid Nutzer): Reif, unregelmässig (Wind), andere
                  "SURFACE_HOAR_LARGE": None, "SURFACE_HOAR_SMALL": None, "UNEVEN": None, "OTHER": None},
        "gewicht": 1.0, "training": True,
    },
    "profil": {
        "titel": "SLF-Schneeprofile (Schicht für Schicht, Oberfläche abgeleitet)",
        "label": None,                       # aus den Schichten, siehe profil_grob()
        "gewicht": 1.0, "training": True,
    },
    "app_typ": {
        "titel": "App-Meldung mit Schneeart (Meldeformular, 8 Klassen)",
        "label": dict(FEIN_ZU_GROB),
        "gewicht": 0.5, "training": True,    # bis eine Prüfung zeigt, dass sie zu SF passen
    },
    "app_zone": {
        "titel": "App-Meldung, gezeichnete Zone / Schnellmeldung (variant_a/community.py)",
        "label": {"powder": "locker_neu", "drift": "locker_neu", "wet": "feucht", "firn": "feucht",
                  "suncrust": ("tragfaehig", "bruechig"), "windpressed": "tragfaehig", "icy": "tragfaehig",
                  "crust": ("tragfaehig", "bruechig"), "scoured": "tragfaehig", "hard": "tragfaehig",
                  "nosnow": "kein_schnee", "none": "kein_schnee"},
        "fein": {"windpressed": "wind_pressed", "icy": "hard_ice", "firn": "firn", "nosnow": "snow_free",
                 "none": "snow_free"},
        "gewicht": 0.5, "training": True,
    },
}


def grob_aus(quelle: str, wert):
    """(grob, grob_menge) für einen Quellwert; (None, None) wenn nicht verwendbar."""
    q = QUELLEN[quelle]
    lab = (q.get("label") or {}).get(wert)
    if lab is None:
        return None, None
    if isinstance(lab, tuple):
        return None, tuple(lab)
    return lab, (lab,)


def fein_aus(quelle: str, wert):
    if quelle == "app_typ":
        return wert if wert in FEIN else None
    return (QUELLEN[quelle].get("fein") or {}).get(wert)


# ------------------------------------------------------------------ Profile
# Härte nach Handtest: 1 Faust, 2 4 Finger, 3 1 Finger, 4 Bleistift, 5 Messer
SOFT_NEW = {"PP", "PPgp", "DF"}
FACETS = {"FC", "FCxr", "DH", "SH"}
LOOSE_MIN_CM = 5.0       # wie classify.SK_POWDER_MIN
CRUST_TOP_CM = 3.0       # eine harte Schicht so nah unter der Oberfläche spürt der Ski
BREAK_MAX_CM = 6.0       # Kruste dünner als das und darunter weich -> bricht
SOFT_BELOW_CM = 10.0     # so viel weicher Schnee (Faust / 4 Finger) direkt unter der Kruste


def _hard(L):
    return bool(L.get("crust")) or L.get("form") == "IF" or (L.get("form") == "MF" and (L.get("hardness") or 0) >= 3)


def _thick(L):
    return max(0.0, float(L.get("top") or 0) - float(L.get("bottom") or 0))


def profil_grob(layers, hs=None):
    """Grobklasse der Oberfläche aus Profilschichten (unten -> oben) + Begründung.

    Wie variant_a.slf_profiles.observed, aber mit der Unterscheidung tragfähig / brüchig:
    brüchig = dünne harte Schicht (<= BREAK_MAX_CM) oben, darunter >= SOFT_BELOW_CM weich.
    """
    if hs is not None and hs < 3:
        return "kein_schnee", "HS < 3 cm"
    L = list(reversed(layers or []))
    if not L:
        return None, "keine Schichten"
    top = L[0]
    if top.get("wet") is not None and top["wet"] >= 3:
        return "feucht", "oberste Schicht feucht (Index >= 3)"
    pw = pf = 0.0
    for x in L:
        soft = (x.get("hardness") is None or x["hardness"] <= 2.0) and not x.get("crust")
        if soft and x.get("form") in SOFT_NEW:
            pw += _thick(x)
        elif x.get("form") == "RG" and not x.get("crust") and (x.get("hardness") or 5) <= 1.5:
            pw += _thick(x)
        elif soft and x.get("form") in FACETS:
            pf += _thick(x)
        else:
            break
    if pw + pf >= LOOSE_MIN_CM:
        return ("locker_kantig", f"lockere Schicht {pf:.0f} cm kantig") if pf > pw else \
               ("locker_neu", f"lockere Schicht {pw + pf:.0f} cm, meist Neuschnee")
    # eine harte Schicht in den obersten Zentimetern: trägt sie, oder bricht sie?
    d = 0.0
    for i, x in enumerate(L):
        if _hard(x):
            crust = 0.0
            j = i
            while j < len(L) and _hard(L[j]):
                crust += _thick(L[j])
                j += 1
            soft = 0.0
            while j < len(L) and (L[j].get("hardness") or 5) <= 2.0 and not _hard(L[j]):
                soft += _thick(L[j])
                j += 1
            if crust <= BREAK_MAX_CM and soft >= SOFT_BELOW_CM:
                return "bruechig", f"Kruste {crust:.0f} cm über {soft:.0f} cm weich"
            return "tragfaehig", f"Kruste {crust:.0f} cm, darunter {soft:.0f} cm weich"
        d += _thick(x)
        if d >= CRUST_TOP_CM:
            break
    if top.get("form") == "MF" and (top.get("hardness") or 5) <= 2:
        return "feucht", "weiche Schmelzform oben"
    if top.get("form") in FACETS and (top.get("hardness") or 5) <= 2 and _thick(top) >= 2:
        return "locker_kantig", "kantige weiche Oberfläche"
    if (top.get("hardness") or 0) >= 3:
        return "tragfaehig", "Oberfläche hart (>= 1 Finger)"
    return "tragfaehig", "gesetzte Oberfläche"


# ------------------------------------------------------------------ Zielzeile
@dataclass
class Ziel:
    """Ein Ort x Zeit x Exposition mit Label einer Quelle. Koordinaten nur im Rechenschritt."""
    quelle: str
    id: str                      # fest je Quelle (Hash), für Holdout und Doppelte
    t: object                    # datetime UTC, volle Stunde
    lat: float
    lon: float
    side: str                    # north / south / flat (SF), sonst aus Exposition / Neigung
    grob: str | None
    grob_menge: tuple | None
    fein: str | None = None
    w: float = 1.0               # Gewicht innerhalb der Quelle (Bestätigungen, Vertrauen)
    holdout: bool = False        # nie im Training (fester Anteil je Quelle)
    extra: dict = field(default_factory=dict)


def holdout_von(id_: str, anteil: float = 0.2) -> bool:
    """Fester Holdout je Kennung (gleich in jedem Lauf), wie variant_a.community.is_holdout."""
    return int(hashlib.sha1(id_.encode()).hexdigest()[:8], 16) % 1000 < anteil * 1000


def side_von(aspect, slope):
    if slope is None or slope < 10 or aspect is None:
        return "flat"
    a = float(aspect) % 360
    return "north" if (a >= 270 or a < 90) else "south"


def pruefe_zeile(r: dict) -> list[str]:
    """Fehler einer Merkmalszeile (leer = in Ordnung). Fehlerhafte Zeilen werden ausgeschlossen, nicht repariert."""
    err = []
    if r.get("quelle") not in QUELLEN:
        err.append("quelle")
    g, gm = r.get("grob"), r.get("grob_menge")
    if g is not None and g not in GROB:
        err.append("grob")
    if gm is not None and any(x not in GROB for x in gm):
        err.append("grob_menge")
    if g is None and not gm:
        err.append("ohne_label")
    if r.get("fein") is not None and r["fein"] not in FEIN:
        err.append("fein")
    if not isinstance(r.get("season"), int) or not r.get("date"):
        err.append("zeit")
    if not r.get("terrain"):
        err.append("gelaende")
    return err
