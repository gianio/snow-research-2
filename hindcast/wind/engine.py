"""Wind-Engine: was hat der Wind an einem Fleck mit dem Schnee gemacht?

Fünf Zustände, wie man sie auf Ski erlebt:
  0 UNGESTOERT    Wind hat höchstens wenig bewegt, der Schnee liegt, wie er gefallen ist
  1 VERBLASEN     ein Teil ist weg, uneben, wechselhaft
  2 ABGETRAGEN    exponierte Stelle, Neuschnee weitgehend weg, alte harte Oberfläche
  3 WINDGEPRESST  nicht weg, aber vom Wind gepackt: Platte oder Deckel, kaum loser Schnee
  4 ABGELAGERT    frischer Triebschnee ist dazugekommen

Stundenschritt:
  lose     cm loser Schnee, den der Wind bewegen kann. Neuschnee kommt dazu; er altert je nach Temperatur
           (kalt langsam, um 0 Grad in Stunden) und ist nach Regen, Schmelzen oder Sonnenkruste gebunden.
  bewegt   davon hat der Wind verfrachtet: Anteil 1 - exp(-0.003 q^0.6) je Stunde
  spur     dieser Anteil, wie man ihn noch sieht: Windspuren bleiben Tage, bis Neuschnee sie zudeckt
  netto    Gewinn oder Verlust am Fleck: Kuppe minus, Mulde plus (feste Karte «Fang»), Hang im Lee plus, im Luv minus

Damit braucht die App je Wetterpunkt, Höhenband und Stunde nur zwei Zahlen (quelle, spur) und die Windrichtung
(`reihe`). Den Fleck machen zwei feste Karten daraus (`fleck`): Exposition E (wie stark weht es hier) und Fang
(was bleibt hier liegen, muster.py). Lee und Luv kommen aus Neigung und Hangrichtung, die hat die App schon.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import feld
import muster

UNGESTOERT, VERBLASEN, ABGETRAGEN, WINDGEPRESST, ABGELAGERT = range(5)
NAMEN = ("ungestört", "verblasen", "abgetragen", "windgepresst", "abgelagert")

# geeicht am Lawinenbulletin (Triebschnee ja/nein, 61 174 Region-Abende, Grenze aus anderen Wintern)
K, HOCH = 0.003, 0.6                               # Anteil je Stunde = 1 - exp(-K q^HOCH)
TAU_LOSE_H = 48.0                                  # so lange bleibt Neuschnee bei -6 Grad lose
TAU_FRISCH_H = 18.0                                # so lange gilt verfrachteter Schnee als frisch
# geeicht an gemessenen Schneehöhen (Flugzeug, Davos, 10 Winter): so viele cm je cm, der in der Gegend bewegt wird,
# bekommt ein Hang von 30 Grad genau im Lee dazu und verliert er genau im Luv; linear mit dem Gefälle in Windrichtung
LEE = 0.4
NETTO_MIN, NETTO_MAX = -1.3, 1.6
# geeicht an 165 846 Meldungen zur Schneeoberfläche (7 Winter): so lange melden Leute noch «uneben»
TAU_SPUR_H, SPUR_CM = 96.0, 10.0                   # verblasst in 4 Tagen oder unter 10 cm Neuschnee (e-fach)
# Grenzen der Zustände
ANTEIL_WENIG, ANTEIL_VIEL = 0.30, 0.60             # Windspur am Fleck: ab 0.3 melden doppelt so viele «uneben» wie sonst,
                                                   # ab 0.6 mehr Leute «uneben» als «locker» (ergebnisse.md)
CM_SPUERBAR, CM_ABLAGERUNG = 1.0, 5.0
FEHLT = 0.5                                        # abgetragen: mindestens die Hälfte des Neuschnees ist weg


def alterung(ta):
    """Anteil des losen Schnees, der nach einer Stunde noch lose ist (Lufttemperatur in Grad)."""
    f = np.interp(np.asarray(ta, float), [-12.0, -6.0, -2.0, 0.5, 3.0], [1.4, 1.0, 0.55, 0.25, 0.10])
    return np.exp(-1.0 / np.maximum(TAU_LOSE_H * f, 2.0))


def anteil(q):
    """Anteil des losen Schnees, den der Wind in dieser Stunde bewegt."""
    return 1.0 - np.exp(-K * np.maximum(np.nan_to_num(q), 0.0) ** HOCH)


@dataclass
class Vorrat:
    """Zustand eines Orts (Zahlen oder Felder gleicher Form). Alles in cm, ausser wo angegeben."""
    lose: np.ndarray                               # noch lose, bewegbar
    frisch: np.ndarray                             # vor kurzem verfrachtet (klingt mit 18 h ab)
    dran: np.ndarray                               # loser Schnee, der dem Wind ausgesetzt war (gleiches Abklingen wie lose)
    weg: np.ndarray                                # davon verfrachtet

    @classmethod
    def leer(cls, form):
        return cls(*(np.zeros(form, np.float64) for _ in range(4)))


def stunde(v: Vorrat, neu_cm, ta, q, gebunden=False):
    """Eine Stunde weiter. neu_cm: Neuschnee, ta: Lufttemperatur, q: Verfrachtung am Ort, gebunden: Oberfläche
    war nass, hat geregnet oder trägt eine Sonnenkruste (dann holt der Wind nichts mehr)."""
    a = alterung(ta)
    lose = np.where(gebunden, 0.0, v.lose * a) + neu_cm
    b = lose * anteil(q)
    v.dran = np.where(gebunden, 0.0, v.dran * a) + neu_cm
    v.weg = np.where(gebunden, 0.0, v.weg * a) + b
    v.lose = lose - b
    v.frisch = v.frisch * np.exp(-1.0 / TAU_FRISCH_H) + b
    return v


def hang_im_wind(neigung, hangrichtung, wind):
    """Lee (+) oder Luv (-) am Hang: Gefälle in Windrichtung, 1 = 30 Grad steil und genau im Lee.
    neigung in Grad; hangrichtung: wohin der Hang schaut; wind: woher er kommt (beide Grad ab Nord)."""
    g = np.tan(np.radians(np.asarray(neigung, float))) / np.tan(np.radians(30.0))
    return -g * np.cos(np.radians(np.asarray(hangrichtung, float) - np.asarray(wind, float)))


def netto(fang, lee=0.0):
    """cm Gewinn (+) oder Verlust (-) je cm bewegtem Schnee. fang: feste Karte (muster.py), lee: hang_im_wind."""
    return np.clip(np.asarray(fang, float) + LEE * np.clip(np.asarray(lee, float), -1.0, 1.0), NETTO_MIN, NETTO_MAX)


def zustand(spur, spur_grat, quelle, n):
    """(Zustand, Ablagerung in cm) je Fleck.

    spur       Windspur am Fleck selbst, 0..1
    spur_grat  Windspur am freien Grat: Anteil des Neuschnees, der in der Gegend unterwegs war
    quelle     cm, die in der Gegend verfrachtet wurden: Nachschub für Mulden und Lee
    n          Gewinn oder Verlust am Fleck je cm bewegtem Schnee (netto)
    """
    spur, spur_grat, quelle, n = np.broadcast_arrays(*(np.asarray(v, float) for v in (spur, spur_grat, quelle, n)))
    ablage = np.maximum(n, 0.0) * quelle
    z = np.full(spur.shape, UNGESTOERT, np.int8)
    z = np.where(spur >= ANTEIL_WENIG, VERBLASEN, z)
    z = np.where(spur >= ANTEIL_VIEL, WINDGEPRESST, z)
    z = np.where((spur >= ANTEIL_VIEL) & (-n * spur_grat >= FEHLT), ABGETRAGEN, z)
    z = np.where(ablage >= CM_ABLAGERUNG, ABGELAGERT, z)
    return z.astype(np.int8), ablage


def reihe(neu_cm, ta, q, gebunden=None):
    """Zeitreihe an vielen Orten, Felder (Orte, Stunden). Mit q am freien Grat (feld.transport) braucht die App davon
    je Wetterpunkt, Höhenband und Stunde nur
        quelle   cm, die der Wind am freien Grat verfrachtet hat (altert wie loser Schnee)
        spur     Windspur am freien Grat, 0..1
    und die Windrichtung (feld.richtung); den Rest macht `fleck` mit den festen 50-m-Karten. Dazu zum Prüfen:
        dran     cm loser Schnee, die dem Wind ausgesetzt waren
        bewegt   Anteil davon, den der Wind verfrachtet hat
        frisch   cm frischer Triebschnee (klingt mit rund 18 h ab), Mass fürs Lawinenbulletin"""
    neu_cm, ta, q = (np.asarray(x, float) for x in (neu_cm, ta, q))
    v = Vorrat.leer(neu_cm.shape[0])
    spur = np.zeros(neu_cm.shape[0])
    out = {k: np.zeros(neu_cm.shape, np.float32) for k in ("quelle", "spur", "dran", "bewegt", "frisch")}
    for t in range(neu_cm.shape[1]):
        stunde(v, neu_cm[:, t], ta[:, t], q[:, t], False if gebunden is None else np.asarray(gebunden)[:, t])
        b = v.weg / np.maximum(v.dran, 1e-3)
        spur = np.maximum(spur * np.exp(-1.0 / TAU_SPUR_H - np.nan_to_num(neu_cm[:, t]) / SPUR_CM), np.where(v.weg >= CM_SPUERBAR, b, 0.0))
        for k, x in (("quelle", v.weg), ("spur", spur), ("dran", v.dran), ("bewegt", b), ("frisch", v.frisch)):
            out[k][:, t] = x
    return out


def anteil_am_fleck(bewegt_grat, E, dz=0.0):
    """Vom Anteil (oder der Windspur) am freien Grat auf einen Fleck mit Exposition E, dz Meter über dem Bezug.

    Gleiches Gesetz wie je Stunde, in einem Schritt: Fehler gegen die volle Stundenrechnung im Mittel 0.01 bis 0.03
    (149 Regionen, 3 Winter), Zustand zu 95 bis 98 % derselbe."""
    x = np.exp(HOCH * (np.asarray(E, float) + feld.KZ * np.asarray(dz, float) / 1000.0 - feld.E0))
    return 1.0 - np.clip(1.0 - np.asarray(bewegt_grat, float), 1e-6, 1.0) ** x


def fleck(quelle, spur_grat, E, fang=None, lee=0.0, dz=0.0):
    """Die Karte: (Zustand, Ablagerung cm, Windspur am Fleck) für beliebig viele Flecken.

    E      Exposition ohne Windrichtung (feld.stroemung, Mittel der vier Achsen)
    fang   feste Karte (muster.lesen); fehlt sie, wird sie aus E geschätzt
    lee    hang_im_wind(Neigung, Hangrichtung, Wind)

    Kein Abzug für Wald: in bewaldeten 100-m-Feldern melden Leute nach Wind im gleichen Verhältnis öfter «uneben»
    wie im Offenen (sie fahren in Lichtungen); ein Abzug kostet dort zwei Drittel der Treffer (ergebnisse.md)."""
    ersatz = muster.aus_exposition(E)
    fang = ersatz if fang is None else np.where(np.isfinite(fang), fang, ersatz)
    b = anteil_am_fleck(spur_grat, E, dz)
    z, ablage = zustand(b, spur_grat, quelle, netto(fang, lee))
    return z, ablage, b
