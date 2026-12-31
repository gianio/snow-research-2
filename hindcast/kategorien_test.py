#!/usr/bin/env python3
"""Sind die Schneekategorien gut geschnitten? Drei Prüfungen, nur Kennzahlen (intern).

  sf       A) Beobachter-Paare (SF, alle Winter): gleicher Tag, ~1 km, gleiche Exposition. Welche
              Kategorien verwechseln zwei Menschen am selben Hang? Übereinstimmung und Kappa (Zufall
              herausgerechnet) für verschiedene Zuschnitte der Klassen.
           B) Krusten-Regel der App (sun_crust): Was meldeten Beobachter, wo die Regel Kruste sagt, nach
              Dicke des lockeren Schnees, den das Modell dort gleichzeitig rechnet? Und: ab wie viel
              lockerem Schnee sollte die Regel nicht mehr greifen (Schwelle aus einem Winter, geprüft im
              anderen), für die Regeln allein und wie live (RF_MAP, RF_KEEP_CRUST der App)?
  pr       Der Code einer App-PR gegen main an denselben Meldungen: was die Karte heute zeichnet, was sie rechnet, PR.
  profile  C) SLF-Schneeprofile: Wie oft liegt wenig lockerer Schnee direkt auf einer Kruste («Pulver auf
              Kruste»), wie oft bricht / trägt eine Kruste, und erkennt das Modell das?

Datenschutz: SF nur aus Secrets, Profile nur aus dem Cache des Laufs. Ausgegeben werden nur Summen;
Zellen mit weniger als MIN_N Fällen erscheinen als «<n». Kein Modell wird gespeichert.

  python hindcast/kategorien_test.py sf --model-dir model --app-dir app --exp "dl/out/model_c_kt_p120_*.jsonl"
  python hindcast/kategorien_test.py profile --model-dir model --app-dir app --exp "..." --profiles data/profiles_2024.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

CATS = ["LOOSE_NEW_SNOW", "LOOSE_FACETS", "SURFACE_HOAR_SMALL", "SURFACE_HOAR_LARGE", "MOIST", "HARD", "BREAKABLE", "UNEVEN"]
DE = ["locker neu", "locker kantig", "Reif klein", "Reif gross", "feucht", "tragfähig", "brüchig", "uneben (Wind)"]
SIDES = ("north", "south", "flat")
MIN_N = 10

SCHEMES = {
    "8 Kategorien wie gemeldet": [0, 1, 2, 3, 4, 5, 6, 7],
    "6: neu · alt-locker/Reif · feucht · trägt · bricht · uneben": [0, 1, 1, 1, 2, 3, 4, 5],
    "5: locker · feucht · trägt · bricht · uneben": [0, 0, 0, 0, 1, 2, 3, 4],
    "4: locker · feucht · trägt · bricht/uneben": [0, 0, 0, 0, 1, 2, 3, 3],
    "4: locker · feucht · Kruste (trägt+bricht) · uneben": [0, 0, 0, 0, 1, 2, 2, 3],
    "3: locker · feucht · Kruste/uneben": [0, 0, 0, 0, 1, 2, 2, 2],
    "3 gut · mittel · schlecht (locker | feucht, trägt | bricht, uneben)": [0, 0, 0, 0, 1, 1, 2, 2],
}


def hrs(t):
    return int(t[11:13]) + int(t[14:16]) / 60


def pairs_of(raw):
    """Alle Paare (Tag, 0.01°, Exposition): Arrays Kategorie a, b, Zeitabstand h, Distanz m, Winter."""
    grp = defaultdict(dict)
    for r in raw:
        for side in SIDES:
            c = r.get(side)
            if c in CATS:
                grp[(r["t"][:10], round(r["lat"], 2), round(r["lon"], 2), side)][(r["t"], r["lat"], r["lon"])] = CATS.index(c)
    out = []
    for (day, *_), g in grp.items():
        for (ka, a), (kb, b) in combinations(g.items(), 2):
            dm = np.hypot((ka[1] - kb[1]) * 111200, (ka[2] - kb[2]) * 111200 * np.cos(np.radians(ka[1])))
            y, m = int(day[:4]), int(day[5:7])
            out.append((a, b, abs(hrs(ka[0]) - hrs(kb[0])), dm, y if m >= 8 else y - 1))
    return np.array(out, float)


def matrix_of(P):
    M = np.zeros((8, 8))
    for a, b in P[:, :2].astype(int):
        M[a, b] += 0.5
        M[b, a] += 0.5
    return M


def agree(M, scheme):
    k = max(scheme) + 1
    A = np.zeros((k, k))
    for i in range(8):
        for j in range(8):
            A[scheme[i], scheme[j]] += M[i, j]
    n = A.sum()
    po = np.trace(A) / n
    m = A.sum(1) / n
    pe = float((m ** 2).sum())
    return po, (po - pe) / (1 - pe), A


def part_a(raw):
    L = ["## A. Was können zwei Menschen am selben Hang unterscheiden?", ""]
    P = pairs_of(raw)
    same = P[:, 0] == P[:, 1]
    cell = lambda q: f"{100 * same[q].mean():.0f} % ({int(q.sum())})" if q.sum() >= 30 else "–"
    dt, dm = P[:, 2], P[:, 3]
    TB = [(-1, 1e-9, "gleiche Minute"), (1e-9, 0.25, "≤ 15 min"), (0.25, 1, "≤ 1 h"), (1, 3, "1–3 h"), (3, 24, "> 3 h")]
    DB = [(-1, 1, "≤ 1 m"), (1, 30, "≤ 30 m"), (30, 100, "≤ 100 m"), (100, 300, "≤ 300 m"), (300, 5000, "> 300 m")]
    L += [f"{len(P)} Paare insgesamt. Anteil gleicher Kategorie (Anzahl) nach Zeitabstand und Distanz; sehr nahe Paare sind meist dieselbe Meldung:", "",
          "| | " + " | ".join(n for *_, n in DB) + " |", "|---|" + "---|" * len(DB)]
    for lo, hi, n in TB:
        L.append(f"| {n} | " + " | ".join(cell((dt > lo) & (dt <= hi) & (dm > a) & (dm <= b)) for a, b, _ in DB) + " |")
    L += ["", "Je Winter: " + ", ".join(f"{int(w)}/{(int(w) + 1) % 100:02d} {int((P[:, 4] == w).sum())} Paare" for w in sorted(set(P[:, 4]))) + ".", ""]
    for nm, q in (("Winter 2024/25 und 2025/26 (Präfix SF)", np.isin(P[:, 4], (2024, 2025))),
                  ("unabhängig: > 100 m auseinander und nicht gleiche Minute", (dm > 100) & (dt > 1e-9)),
                  ("streng: > 300 m auseinander und > 15 min", (dm > 300) & (dt > 0.25))):
        if q.sum() < 100:
            L.append(f"_{nm}: nur {int(q.sum())} Paare_")
            continue
        M = matrix_of(P[q])
        L += [f"### {nm}: {int(q.sum())} Paare", "", "| Zuschnitt | gleich | Kappa |", "|---|---|---|"]
        for k, sch in SCHEMES.items():
            a, kp, _ = agree(M, sch)
            L.append(f"| {k} | {100 * a:.0f} % | {kp:.2f} |")
        L += ["", "Zeile: eine Meldung; Spalte: was die andere sagt.", "", "| | n | " + " | ".join(DE) + " |", "|---|---|" + "---|" * 8]
        for i in range(8):
            n = M[i].sum()
            if n >= MIN_N:
                L.append(f"| {DE[i]} | {n:.0f} | " + " | ".join(("**%d %%**" if i == j else "%d %%") % round(100 * M[i, j] / n) for j in range(8)) + " |")
        L.append("")
    return L


# ── Modellzeilen ───────────────────────────────────────────────────────────

def load_rows(pattern, want, cl=None, RF=None, APP=None, make_ts=None):
    out = {}
    for f in sorted(glob.glob(pattern)):
        for line in open(f, encoding="utf-8"):
            m = json.loads(line)
            pid = m["profile_id"]
            app = m.get("app") or {}
            if pid not in want or pid in out or not app.get("m"):
                continue
            r = {"m": app["m"], "k6": int(app.get("k6", 1)), "elev": m.get("run_elev")}
            ser = app.get("ser") or {}
            tl = np.array(ser.get("top_lw") or [0.0], float)[-int(7 * 24 / float(ser.get("dt_h") or 2)):]
            on = tl >= 0.3
            r["melt_h"] = float(on.sum() * float(ser.get("dt_h") or 2))
            r["melt_max"] = float(tl.max())
            if RF is not None and m.get("model"):
                mod = m["model"]
                ts = make_ts(mod, False) if mod.get("layers") else {"n": 0}
                q = cl.assess_ski_quality(ts) if ts["n"] else {"label": "no_snow", "total_hs_cm": 0.0}
                x = APP.features(ts, q, m.get("run_elev"), m.get("run_slope"), m.get("run_aspect"), int(want[pid][5:7]))
                r["x"] = x[:len(APP.FEATURES)]
            out[pid] = r
    return out


def rf_proba(RF, X):
    """Wie surface_rf_app.proba_calibrated, aber über alle Zeilen auf einmal."""
    X = np.asarray(X, np.float32).astype(np.float64)
    k = len(RF["classes"])
    P = np.zeros((len(X), k))
    rows = np.arange(len(X))
    for t in RF["trees"]:
        l, r, f, th = (np.asarray(t[q]) for q in ("l", "r", "f", "t"))
        node = np.zeros(len(X), int)
        for _ in range(200):
            inner = l[node] != -1
            if not inner.any():
                break
            go = X[rows, np.where(inner, f[node], 0)] <= th[node]
            node = np.where(inner, np.where(go, l[node], r[node]), node)
        V = np.zeros((len(l), k))
        for i, v in t["v"].items():
            V[int(i)] = v
        P += V[node]
    P /= len(RF["trees"])
    cal = RF.get("calibration")
    if cal:
        Q = np.stack([np.interp(P[:, j], cal[c]["x"], cal[c]["y"]) if c in cal else np.zeros(len(P))
                      for j, c in enumerate(RF["classes"])], 1)
        s = Q.sum(1, keepdims=True)
        P = np.where(s > 0, Q / np.maximum(s, 1e-12), P)
    return P


def metric(rows, ids, k):
    return np.array([float(rows[i]["m"].get(k) or 0.0) for i in ids])


ARGS = ("total_hs_cm", "powder_depth_cm", "crust_thick_cm", "surface_density", "surface_lw", "soft_top_cm",
        "mf_base_cm", "refrozen", "powder_facet", "wind_scour")
# Kartenklasse -> Gruppe: 0 locker, 1 feucht, 2 Kruste/hart, -1 sonst
G_OF = {3: 0, 4: 0, 5: 0, 8: 0, 9: 0, 11: 0, 6: 1, 7: 1, 1: 2, 2: 2, 12: 2, 10: -1, 0: -1}
Y_OF = np.array([0, 0, 0, 0, 1, 2, 2, -1])


def tf(y, g):
    """Treffer, Fehlalarm je Gruppe und Mittel aus Treffer − Fehlalarm."""
    r = [((g[y == c] == c).mean(), (g[y != c] == c).mean()) for c in range(3)]
    return r, float(np.mean([a - b for a, b in r]))


VAR = ("nur Regeln", "RF allein (RF_KEEP_CRUST 0)", "heute (RF, Regel-Kruste bleibt)", "Regel-Kruste nur < 5 cm locker", "Regel-Kruste nur < 8 cm locker",
       "Regel-Kruste nur < 5 cm, RF «nass» geht vor")
K12 = {3: "Pulver 0–10 cm", 4: "Pulver 10–20 cm", 5: "Pulver 20–30 cm", 8: "Pulver 30–40 cm", 9: "Pulver > 40 cm", 11: "lockerer Altschnee (kantig)",
       2: "Kruste", 1: "durchgehend hart", 12: "gesetzt / kompakt", 6: "Sulz", 7: "nass / faul", 10: "dünne Schneedecke", 0: "kein / wenig Schnee"}


def variants(C, m, sun, rf, klassen=False):
    """Karte je Variante (Gruppe oder Kartenklasse 0–12); ändert nur, was die App über RF_KEEP_CRUST und die Sonnenkruste entscheidet."""
    pw, hs = m["powder_depth_cm"], m["total_hs_cm"]
    args = [m[k] for k in ARGS]
    g = (lambda lab: np.asarray(lab, int)) if klassen else (lambda lab: np.array([G_OF[int(v)] for v in lab]))
    keep = C.RF_KEEP_CRUST
    lim = lambda x: np.where(pw < x, sun, 0.0)
    out = {VAR[0]: g(C.classify_ski6(*args, sun=sun, rf=None))}
    try:
        C.RF_KEEP_CRUST = 0.0
        out[VAR[1]] = g(C.classify_ski6(*args, sun=sun, rf=rf))
        frei = C.classify_ski6(*args, sun=lim(5), rf=rf)
        C.RF_KEEP_CRUST = 1.0
        out[VAR[2]] = g(C.classify_ski6(*args, sun=sun, rf=rf))
        halt = C.classify_ski6(*args, sun=lim(5), rf=rf)
        out[VAR[3]] = g(halt)
        out[VAR[4]] = g(C.classify_ski6(*args, sun=lim(8), rf=rf))
        nass = C.rf_class(rf) == C.RF_CLASSES.index("wet")
        out[VAR[5]] = g(np.where(nass, frei, halt))
    finally:
        C.RF_KEEP_CRUST = keep
    return out


def klassen_tabelle(lab, kat, namen):
    """Wenn die Karte X zeigt: Was wurde beobachtet? kat = Index in namen."""
    L = ["| Karte zeigt | n | Anteil | " + " | ".join(namen) + " |", "|---|---|---|" + "---|" * len(namen)]
    for k, nm in K12.items():
        q = lab == k
        n = int(q.sum())
        if n < 30:
            if n:
                L.append(f"| {nm} | <30 | {100 * q.mean():.1f} % |" + " |" * len(namen))
            continue
        c = np.bincount(kat[q], minlength=len(namen)) / n * 100
        L.append(f"| {nm} | {n} | {100 * q.mean():.0f} % | " + " | ".join(f"{v:.0f} %" for v in c) + " |")
    c = np.bincount(kat, minlength=len(namen)) / len(kat) * 100
    L.append(f"| _alle_ | {len(kat)} | 100 % | " + " | ".join(f"{v:.0f} %" for v in c) + " |")
    return L + [""]


def variant_table(y, V, grp, wahl, nm3=("locker", "feucht", "Kruste/hart")):
    """Tabelle Treffer / Fehlalarm je Variante und je Gruppe (Winter), dazu Differenzen mit 95 %-Bereich (Tage gezogen)."""
    L = []
    use = y >= 0
    for w in sorted(set(grp)):
        q = use & (grp == w)
        if q.sum() < 100 or min((y[q] == c).sum() for c in range(3)) < MIN_N:
            continue
        L += [f"**{w}** ({int(q.sum())} Ziele: " + ", ".join(f"{nm3[c]} {int((y[q] == c).sum())}" for c in range(3)) + ")", "",
              "| Variante | Mittel T − F | " + " | ".join(nm3) + " | richtig |", "|---|---|---|---|---|---|"]
        for k, g in V.items():
            r, mj = tf(y[q], g[q])
            L.append(f"| {k} | {mj:+.3f} | " + " | ".join(f"{100 * a:.0f} / {100 * b:.0f} %" for a, b in r) + f" | {100 * (g[q] == y[q]).mean():.0f} % |")
        # Tage ziehen: Meldungen eines Tages hängen zusammen
        days = wahl[q]
        ud, di = np.unique(days, return_inverse=True)
        yy = y[q]
        cnt = {}
        for k, g in V.items():
            gg = g[q]
            T = np.zeros((len(ud), 3, 2))     # Treffer, Fehlalarm je Tag
            for c in range(3):
                T[:, c, 0] = np.bincount(di, (gg == c) & (yy == c), len(ud))
                T[:, c, 1] = np.bincount(di, (gg == c) & (yy != c), len(ud))
            cnt[k] = T
        N = np.stack([np.stack([np.bincount(di, yy == c, len(ud)), np.bincount(di, yy != c, len(ud))], 1) for c in range(3)], 1)
        rng = np.random.default_rng(0)
        B = rng.multinomial(len(ud), np.ones(len(ud)) / len(ud), 1000).astype(float)
        den = np.einsum("bd,dck->bck", B, N)
        sc = {k: (np.einsum("bd,dck->bck", B, T) / np.maximum(den, 1)) for k, T in cnt.items()}
        sc = {k: (v[..., 0] - v[..., 1]).mean(1) for k, v in sc.items()}
        L.append("")
        for a_, b_ in ((VAR[2], VAR[3]), (VAR[2], VAR[1]), (VAR[1], VAR[3]), (VAR[2], VAR[5]), (VAR[1], VAR[5])):
            d = sc[b_] - sc[a_]
            j = tf(yy, V[b_][q])[1] - tf(yy, V[a_][q])[1]
            L.append(f"- {a_} → {b_}: {j:+.3f} (95 %: {np.percentile(d, 2.5):+.3f} bis {np.percentile(d, 97.5):+.3f}, {len(ud)} Tage)")
        L.append("")
    return L


def sicherheit(C, RF, P, y, g, seas):
    """Weiss das Modell, wann es unsicher ist? Wahrscheinlichkeit der gezeigten Gruppe (Summe der RF-Klassen) gegen richtig."""
    j = {c: k for k, c in enumerate(RF["classes"])}
    W = np.array([dict(zip(C.RF_CLASSES, C.rf_weights())).get(c, 1.0) for c in RF["classes"]])
    grp = {0: ("powder", "faceted"), 1: ("wet",), 2: ("crust", "hard")}
    L = ["### Schraffur «unsicher»: Wie oft stimmt die gezeigte Gruppe?", "",
         "Gruppen locker / feucht / Kruste+hart; Wahrscheinlichkeit der gezeigten Gruppe aus dem RF der App (Variante mit 5-cm-Grenze). "
         "Uneben gemeldete Ziele zählen hier als falsch, weil die Karte sie nicht zeigen kann.", ""]
    for nm, Q in (("Wahrscheinlichkeit wie berechnet", P), ("mit den Gewichten der App", P * W / (P * W).sum(1, keepdims=True))):
        pg = np.stack([sum(Q[:, j[c]] for c in grp[k] if c in j) for k in range(3)], 1)
        q = g >= 0
        ps = np.where(q, pg[np.arange(len(g)), np.maximum(g, 0)], 0.0)
        ok = g == y
        L += [f"**{nm}**", "", "| Wahrscheinlichkeit | " + " | ".join(f"{w}: Anteil Orte | richtig" for w in sorted(set(seas))) + " |", "|---|" + "---|---|" * len(set(seas))]
        for lo, hi in ((0, .3), (.3, .4), (.4, .5), (.5, .6), (.6, .7), (.7, .8), (.8, 1.01)):
            c = []
            for w in sorted(set(seas)):
                z = q & (seas == w) & (ps >= lo) & (ps < hi)
                c.append(f"{100 * z.sum() / (q & (seas == w)).sum():.0f} % | " + (f"{100 * ok[z].mean():.0f} %" if z.sum() >= 100 else "–"))
            L.append(f"| {lo:.1f}–{min(hi, 1):.1f} | " + " | ".join(c) + " |")
        L.append("")
        for t in (.5, .6):
            c = []
            for w in sorted(set(seas)):
                z = q & (seas == w)
                c.append(f"{w}: sicher {100 * (ps[z] >= t).mean():.0f} % der Orte, dort {100 * ok[z & (ps >= t)].mean():.0f} % richtig; schraffiert {100 * ok[z & (ps < t)].mean():.0f} %")
            L.append(f"- Schraffur unter {t:.1f}: " + " · ".join(c))
        L.append("")
    # je gezeigter Gruppe
    L += ["Je gezeigter Gruppe (beide Winter): Anteil richtig, wenn die Regel-Kruste und der RF dieselbe Gruppe sagen, sonst:", "",
          "| Karte zeigt | n einig | richtig | n uneinig | richtig |", "|---|---|---|---|---|"]
    top = np.stack([sum((P * W)[:, j[c]] for c in grp[k] if c in j) for k in range(3)], 1).argmax(1)
    for k, nm in ((0, "locker"), (1, "feucht / nass"), (2, "Kruste / hart")):
        z = g == k
        e, u = z & (top == k), z & (top != k)
        L.append(f"| {nm} | {int(e.sum())} | " + (f"{100 * ok[e].mean():.0f} %" if e.sum() >= 30 else "–") + f" | {int(u.sum()) if u.sum() >= 30 else '<30'} | " + (f"{100 * ok[u].mean():.0f} %" if u.sum() >= 30 else "–") + " |")
    return L + [""]


def part_b(raw, a):
    import sf_ml as SM
    import run_model as RM
    import surface_rf_app as APP
    from surface_rf_train import make_ts
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from variant_a import classify as cl
    C, _SP, _W = RM._load_app(a.app_dir)
    RF = APP.load(str(Path(a.app_dir) / "variant_a" / "data" / "surface_rf.json.gz"))
    lab = SM.labels(raw)
    want = {p: v["t"] for p, v in lab.items()}
    rows = load_rows(a.exp, want, cl, RF, APP, make_ts)
    ids = sorted(i for i in rows if "x" in rows[i])
    L = ["## B. Krusten-Regel gegen Beobachtungen", ""]
    if not ids:
        return L + ["_keine Modellzeilen_", ""]
    y8 = np.array([lab[i]["y"] for i in ids])
    seas = np.array([SM.season_of(lab[i]["t"]) for i in ids])
    side = np.array([lab[i]["side"] for i in ids])
    m = {k: metric(rows, ids, k) for k in ARGS + ("sun_crust",)}
    P = rf_proba(RF, [rows[i]["x"] for i in ids])
    chk = np.array([APP.proba_calibrated(RF, rows[i]["x"]) for i in ids[:40]])
    assert np.abs(chk - P[:40]).max() < 1e-6, "RF vektorisiert weicht ab"
    rf = {f"rf_{c}": P[:, j] for j, c in enumerate(RF["classes"])}
    hs, pw, lw, sun = m["total_hs_cm"], m["powder_depth_cm"], m["surface_lw"], m["sun_crust"]

    def k6(limit, live):
        s = np.where(pw < limit, sun, 0.0)
        return C.classify_ski6(*[m[k] for k in ARGS], sun=s, rf=rf if live else None)

    base = k6(1e9, False)
    L += [f"{len(ids)} Ziele, Winter " + ", ".join(f"{w} {int((seas == w).sum())}" for w in sorted(set(seas))) +
          f". App-Stand: SUN_BURY_CM {C.SUN_BURY_CM:g}, SUN_MELT_LW {C.SUN_MELT_LW:g}, RF_MAP {C.RF_MAP:g}, RF_KEEP_CRUST {C.RF_KEEP_CRUST:g}.", "",
          "Wo die Karte wegen der Sonnenkrusten-Regel «Kruste» zeigt: Was wurde beobachtet?", "",
          "| lockerer Schnee im Modell | n | locker (neu, kantig, Reif) | feucht | tragfähig | brüchig | uneben |", "|---|---|---|---|---|---|---|"]
    hit = (base == 2) & (sun >= 0.5) & (hs >= C.THIN_COVER_HS)
    bins = [(0, 2), (2, 5), (5, 10), (10, 15), (15, 20), (20, 30), (30, 999)]

    def line(nm, q):
        n = int(q.sum())
        if n < MIN_N:
            return f"| {nm} | <{MIN_N} | | | | | |"
        c = np.bincount(y8[q], minlength=8) / n * 100
        return f"| {nm} | {n} | {c[:4].sum():.0f} % | {c[4]:.0f} % | {c[5]:.0f} % | {c[6]:.0f} % | {c[7]:.0f} % |"

    for lo, hi in bins:
        L.append(line(f"{lo}–{hi} cm" if hi < 999 else f"> {lo} cm", hit & (pw >= lo) & (pw < hi)))
    L.append(line("alle", hit))
    L.append(line("_zum Vergleich: alle Ziele_", np.ones(len(ids), bool)))
    L += ["", "Dasselbe je Winter, Anteil «locker» / «Kruste (trägt + bricht)»:", "",
          "| lockerer Schnee im Modell | " + " | ".join(sorted(set(seas))) + " |", "|---|" + "---|" * len(set(seas))]
    for lo, hi in bins:
        cells = []
        for w in sorted(set(seas)):
            q = hit & (pw >= lo) & (pw < hi) & (seas == w)
            if q.sum() < MIN_N:
                cells.append(f"<{MIN_N}")
                continue
            c = np.bincount(y8[q], minlength=8) / q.sum() * 100
            cells.append(f"{c[:4].sum():.0f} / {c[5] + c[6]:.0f} % (n {int(q.sum())})")
        L.append(f"| {lo}–{hi} cm | " + " | ".join(cells) + " |" if hi < 999 else f"| > {lo} cm | " + " | ".join(cells) + " |")
    # Schwelle
    y = Y_OF[y8]
    use = y >= 0
    lim = [5, 8, 10, 12, 15, 20, 25, 30, 1e9]
    G = {(live, x): np.array([G_OF[int(v)] for v in k6(x, live)]) for live in (False, True) for x in lim}
    winters = sorted(set(seas))
    L += ["", "Krusten-Regel nur, wenn das Modell weniger lockeren Schnee rechnet als X (Mittel Treffer − Fehlalarm; Kruste und locker je Treffer / Fehlalarm):", ""]
    for live in (False, True):
        L += [f"**{'wie live (RF)' if live else 'nur Regeln'}**", "",
              "| X | " + " | ".join(f"{w}: Mittel | Kruste | locker" for w in winters) + " |", "|---|" + "---|---|---|" * len(winters)]
        for x in lim:
            c = []
            for w in winters:
                q = use & (seas == w)
                r, mj = tf(y[q], G[(live, x)][q])
                c.append(f"{mj:+.3f} | {100 * r[2][0]:.0f} / {100 * r[2][1]:.0f} % | {100 * r[0][0]:.0f} / {100 * r[0][1]:.0f} %")
            L.append(f"| {'heute (keine Grenze)' if x > 1e8 else f'{x:g} cm'} | " + " | ".join(c) + " |")
        L.append("")
        if len(winters) == 2:
            for wtr, wte in ((winters[0], winters[1]), (winters[1], winters[0])):
                qtr, qte = use & (seas == wtr), use & (seas == wte)
                best = max(lim, key=lambda x: tf(y[qtr], G[(live, x)][qtr])[1])
                j0, j1 = tf(y[qte], G[(live, 1e9)][qte])[1], tf(y[qte], G[(live, best)][qte])[1]
                L.append(f"- Grenze aus {wtr}: {'keine' if best > 1e8 else f'{best:g} cm'}; im anderen Winter {wte}: {j0:+.3f} → {j1:+.3f} ({j1 - j0:+.3f})")
        L.append("")
    V = variants(C, m, sun, rf)
    L += ["### Schalter der App im Vergleich", "",
          "Dieselben Meldungen, je Winter; Treffer / Fehlalarm. Bereich: Tage zufällig neu gezogen.", ""]
    L += variant_table(y, V, seas, np.array([lab[i]["t"][:10] for i in ids]))
    V12 = variants(C, m, sun, rf, klassen=True)
    for k in (VAR[2], VAR[5]):
        L += [f"Wenn die Karte eine Klasse zeigt, was wurde gemeldet? Stand: {k}", ""] + klassen_tabelle(V12[k], y8, DE)
    # feinere Grenzen für die empfohlene Variante (RF «nass» geht vor)
    keep_ = C.RF_KEEP_CRUST
    nass = C.rf_class(rf) == C.RF_CLASSES.index("wet")
    fein = {}
    try:
        for x in (0, 1, 2, 3, 4, 5, 6, 8, 10):
            sx = np.where(pw < x, sun, 0.0)
            C.RF_KEEP_CRUST = 0.0
            fr = C.classify_ski6(*[m[k] for k in ARGS], sun=sx, rf=rf)
            C.RF_KEEP_CRUST = 1.0
            ha = C.classify_ski6(*[m[k] for k in ARGS], sun=sx, rf=rf)
            fein[x] = np.array([G_OF[int(v)] for v in np.where(nass, fr, ha)])
    finally:
        C.RF_KEEP_CRUST = keep_
    L += ["Feinere Grenzen für «Regel-Kruste nur < X, RF nass geht vor»:", "",
          "| X | " + " | ".join(f"{w}: Mittel | Kruste | locker | richtig | Karte zeigt Kruste" for w in winters) + " |", "|---|" + "---|---|---|---|---|" * len(winters)]
    for x, g in fein.items():
        c = []
        for w in winters:
            q = use & (seas == w)
            r, mj = tf(y[q], g[q])
            c.append(f"{mj:+.3f} | {100 * r[2][0]:.0f} / {100 * r[2][1]:.0f} % | {100 * r[0][0]:.0f} / {100 * r[0][1]:.0f} % | {100 * (g[q] == y[q]).mean():.1f} % | {100 * (g[seas == w] == 2).mean():.0f} %")
        L.append(f"| {x} cm | " + " | ".join(c) + " |")
    L.append("")
    L += sicherheit(C, RF, P, y, V[VAR[5]], seas)
    # Schmelzstärke: hilft sie dort, wo das Modell lockeren Schnee rechnet?
    mh = np.array([rows[i]["melt_h"] for i in ids])
    MB = [(0, 6), (6, 12), (12, 24), (24, 48), (48, 999)]
    L += ["Wo die Regel greift, nach Stunden mit Schmelzwasser oben in den letzten 7 Tagen: «locker» / «Kruste» in den Beobachtungen:", "",
          "| lockerer Schnee im Modell | " + " | ".join(f"{a}–{b} h" if b < 999 else f"> {a} h" for a, b in MB) + " |", "|---|" + "---|" * len(MB)]
    for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 999)):
        cells = []
        for a_, b_ in MB:
            q = hit & (pw >= lo) & (pw < hi) & (mh >= a_) & (mh < b_)
            if q.sum() < MIN_N:
                cells.append(f"<{MIN_N}")
                continue
            c = np.bincount(y8[q], minlength=8) / q.sum() * 100
            cells.append(f"{c[:4].sum():.0f} / {c[5] + c[6]:.0f} % (n {int(q.sum())})")
        L.append(f"| {lo}–{hi if hi < 999 else '…'} cm | " + " | ".join(cells) + " |")

    def k6m(x, h_):
        s_ = np.where((pw < x) | (mh >= h_), sun, 0.0)
        return np.array([G_OF[int(v)] for v in C.classify_ski6(*[m[k] for k in ARGS], sun=s_, rf=rf)])

    grid = [(x, h_) for x in (5, 8, 10, 15) for h_ in (24, 36, 48, 72, 96, 1e9)]
    GM = {g: k6m(*g) for g in grid}
    L += ["", "Regel «Kruste, wenn lockerer Schnee < X oder Schmelzstunden ≥ H» (wie live), Grenzen aus einem Winter, geprüft im anderen:", ""]
    if len(winters) == 2:
        for wtr, wte in ((winters[0], winters[1]), (winters[1], winters[0])):
            qtr, qte = use & (seas == wtr), use & (seas == wte)
            best = max(grid, key=lambda g: tf(y[qtr], GM[g][qtr])[1])
            r, mj = tf(y[qte], GM[best][qte])
            r5, m5 = tf(y[qte], G[(True, 5)][qte])
            r0, m0 = tf(y[qte], G[(True, 1e9)][qte])
            L.append(f"- Grenzen aus {wtr}: X {best[0]:g} cm, H {'keine' if best[1] > 1e8 else f'{best[1]:g} h'}; in {wte}: heute {m0:+.3f}, nur X = 5 cm {m5:+.3f}, "
                     f"mit H {mj:+.3f} (Kruste {100 * r[2][0]:.0f} / {100 * r[2][1]:.0f} %, locker {100 * r[0][0]:.0f} / {100 * r[0][1]:.0f} %)")
    L.append("")
    # trägt / bricht unter beobachteter Kruste
    kr = np.isin(y8, (5, 6))
    L += ["Unter beobachteter Kruste: Anteil «brüchig» nach lockerem Schnee im Modell (alle Ziele / nur wo die Karte Kruste zeigt):", "",
          "| lockerer Schnee im Modell | " + " | ".join(winters) + " | wo Karte Kruste zeigt |", "|---|" + "---|" * (len(winters) + 1)]
    for lo, hi in bins:
        cells = []
        for q in [kr & (seas == w) for w in winters] + [kr & hit]:
            q = q & (pw >= lo) & (pw < hi)
            cells.append(f"{100 * (y8[q] == 6).mean():.0f} % (n {int(q.sum())})" if q.sum() >= MIN_N else f"<{MIN_N}")
        L.append(f"| {lo}–{hi if hi < 999 else '…'} cm | " + " | ".join(cells) + " |")

    def auc(x, pos):
        r_ = np.argsort(np.argsort(x + 1e-9 * np.arange(len(x)))).astype(float)
        n1, n0 = pos.sum(), (~pos).sum()
        return (r_[pos].sum() - n1 * (n1 - 1) / 2) / (n1 * n0)

    L += ["", "Wie gut trennt ein einzelner Modellwert «brüchig» von «tragfähig»? (AUC, 0.5 = gar nicht, 1 = perfekt)", "",
          "| Modellwert | " + " | ".join(winters) + " |", "|---|" + "---|" * len(winters)]
    for nm, x in (("lockerer Schnee (cm)", pw), ("Schneehöhe", hs), ("gefrorene Unterlage (cm)", -m["mf_base_cm"]), ("Schmelzstunden 7 Tage", -mh),
                  ("Krustendicke", -m["crust_thick_cm"]), ("Dichte oben", -m["surface_density"])):
        L.append(f"| {nm} | " + " | ".join(f"{auc(x[kr & (seas == w)], y8[kr & (seas == w)] == 6):.2f}" for w in winters) + " |")
    L.append("")
    # Exposition
    L += ["Wo die Regel greift, je Exposition: Anteil «locker» / «Kruste» in den Beobachtungen:", "",
          "| lockerer Schnee im Modell | Nord | Süd | flach |", "|---|---|---|---|"]
    for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 999)):
        cells = []
        for sd in SIDES:
            q = hit & (pw >= lo) & (pw < hi) & (side == sd)
            if q.sum() < MIN_N:
                cells.append(f"<{MIN_N}")
                continue
            c = np.bincount(y8[q], minlength=8) / q.sum() * 100
            cells.append(f"{c[:4].sum():.0f} / {c[5] + c[6]:.0f} % (n {int(q.sum())})")
        L.append(f"| {lo}–{hi if hi < 999 else '…'} cm | " + " | ".join(cells) + " |")
    return L + [""]


# ── Profile ────────────────────────────────────────────────────────────────

LOOSE_FORMS = {"PP", "PPgp", "DF", "FC", "FCxr", "DH", "SH"}


def _thick(x):
    return max(0.0, float(x.get("top") or 0) - float(x.get("bottom") or 0))


def _hard(x):
    return bool(x.get("crust")) or x.get("form") == "IF" or (x.get("form") == "MF" and (x.get("hardness") or 0) >= 3)


def surface_of(layers):
    """Oberfläche für den Ski aus den beobachteten Schichten: (Klasse, lockere Auflage cm)."""
    S = list(reversed(layers or []))
    if not S:
        return None, None
    if S[0].get("wet") is not None and S[0]["wet"] >= 3:
        return "nass", 0.0
    loose, i = 0.0, 0
    for i, x in enumerate(S):
        soft = (x.get("hardness") is None or x["hardness"] <= 2.0) and not x.get("crust")
        if (soft and x.get("form") in LOOSE_FORMS) or (x.get("form") == "RG" and not x.get("crust") and (x.get("hardness") or 5) <= 1.5):
            loose += _thick(x)
        else:
            break
    else:
        return "Pulver", loose
    under = S[i]
    if _hard(under):
        t, j = 0.0, i
        while j < len(S) and _hard(S[j]):
            t += _thick(S[j])
            j += 1
        soft_below = 0.0
        while j < len(S) and not _hard(S[j]) and (S[j].get("hardness") or 0) <= 2.0:
            soft_below += _thick(S[j])
            j += 1
        breaks = t <= 6.0 and soft_below >= 10.0
        if loose < 3.0:
            return ("Kruste bricht" if breaks else "Kruste trägt"), loose
        if loose <= 12.0:
            return ("Pulver auf Kruste (bricht)" if breaks else "Pulver auf Kruste (trägt)"), loose
        return "Pulver", loose
    if loose >= 5.0:
        return "Pulver", loose
    return "gesetzt / windgepresst / hart", loose


def part_c(a):
    recs = [json.loads(l) for p in a.profiles for f in sorted(glob.glob(p)) for l in open(f, encoding="utf-8")]
    recs = {r["id"]: r for r in recs if r.get("layers") and not str(r["id"]).startswith(("sf_", "fp_", "case_"))}
    obs = {i: surface_of(r["layers"]) for i, r in recs.items()}
    obs = {i: o for i, o in obs.items() if o[0]}
    n = len(obs)
    L = [f"## C. SLF-Profile ({', '.join(Path(p).stem for p in a.profiles)}): {n} mit Schichten", ""]
    if not n:
        return L
    cnt = Counter(o[0] for o in obs.values())
    L += ["| Oberfläche aus den Schichten | n | Anteil |", "|---|---|---|"] + [f"| {k} | {v} | {100 * v / n:.0f} % |" for k, v in cnt.most_common()]
    pak = {i for i, o in obs.items() if o[0].startswith("Pulver auf")}
    app_cat = Counter(recs[i].get("surface") for i in pak)
    L += ["", f"«Pulver auf Kruste» (3–12 cm locker auf Kruste): {len(pak)} von {n}. Heute zählt die App das als: " +
          ", ".join(f"{k} {v}" for k, v in app_cat.most_common()) + ".", ""]
    rows = load_rows(a.exp, {i: recs[i]["t"] for i in obs})
    ids = sorted(rows)
    if len(ids) >= 50:
        pw, sun, cr, mf, hs = (metric(rows, ids, k) for k in ("powder_depth_cm", "sun_crust", "crust_thick_cm", "mf_base_cm", "total_hs_cm"))
        yp = np.array([i in pak for i in ids])
        cand = {"Pulver 3–12 cm und Kruste (sun/crust) im Modell": (pw >= 3) & (pw < 12) & ((sun >= .5) | (cr >= .25)),
                "Pulver 3–12 cm und gefrorene Unterlage ≥ 3 cm": (pw >= 3) & (pw < 12) & (mf >= 3),
                "Pulver 3–12 cm": (pw >= 3) & (pw < 12)}
        L += [f"Erkennt das Modell «Pulver auf Kruste»? ({len(ids)} Profile mit Modell, davon {int(yp.sum())} beobachtet)", "",
              "| Regel im Modell | richtig erkannt | von beobachteten | falsch gezeigt | von übrigen |", "|---|---|---|---|---|"]
        for k, v in cand.items():
            L.append(f"| {k} | {int((v & yp).sum())} | {int(yp.sum())} | {int((v & ~yp).sum())} | {int((~yp).sum())} |")
        kl = np.array([obs[i][0] for i in ids])
        L += ["", "Modell je beobachteter Oberfläche (Median lockerer Schnee cm; Anteil Sonnenkrusten-Regel an):", "",
              "| beobachtet | n | lockerer Schnee Modell | Regel an |", "|---|---|---|---|"]
        for k, _ in cnt.most_common():
            q = kl == k
            if q.sum() >= MIN_N:
                L.append(f"| {k} | {int(q.sum())} | {np.median(pw[q]):.0f} | {100 * (sun[q] >= .5).mean():.0f} % |")
    return L + [""] + part_d(a, recs)


CL_G1 = {"powder": 0, "faceted": 0, "wet": 1, "crust": 2, "hard": 2}     # beobachtete Oberfläche im Profil


def part_d(a, recs):
    """Dieselben Schalter gegen die Oberfläche in den SLF-Profilen (zweite, unabhängige Art Beobachtung)."""
    import run_model as RM
    import surface_rf_app as APP
    from surface_rf_train import make_ts
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from variant_a import classify as cl
    C, _SP, _W = RM._load_app(a.app_dir)
    RF = APP.load(str(Path(a.app_dir) / "variant_a" / "data" / "surface_rf.json.gz"))
    want = {i: r["t"] for i, r in recs.items() if r.get("surface") in CL_G1}
    rows = load_rows(a.exp, want, cl, RF, APP, make_ts)
    ids = sorted(i for i in rows if "x" in rows[i])
    L = ["## D. Krusten-Regel gegen SLF-Profile", ""]
    if len(ids) < 100:
        return L + [f"_nur {len(ids)} Profile mit Modell_", ""]
    ob = np.array([recs[i]["surface"] for i in ids])
    y = np.array([CL_G1[o] for o in ob])
    m = {k: metric(rows, ids, k) for k in ARGS + ("sun_crust",)}
    P = rf_proba(RF, [rows[i]["x"] for i in ids])
    rf = {f"rf_{c}": P[:, j] for j, c in enumerate(RF["classes"])}
    sun, pw, hs = m["sun_crust"], m["powder_depth_cm"], m["total_hs_cm"]
    base = C.classify_ski6(*[m[k] for k in ARGS], sun=sun, rf=None)
    hit = (base == 2) & (sun >= 0.5) & (hs >= C.THIN_COVER_HS)
    L += [f"{len(ids)} Profile mit Modell. Wo die Karte wegen der Sonnenkrusten-Regel «Kruste» zeigt, im Profil beobachtet "
          "(unabhängig vom RF, also ohne Vorteil aus dem Training):", "",
          "| lockerer Schnee im Modell | n | Pulver oder kantig | nass | Kruste | hart |", "|---|---|---|---|---|---|"]
    for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 999), (5, 999), (0, 999)):
        q = hit & (pw >= lo) & (pw < hi)
        n = int(q.sum())
        nm = "alle" if (lo, hi) == (0, 999) else (f"{lo}–{hi} cm" if hi < 999 else f"≥ {lo} cm")
        if n < MIN_N:
            L.append(f"| {nm} | <{MIN_N} | | | | |")
            continue
        L.append(f"| {nm} | {n} | {100 * np.isin(ob[q], ('powder', 'faceted')).mean():.0f} % | " +
                 " | ".join(f"{100 * (ob[q] == k).mean():.0f} %" for k in ("wet", "crust", "hard")) + " |")
    n = len(ids)
    L.append(f"| _zum Vergleich: alle Profile_ | {n} | {100 * np.isin(ob, ('powder', 'faceted')).mean():.0f} % | " +
             " | ".join(f"{100 * (ob == k).mean():.0f} %" for k in ("wet", "crust", "hard")) + " |")
    L += ["", "Schalter der App gegen die Profile (Achtung: der RF der App hat diese Profile im Training gesehen, das begünstigt jede Variante, die ihm mehr überlässt):", ""]
    L += variant_table(y, variants(C, m, sun, rf), np.array([Path(a.profiles[0]).stem] * n), np.array([recs[i]["t"][:10] for i in ids]))
    return L + part_e(recs, ids, m) + [""]


def part_e(recs, ids, m):
    """Wie genau ist die Pulvertiefe? Beobachtete lockere Auflage im Profil gegen powder_depth_cm und die fünf Stufen."""
    o = [surface_of(recs[i]["layers"]) for i in ids]
    q = np.array([k is not None and k.startswith("Pulver") for k, _ in o])
    ob = np.array([float(d or 0) for _, d in o])
    pw = m["powder_depth_cm"]
    L = ["## E. Pulvertiefe: Modell gegen Profil", ""]
    if q.sum() < 50:
        return L + ["_zu wenige_"]
    a_, b_ = ob[q], pw[q]
    st = lambda x, g: np.digitize(x, g)
    rk = lambda x: np.argsort(np.argsort(x)).astype(float)
    L += [f"{int(q.sum())} Profile mit lockerer Auflage ≥ 3 cm. Median beobachtet {np.median(a_):.0f} cm, Modell {np.median(b_):.0f} cm; "
          f"halbe aller Abweichungen grösser als {np.median(np.abs(a_ - b_)):.0f} cm; Rangkorrelation {np.corrcoef(rk(a_), rk(b_))[0, 1]:.2f}.", ""]
    for nm, g in (("fünf Stufen (10/20/30/40 cm)", [10, 20, 30, 40]), ("drei Stufen (10/30 cm)", [10, 30]), ("zwei Stufen (15 cm)", [15])):
        s1, s2 = st(a_, g), st(b_, g)
        zuf = sum((s1 == k).mean() * (s2 == k).mean() for k in range(len(g) + 1))
        L.append(f"- {nm}: gleiche Stufe {100 * (s1 == s2).mean():.0f} % (Zufall {100 * zuf:.0f} %), höchstens eine daneben {100 * (np.abs(s1 - s2) <= 1).mean():.0f} %")
    L += ["", "| Karte zeigt | n | beobachtet: Median | mittlere Hälfte |", "|---|---|---|---|"]
    for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 30), (30, 40), (40, 999)):
        z = (b_ >= lo) & (b_ < hi)
        if z.sum() >= MIN_N:
            L.append(f"| {lo}–{hi} cm | {int(z.sum())} | {np.median(a_[z]):.0f} cm | {np.percentile(a_[z], 25):.0f}–{np.percentile(a_[z], 75):.0f} cm |".replace("40–999 cm", "> 40 cm"))
    return L


# ── App-Änderung (PR) gegen heute ──────────────────────────────────────────

def _app(app_dir, name):
    """classify einer App-Version unter eigenem Namen: zwei Versionen nebeneinander."""
    import importlib
    import importlib.util
    init = Path(app_dir) / "variant_a" / "__init__.py"
    spec = importlib.util.spec_from_file_location(name, init, submodule_search_locations=[str(init.parent)])
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return importlib.import_module(name + ".classify")


PRV = ("gezeichnet heute (ohne Sonnenkruste, ohne RF)", "gerechnet heute (Punktkarte, Statistik)", "PR", "PR ohne RF (Rückfall)")


def part_pr(raw, a):
    """Der echte Code der PR gegen main an denselben Meldungen. Die Kacheln der App rechneten sun_crust und rf_* nicht
    mit (metsFor); «gezeichnet heute» bildet das nach."""
    import sf_ml as SM
    import surface_rf_app as APP
    from surface_rf_train import make_ts
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from variant_a import classify as cl
    alt, neu = _app(a.app_dir, "app_alt"), _app(a.app_neu, "app_neu")
    RF = APP.load(str(Path(a.app_dir) / "variant_a" / "data" / "surface_rf.json.gz"))
    lab = SM.labels(raw)
    rows = load_rows(a.exp, {p: v["t"] for p, v in lab.items()}, cl, RF, APP, make_ts)
    ids = sorted(i for i in rows if "x" in rows[i])
    L = ["## PR gegen heute", ""]
    if not ids:
        return L + ["_keine Modellzeilen_", ""]
    y8 = np.array([lab[i]["y"] for i in ids])
    y = Y_OF[y8]
    use = y >= 0
    seas = np.array([SM.season_of(lab[i]["t"]) for i in ids])
    side = np.array([lab[i]["side"] for i in ids])
    std = np.array([hrs(lab[i]["t"]) for i in ids])
    mon = np.array([int(lab[i]["t"][5:7]) for i in ids])
    elv = np.array([float(rows[i]["elev"] or 0) for i in ids])
    m = {k: metric(rows, ids, k) for k in ARGS + ("sun_crust",)}
    P = rf_proba(RF, [rows[i]["x"] for i in ids])
    rf = {f"rf_{c}": P[:, j] for j, c in enumerate(RF["classes"])}
    args, sun = [m[k] for k in ARGS], m["sun_crust"]
    K = {PRV[0]: alt.classify_ski6(*args, sun=None, rf=None), PRV[1]: alt.classify_ski6(*args, sun=sun, rf=rf),
         PRV[2]: neu.classify_ski6(*args, sun=sun, rf=rf), PRV[3]: neu.classify_ski6(*args, sun=sun, rf=None)}
    V = {k: np.array([G_OF[int(v)] for v in lb]) for k, lb in K.items()}
    # dieselbe Regel wie im Vorversuch? (sun nur < 5 cm, RF nass geht vor)
    nach = variants(alt, m, sun, rf)[VAR[5]]
    winters = sorted(set(seas))
    L += [f"{len(ids)} Ziele ({', '.join(f'{w} {int((seas == w).sum())}' for w in winters)}); PR-Code gleich wie der Vorversuch (< 5 cm, RF «nass») bei "
          f"{100 * (nach == V[PRV[2]]).mean():.2f} % der Ziele.", "",
          "Treffer / Fehlalarm je Gruppe; Mittel T − F (0 = geraten, 1 = perfekt); «uneben» gemeldete Ziele zählen hier nicht.", ""]
    for w in winters:
        q = use & (seas == w)
        L += [f"**{w}** ({int(q.sum())} Ziele)", "", "| Karte | Mittel | locker | feucht | Kruste/hart | richtig | zeigt Kruste | zeigt locker |", "|---|---|---|---|---|---|---|---|"]
        for k, g in V.items():
            r, mj = tf(y[q], g[q])
            z = seas == w
            L.append(f"| {k} | {mj:+.3f} | " + " | ".join(f"{100 * t:.0f} / {100 * f:.0f} %" for t, f in r) +
                     f" | {100 * (g[q] == y[q]).mean():.0f} % | {100 * (K[k][z] == 2).mean():.0f} % | {100 * (g[z] == 0).mean():.0f} % |")
        day = np.array([lab[i]["t"][:10] for i in ids])[q]
        ud, di = np.unique(day, return_inverse=True)
        yy = y[q]
        N = np.stack([np.stack([np.bincount(di, yy == c, len(ud)), np.bincount(di, yy != c, len(ud))], 1) for c in range(3)], 1)
        B = np.random.default_rng(0).multinomial(len(ud), np.ones(len(ud)) / len(ud), 1000).astype(float)
        den = np.maximum(np.einsum("bd,dck->bck", B, N), 1)
        sc = {}
        for k, g in V.items():
            gg = g[q]
            T = np.stack([np.stack([np.bincount(di, (gg == c) & (yy == c), len(ud)), np.bincount(di, (gg == c) & (yy != c), len(ud))], 1) for c in range(3)], 1)
            v = np.einsum("bd,dck->bck", B, T) / den
            sc[k] = (v[..., 0] - v[..., 1]).mean(1)
        L.append("")
        for x in (PRV[0], PRV[1]):
            d = sc[PRV[2]] - sc[x]
            L.append(f"- {x} → PR: {tf(yy, V[PRV[2]][q])[1] - tf(yy, V[x][q])[1]:+.3f} (95 %: {np.percentile(d, 2.5):+.3f} bis {np.percentile(d, 97.5):+.3f}, {len(ud)} Tage)")
        L.append("")
    tage = np.array([lab[i]["t"][:10] for i in ids])
    T_, KV = pr_varianten(neu, alt, m, sun, rf, K[PRV[0]], y, use, seas, elv, tage)
    L += T_ + ["Gleich wie der Code der PR: " + ", ".join(f"{k} {100 * (v == np.asarray(K[PRV[2]], int)).mean():.2f} %" for k, v in KV.items()
                                                       if (v == np.asarray(K[PRV[2]], int)).mean() > .99) + ".", ""]
    L += rf_duenn_tabelle(alt, m, rf, np.asarray(K[PRV[3]], int), y8)
    # Aufteilung
    teile = [("Süd", side == "south"), ("Nord", side == "north"), ("flach", side == "flat"),
             ("vor 9 Uhr", std < 9), ("9–12 Uhr", (std >= 9) & (std < 12)), ("12–15 Uhr", (std >= 12) & (std < 15)), ("nach 15 Uhr", std >= 15),
             ("Okt–Dez", mon >= 10), ("Jan–Feb", mon <= 2), ("März–Mai", (mon >= 3) & (mon <= 6)),
             ("unter 1800 m", elv < 1800), ("1800–2200 m", (elv >= 1800) & (elv < 2200)), ("über 2200 m", elv >= 2200)]
    L += ["### Aufgeteilt: Mittel T − F (und richtig) je Winter", "",
          "| | " + " | ".join(f"{w}: n | gezeichnet heute | PR" for w in winters) + " |", "|---|" + "---|---|---|" * len(winters)]
    for nm, z in teile:
        c = []
        for w in winters:
            q = use & (seas == w) & z
            if q.sum() < 200 or min((y[q] == j).sum() for j in range(3)) < 20:
                c.append(f"{int(q.sum()) if q.sum() >= MIN_N else f'<{MIN_N}'} | – | –")
                continue
            c.append(f"{int(q.sum())} | " + " | ".join(f"{tf(y[q], V[k][q])[1]:+.2f} ({100 * (V[k][q] == y[q]).mean():.0f} %)" for k in (PRV[0], PRV[2])))
        L.append(f"| {nm} | " + " | ".join(c) + " |")
    # geänderte Orte
    a0, b0 = V[PRV[0]], V[PRV[2]]
    L += ["", "### Wo die PR die gezeichnete Karte ändert: Was wurde gemeldet?", "", "| Karte heute → PR | n | " + " | ".join(DE) + " |", "|---|---|" + "---|" * 8]
    GN = {0: "locker", 1: "feucht/nass", 2: "Kruste/hart", -1: "dünn/kein"}
    for x in (0, 1, 2, -1):
        for z in (0, 1, 2, -1):
            q = (a0 == x) & (b0 == z)
            if x == z or q.sum() < 100:
                continue
            c = np.bincount(y8[q], minlength=8) / q.sum() * 100
            L.append(f"| {GN[x]} → {GN[z]} | {int(q.sum())} | " + " | ".join(f"{v:.0f} %" for v in c) + " |")
    # RF nass gegen Regel-Kruste, nach Tageszeit
    q0 = (K[PRV[1]] == 2) & np.isin(K[PRV[2]], (6, 7))
    L += ["", "### Regel sagt Kruste, RF sagt nass (PR zeigt nass): Was wurde gemeldet?", "", "| Zeit | n | locker | feucht | Kruste | uneben |", "|---|---|---|---|---|---|"]
    for nm, z in [("alle", std >= 0)] + teile[3:7]:
        q = q0 & z
        if q.sum() < MIN_N:
            L.append(f"| {nm} | <{MIN_N} | | | | |")
            continue
        c = np.bincount(y8[q], minlength=8) / q.sum() * 100
        L.append(f"| {nm} | {int(q.sum())} | {c[:4].sum():.0f} % | {c[4]:.0f} % | {c[5] + c[6]:.0f} % | {c[7]:.0f} % |")
    L += ["", "### Was die neue Karte zeigt und was dort gemeldet wurde", ""] + klassen_tabelle(np.asarray(K[PRV[2]], int), y8, DE)
    L += ["Zum Vergleich die heute gezeichnete Karte:", ""] + klassen_tabelle(np.asarray(K[PRV[0]], int), y8, DE)
    return L



PULVER = (3, 4, 5, 8, 9)


def rf_karte(C, lab, rf, pw, hs, duenn="ja", ohne=(), gew=None):
    """ski6_rf der PR (Kruste der Regeln bleibt ausser bei «nass») mit Schaltern:
    duenn  ja = «dünn» des RF gilt, nie = Regel bleibt, nicht_pulver = Regel bleibt, wo sie Pulver sagt,
           zweit = der RF wählt nur unter den Oberflächen (ohne dünn/kein), dünn entscheidet die Schneehöhe der Regeln
    ohne   RF-Klassen, bei denen die Regel bleibt; gew = Gewichte je Klasse (sonst RF_W_* der App)."""
    N = list(C.RF_CLASSES)
    P = np.stack([np.nan_to_num(np.asarray(rf[f"rf_{c}"], float)) for c in N], -1)
    W = np.array([getattr(C, "RF_W_" + c.upper()) if gew is None else gew.get(c, 1.0) for c in N])
    if duenn == "zweit":
        W = W * np.array([c not in ("thin", "none") for c in N])
    PW = P * W
    k = np.where(P.max(-1) > 0, PW.argmax(-1), -1)
    lab = np.asarray(lab, np.uint8)
    band = np.where(pw < C.SK_P1, 3, np.where(pw < C.SK_P2, 4, np.where(pw < C.SK_P3, 5, np.where(pw < C.SK_P4, 8, 9))))
    ist_p = np.isin(lab, PULVER)
    out = np.select([k == j for j in range(7)],
                    [np.where(ist_p, lab, band), 2, np.where(lab == 6, 6, 7), np.where(lab == 12, 12, 1), 11,
                     np.where((lab == 2) & ~(hs >= C.THIN_COVER_HS), 2, 10), 0], default=lab)
    use = (k >= 0) & (hs >= C.SK_THIN_POWDER_HS) & ((lab != 2) | (k == 2))
    if duenn == "nie":
        use &= k < 5
    elif duenn == "nicht_pulver":
        use &= ~((k == 5) & (ist_p | (lab == 11)))
    elif duenn == "zweit":
        use &= lab != 10
    for c in ohne:
        use &= k != N.index(c)
    return np.where(use, out, lab).astype(np.uint8)


def pr_varianten(neu, alt, m, sun, rf, heute, y, use, seas, elv, tage):
    """Wie gehört der RF auf die gezeichnete Karte? Jede Variante gegen die heute gezeichnete Karte, je Winter und Höhe."""
    pw, hs = m["powder_depth_cm"], m["total_hs_cm"]
    regel = neu.classify_ski6(*[m[k] for k in ARGS], sun=sun, rf=None)
    eins = {c: 1.0 for c in neu.RF_CLASSES}
    gw = {c: float(getattr(alt, "RF_W_" + c.upper())) for c in alt.RF_CLASSES}          # Gewichte von main (mit dünn 1.67)
    halb = {c: v ** .5 for c, v in gw.items()}
    K = {"gezeichnet heute": np.asarray(heute, int), "nur Regeln, Sonnenkruste < 5 cm": np.asarray(regel, int)}
    for nm, kw in [("RF dünn gilt (wie main)", {}), ("RF dünn nie", dict(duenn="nie")), ("RF dünn nicht auf Pulver", dict(duenn="nicht_pulver")),
                   ("RF nur Oberfläche, dünn aus den Regeln", dict(duenn="zweit")),
                   ("… ohne RF hart", dict(duenn="zweit", ohne=("hard",))), ("… ohne RF kantig", dict(duenn="zweit", ohne=("faceted",))),
                   ("… nur RF nass", dict(duenn="zweit", ohne=("powder", "crust", "hard", "faceted"))),
                   ("… nur RF nass und Kruste", dict(duenn="zweit", ohne=("powder", "hard", "faceted"))),
                   ("… Gewichte 1", dict(duenn="zweit", gew=eins)), ("… Gewichte halb", dict(duenn="zweit", gew=halb)),
                   ("RF dünn nie, Gewichte 1", dict(duenn="nie", gew=eins))]:
        K[nm] = np.asarray(rf_karte(neu, regel, rf, pw, hs, **{"gew": gw, **kw}), int)
    V = {k: np.array([G_OF[int(v)] for v in lb]) for k, lb in K.items()}
    winters = sorted(set(seas))
    teile = [("alle", np.ones(len(y), bool)), ("über 1800 m", elv >= 1800), ("unter 1800 m", elv < 1800), ("Modell ≥ 20 cm Schnee", hs >= 20)]
    L = ["### Wie gehört der RF auf die Karte? T − F (richtig %)", "",
         "| Variante | " + " | ".join(f"{t} {w[2:]}" for t, _ in teile for w in winters) + " | dünn/kein | Kruste | Pulver |", "|---|" + "---|" * (len(teile) * len(winters) + 3)]
    for k, g in V.items():
        c = []
        for _, z in teile:
            for w in winters:
                q = use & z & (seas == w)
                c.append(f"{tf(y[q], g[q])[1]:+.3f} ({100 * (g[q] == y[q]).mean():.0f})" if min((y[q] == j).sum() for j in range(3)) >= 20 else "–")
        L.append(f"| {k} | " + " | ".join(c) + f" | {100 * np.isin(K[k], (0, 10)).mean():.0f} % | {100 * (K[k] == 2).mean():.0f} % | {100 * np.isin(K[k], PULVER + (11,)).mean():.0f} % |")
    L += ["", "Differenz zur heute gezeichneten Karte mit 95 %-Bereich (Tage gezogen), alle / über 1800 m:", "",
          "| Variante | " + " | ".join(f"{w} alle | {w} über 1800 m" for w in winters) + " |", "|---|" + "---|---|" * len(winters)]
    Z = {}
    for w in winters:
        for t, z in teile[:2]:
            q = use & z & (seas == w)
            ud, di = np.unique(tage[q], return_inverse=True)
            yy, B = y[q], np.random.default_rng(0).multinomial(len(ud), np.ones(len(ud)) / len(ud), 600).astype(float)
            N = np.stack([np.stack([np.bincount(di, yy == c, len(ud)), np.bincount(di, yy != c, len(ud))], 1) for c in range(3)], 1)
            den = np.maximum(np.einsum("bd,dck->bck", B, N), 1)
            sc = {}
            for k, g in V.items():
                gg = g[q]
                T = np.stack([np.stack([np.bincount(di, (gg == c) & (yy == c), len(ud)), np.bincount(di, (gg == c) & (yy != c), len(ud))], 1) for c in range(3)], 1)
                v = np.einsum("bd,dck->bck", B, T) / den
                sc[k] = (v[..., 0] - v[..., 1]).mean(1)
            for k in V:
                d = sc[k] - sc["gezeichnet heute"]
                Z[(k, w, t)] = f"{tf(yy, V[k][q])[1] - tf(yy, V['gezeichnet heute'][q])[1]:+.3f} ({np.percentile(d, 2.5):+.3f}…{np.percentile(d, 97.5):+.3f})"
    for k in list(V)[1:]:
        L.append(f"| {k} | " + " | ".join(Z[(k, w, t)] for w in winters for t, _ in teile[:2]) + " |")
    return L + [""], K


def rf_duenn_tabelle(neu, m, rf, regel, y8):
    """Wo der RF «dünn» sagt: Schneehöhe im Modell, Regel-Klasse und was gemeldet wurde."""
    k, hs = neu.rf_class(rf), m["total_hs_cm"]
    L = ["### RF sagt «dünn»: Was wurde gemeldet?", "", "| Modell-Schneehöhe | Regeln zeigen | n | " + " | ".join(DE) + " |", "|---|---|---|" + "---|" * 8]
    for hn, z in [("3–20 cm", (hs >= 3) & (hs < 20)), ("20–40 cm", (hs >= 20) & (hs < 40)), ("≥ 40 cm", hs >= 40)]:
        for rn, r in [("Pulver", np.isin(regel, PULVER + (11,))), ("Kruste/hart", np.isin(regel, (1, 2, 12))), ("nass", np.isin(regel, (6, 7))), ("dünn", regel == 10)]:
            q = (k == 5) & z & r
            if q.sum() < 100:
                continue
            c = np.bincount(y8[q], minlength=8) / q.sum() * 100
            L.append(f"| {hn} | {rn} | {int(q.sum())} | " + " | ".join(f"{v:.0f} %" for v in c) + " |")
    return L + [""]



if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("teil", choices=["sf", "profile", "pr"])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--app-dir", required=True)
    ap.add_argument("--app-neu", help="App-Stand der PR (Teil pr)")
    ap.add_argument("--exp", required=True)
    ap.add_argument("--profiles", action="append", default=[])
    a = ap.parse_args()
    if a.teil == "sf":
        import surf_obs as SO
        raw_ = SO.load()
        print("\n".join(part_a(raw_)), flush=True)
        print("\n".join(part_b(raw_, a)))
    elif a.teil == "pr":
        import surf_obs as SO
        print("\n".join(part_pr(SO.load(), a)))
    else:
        print("\n".join(part_c(a)))
    print("_Nur Kennzahlen; keine einzelne Meldung, kein einzelnes Profil. Kein Modell gespeichert._")
