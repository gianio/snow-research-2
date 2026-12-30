#!/usr/bin/env python3
"""Sind die Schneekategorien gut geschnitten? Drei Prüfungen, nur Kennzahlen (intern).

  sf       A) Beobachter-Paare (SF, alle Winter): gleicher Tag, ~1 km, gleiche Exposition. Welche
              Kategorien verwechseln zwei Menschen am selben Hang? Übereinstimmung und Kappa (Zufall
              herausgerechnet) für verschiedene Zuschnitte der Klassen.
           B) Krusten-Regel der App (sun_crust): Was meldeten Beobachter, wo die Regel Kruste sagt, nach
              Dicke des lockeren Schnees, den das Modell dort gleichzeitig rechnet? Und: ab wie viel
              lockerem Schnee sollte die Regel nicht mehr greifen (Schwelle aus einem Winter, geprüft im
              anderen), für die Regeln allein und wie live (RF_MAP, RF_KEEP_CRUST der App)?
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


def pair_matrix(raw, max_h=None):
    """Symmetrische Zählmatrix 8 × 8 der Paare verschiedener Meldungen (Tag, 0.01°, Exposition)."""
    grp = defaultdict(dict)
    for r in raw:
        for side in SIDES:
            c = r.get(side)
            if c in CATS:
                grp[(r["t"][:10], round(r["lat"], 2), round(r["lon"], 2), side)][(r["t"], r["lat"], r["lon"])] = CATS.index(c)
    M = np.zeros((8, 8))
    hrs = lambda t: int(t[11:13]) + int(t[14:16]) / 60
    for g in grp.values():
        if len(g) < 2:
            continue
        for (ka, a), (kb, b) in combinations(g.items(), 2):
            if max_h is not None and abs(hrs(ka[0]) - hrs(kb[0])) > max_h:
                continue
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
    M = pair_matrix(raw)
    M3 = pair_matrix(raw, 3)
    L += [f"{int(M.sum())} Paare (gleicher Tag, ~1 km, gleiche Exposition), davon {int(M3.sum())} innerhalb von 3 Stunden.", "",
          "| Zuschnitt | gleich | Kappa | gleich (≤ 3 h) | Kappa (≤ 3 h) |", "|---|---|---|---|---|"]
    for nm, s in SCHEMES.items():
        a, k, _ = agree(M, s)
        a3, k3, _ = agree(M3, s)
        L.append(f"| {nm} | {100 * a:.0f} % | {k:.2f} | {100 * a3:.0f} % | {k3:.2f} |")
    L += ["", "Zeile: eine Meldung; Spalte: was die andere sagt (Anteil der Zeile).", "",
          "| | n | " + " | ".join(DE) + " |", "|---|---|" + "---|" * 8]
    for i in range(8):
        n = M[i].sum()
        if n < MIN_N:
            continue
        L.append(f"| {DE[i]} | {n:.0f} | " + " | ".join(("**%d %%**" if i == j else "%d %%") % round(100 * M[i, j] / n) for j in range(8)) + " |")
    return L + [""]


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
    return L + [""]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("teil", choices=["sf", "profile"])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--app-dir", required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--profiles", action="append", default=[])
    a = ap.parse_args()
    if a.teil == "sf":
        import surf_obs as SO
        raw_ = SO.load()
        out = part_a(raw_)
        print("\n".join(out), flush=True)
        print("\n".join(part_b(raw_, a)))
    else:
        print("\n".join(part_c(a)))
    print("_Nur Kennzahlen; keine einzelne Meldung, kein einzelnes Profil. Kein Modell gespeichert._")
