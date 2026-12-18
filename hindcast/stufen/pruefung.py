"""Prüfung und Freigabe: getrennte Test-Aufteilungen, Kennzahlen, Tore, Modellkarte.

Aufteilungen (Training und Test nie überlappend):
    zeit       2-Wochen-Blöcke ab 1.9., abwechselnd, 3 Tage Lücke am Blockbeginn, über Kreuz (wie bisher)
    ort_zeit   zusätzlich ganze Regionen getrennt (4 Gruppen der 16 Regionen) -> prüft, ob das Modell
               nur Orte / Beobachter wiedererkennt (Leck über den Ort)
    winter     ein ganzer Winter Test, die anderen Training (ab 2 Wintern)
Verglichen wird immer mit der App (ski6 mit RF, Zuordnung zur Grobklasse auf dem Training gelernt),
dem Regelwerk und «immer die häufigste Klasse».

Mass: Treffer − Fehlalarm je Grobklasse (0 = Raten, 1 = perfekt), Mittel über Klassen mit n >= 10.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np

from . import merkmale as M
from . import modell as MD
from . import schema as S
from . import stufen as ST

N_ORT = 4
# Varianten des Physik-Tors, im Bericht nebeneinander (gewählt ist ST.PARAM)
TOR_VARIANTEN = {"nur SNOWPACK < 5 cm": {"tor": "snowpack", "hs_min_cm": 5.0},
                 "nur SNOWPACK < 1 cm": {"tor": "snowpack", "hs_min_cm": 1.0},
                 "beide < 5 cm": {"tor": "beide", "hs_min_cm": 5.0},
                 "beide < 2 cm": {"tor": "beide", "hs_min_cm": 2.0}}

TORE = {
    "daten": "mind. 2000 Trainingsziele, jede Grobklasse mind. 100",
    "zeit": "Zeit-Test: besser als die App um mind. +0.03, unteres 95 %-Ende > 0 (jeder Fold)",
    "ort_zeit": "Ort+Zeit-Test (strengste Trennung): im Mittel besser als die App",
    "winter": "jeder ganze Winter als Test: mind. so gut wie die App (ab 2 Wintern)",
    "klassen": "keine Grobklasse fällt weg: Treffer je Klasse mind. 20 % (Zeit-Test)",
    "tor": "Physik-Tor «kein Schnee» höchstens 5 % falsch, wo Beobachter Schnee melden",
    "profile": "Untergrund (Profile): tragfähig / brüchig mind. so gut wie die App (ab 50 Profilen)",
    "vorgaenger": "nicht schlechter als das letzte freigegebene Modell (−0.02 Toleranz, Zeit-Test)",
}


# ------------------------------------------------------------------ Aufteilungen
def _block(r, block_days=14, gap_days=3):
    d = datetime.strptime(r["date"], "%Y-%m-%d")
    k = (d - datetime(r["season"], 9, 1)).days
    b, off = divmod(k, block_days)
    return b, off >= gap_days


def aufteilungen(rows):
    """{name: [(fold, train, test)]}"""
    meta = [_block(r) for r in rows]
    out = defaultdict(list)
    for par, fname in ((1, "A"), (0, "B")):
        tr = [r for r, (b, k) in zip(rows, meta) if k and b % 2 != par]
        te = [r for r, (b, k) in zip(rows, meta) if k and b % 2 == par]
        out["zeit"].append((fname, tr, te))
    regs = sorted({r["region"] for r in rows if r.get("region") is not None})
    if len(regs) >= N_ORT:
        grp = {g: i % N_ORT for i, g in enumerate(regs)}
        for k in range(N_ORT):
            for par, fname in ((1, "A"), (0, "B")):
                tr = [r for r, (b, kp) in zip(rows, meta) if kp and b % 2 != par
                      and r.get("region") is not None and grp[r["region"]] != k]
                te = [r for r, (b, kp) in zip(rows, meta) if kp and b % 2 == par
                      and r.get("region") is not None and grp[r["region"]] == k]
                out["ort_zeit"].append((f"{fname}{k}", tr, te))
    seasons = sorted({r["season"] for r in rows})
    if len(seasons) >= 2:
        for s in seasons:
            out["winter"].append((str(s), [r for r in rows if r["season"] != s], [r for r in rows if r["season"] == s]))
    return dict(out)


# ------------------------------------------------------------------ Kennzahlen
def scores(y, p, klassen=S.LERN):
    y, p = np.asarray(y, dtype=object), np.asarray(p, dtype=object)
    res = {}
    for c in klassen:
        pos = y == c
        hit = float((p[pos] == c).mean()) if pos.any() else math.nan
        fa = float((p[~pos] == c).mean()) if (~pos).any() else math.nan
        res[c] = {"n": int(pos.sum()), "hit": hit, "fa": fa, "j": hit - fa}
    js = [v["j"] for v in res.values() if v["n"] >= 10 and not math.isnan(v["j"])]
    res["_j"] = float(np.mean(js)) if js else math.nan
    res["_acc"] = float((y == p).mean()) if len(y) else math.nan
    res["_n"] = int(len(y))
    return res


def fit_mapping(train, key):
    tr = [r for r in train if r.get("grob") in S.LERN]
    overall = Counter(r["grob"] for r in tr).most_common(1)[0][0]
    by = defaultdict(Counter)
    for r in tr:
        if r.get(key) is not None:
            by[r[key]][r["grob"]] += 1
    return {k: (c.most_common(1)[0][0] if sum(c.values()) >= 5 else overall) for k, c in by.items()}, overall


def bootstrap(test, pa, pb, n=500, seed=3):
    """95 %-Intervall (B − A) des mittleren Treffer − Fehlalarm, Ziehung über Testtage."""
    rng = np.random.default_rng(seed)
    idx = defaultdict(list)
    for i, r in enumerate(test):
        idx[(r["season"], r["date"])].append(i)
    days = list(idx)
    y = np.array([r["grob"] for r in test], dtype=object)
    pa, pb = np.array(pa, dtype=object), np.array(pb, dtype=object)
    d = []
    for _ in range(n):
        ii = np.concatenate([idx[days[k]] for k in rng.choice(len(days), len(days))])
        d.append(scores(y[ii], pb[ii])["_j"] - scores(y[ii], pa[ii])["_j"])
    d = [x for x in d if not math.isnan(x)]
    return (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))) if d else (math.nan, math.nan)


def bewerte_fold(train, test, mit_ci=False, ohne_kl=False):
    """Alle Vergleichsmodelle auf einem Fold. Test: nur eindeutige Labels für J; Mengen-Labels separat."""
    model = MD.trainiere(train)
    te = [r for r in test if r.get("grob") in S.LERN]
    te_m = [r for r in test if r.get("grob") is None and r.get("grob_menge")]
    P = {}
    pred = MD.vorhersage(model, te, tor=False)
    P["stufen"] = [x["grob"] for x in pred]
    if ohne_kl:
        m2 = MD.trainiere(train, ohne=("kl.",))
        P["nur_physik"] = [x["grob"] for x in MD.vorhersage(m2, te, tor=False)]
    for name, key in (("app", "ski6"), ("regeln", "rules"), ("kombination", "comb")):
        mp, ov = fit_mapping(train, key)
        P[name] = [mp.get(r.get(key), ov) for r in te]
    maj = Counter(r["grob"] for r in train if MD.trainierbar(r)).most_common(1)[0][0]
    P["mehrheit"] = [maj] * len(te)
    y = [r["grob"] for r in te]
    res = {k: scores(y, v) for k, v in P.items()}
    # je Quelle
    res["_quelle"] = {}
    for q in sorted({r["quelle"] for r in te}):
        ii = [i for i, r in enumerate(te) if r["quelle"] == q]
        res["_quelle"][q] = {k: scores([y[i] for i in ii], [v[i] for i in ii]) for k, v in P.items()}
    # Mengen-Labels (z. B. App-Zone «Kruste»): Vorhersage in der Menge?
    if te_m:
        pm = [x["grob"] for x in MD.vorhersage(model, te_m, tor=False)]
        res["_menge"] = {"n": len(te_m), "stufen": float(np.mean([p in r["grob_menge"] for p, r in zip(pm, te_m)]))}
    # Stufe 3: Feinklasse richtig, wo die Grobklasse richtig ist (nur Quellen mit Feinlabel)
    fz = [(x, r) for x, r in zip(pred, te) if r.get("fein") and x["grob"] == r["grob"]]
    if fz:
        res["_fein"] = {"n": len(fz), "richtig": float(np.mean([x["fein"] == r["fein"] for x, r in fz]))}
    # Physik-Tor: wie oft sagt es «kein Schnee», wo jemand Schnee meldet?
    mm = [M.zeile_merkmale(r) for r in te]
    tor = [ST.stufe1(m) for m in mm]
    res["_tor_falsch"] = float(np.mean([t == "kein_schnee" for t in tor])) if tor else math.nan
    res["_tor_var"] = {}
    for name, pv in TOR_VARIANTEN.items():
        par = {**ST.PARAM, **pv}
        res["_tor_var"][name] = float(np.mean([ST.stufe1(m, par) == "kein_schnee" for m in mm])) if mm else math.nan
    if mit_ci:
        res["_ci"] = {k: bootstrap(te, P["app"], P[k]) for k in P if k != "app"}
    res["_n"] = (len([r for r in train if MD.trainierbar(r)]), len(te))
    return res


def pruefe(rows, vorgaenger=None, log=print):
    """Alle Aufteilungen + Tore. Gibt (ergebnis, tore, freigabe) zurück."""
    A = aufteilungen(rows)
    erg = {}
    for name, folds in A.items():
        erg[name] = {}
        for fname, tr, te in folds:
            if not any(MD.trainierbar(r) for r in tr) or not any(r.get("grob") in S.LERN for r in te):
                continue
            erg[name][fname] = bewerte_fold(tr, te, mit_ci=(name == "zeit"), ohne_kl=(name == "zeit"))
            e = erg[name][fname]
            log(f"  {name} {fname}: Training {e['_n'][0]}, Test {e['_n'][1]}, "
                f"Stufen {e['stufen']['_j']:+.2f}, App {e['app']['_j']:+.2f}")
    tore = {}
    tr_all = [r for r in rows if MD.trainierbar(r)]
    cnt = Counter(r["grob"] for r in tr_all)
    tore["daten"] = len(tr_all) >= 2000 and all(cnt.get(c, 0) >= 100 for c in S.LERN)
    z = erg.get("zeit", {})
    tore["zeit"] = bool(z) and all(f["stufen"]["_j"] - f["app"]["_j"] >= 0.03 and f["_ci"]["stufen"][0] > 0
                                   for f in z.values())
    oz = erg.get("ort_zeit", {})
    tore["ort_zeit"] = (float(np.mean([f["stufen"]["_j"] - f["app"]["_j"] for f in oz.values()])) > 0) if oz else None
    w = erg.get("winter", {})
    tore["winter"] = all(f["stufen"]["_j"] >= f["app"]["_j"] for f in w.values()) if w else None
    if z:
        hits = {c: np.nanmean([f["stufen"][c]["hit"] for f in z.values()]) for c in S.LERN}
        tore["klassen"] = all(h >= 0.2 for h in hits.values() if not math.isnan(h))
        tore["tor"] = float(np.mean([f["_tor_falsch"] for f in z.values()])) <= 0.05
        pr = [f["_quelle"].get("profil") for f in z.values() if f["_quelle"].get("profil")]
        if pr and sum(p["stufen"]["bruechig"]["n"] + p["stufen"]["tragfaehig"]["n"] for p in pr) >= 50:
            tore["profile"] = all(np.nansum([p["stufen"][c]["j"] - p["app"][c]["j"] for c in ("bruechig", "tragfaehig")])
                                  >= -0.02 for p in pr)
        else:
            tore["profile"] = None
        if vorgaenger and vorgaenger.get("kennzahlen", {}).get("zeit_j") is not None:
            tore["vorgaenger"] = float(np.mean([f["stufen"]["_j"] for f in z.values()])) >= \
                vorgaenger["kennzahlen"]["zeit_j"] - 0.02
        else:
            tore["vorgaenger"] = None
    freigabe = all(v is not False for v in tore.values()) and tore.get("zeit") is True
    return erg, tore, freigabe


# ------------------------------------------------------------------ Bericht
def _s(x):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.2f}"


def _p(x):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.0f} %"


TITEL = {"stufen": "Stufenmodell (neu)", "nur_physik": "Stufenmodell ohne Klassen der alten Modelle",
         "app": "App heute (ski6 mit RF)", "regeln": "Regelwerk (snowclass)", "kombination": "Kombination (Karte 3)",
         "mehrheit": "immer die häufigste Klasse"}
TOR_TXT = {True: "✅ erfüllt", False: "❌ nicht erfüllt", None: "– (noch keine Daten)"}


def mittel(erg, name, key, feld="_j"):
    f = erg.get(name, {})
    v = [x[key][feld] for x in f.values() if key in x]
    return float(np.mean(v)) if v else math.nan


def bericht(rows, erg, tore, freigabe, info):
    L = ["# Stufenmodell Schneeoberfläche: Prüfung und Freigabe", "",
         "Nur zusammengefasste Zahlen. Stufen: 1 Physik (Tor «kein Schnee») · 2 Grobklasse gelernt · "
         "3 Feinklasse mit Regeln.", "",
         f"- Modellstand App-Repo: `{info.get('model_ref', '?')}`, Merkmal-Version {M.MERKMAL_VERSION}, "
         f"Stufen-Version {ST.STUFEN_VERSION}",
         f"- Zielzeilen geprüft: {len(rows)} ("
         + ", ".join(f"{q}: {n}" for q, n in sorted(Counter(r['quelle'] for r in rows).items())) + "); Winter: "
         + ", ".join(f"{s}/{(s + 1) % 100:02d}: {n}" for s, n in sorted(Counter(r['season'] for r in rows).items())),
         f"- davon trainierbar: {sum(MD.trainierbar(r) for r in rows)}; Grobklassen: "
         + ", ".join(f"{S.GROB_DE[c]} {n}" for c, n in sorted(Counter(r['grob'] for r in rows if r.get('grob')).items())),
         "", f"## Freigabe: {'✅ JA' if freigabe else '❌ NEIN'}", "", "| Tor | Bedingung | Ergebnis |", "|---|---|---|"]
    for k, txt in TORE.items():
        L.append(f"| {k} | {txt} | {TOR_TXT[tore.get(k)]} |")
    L += ["", "## Übersicht (Mittel über die Folds, Treffer − Fehlalarm)", "",
          "| Modell | Zeit | Ort+Zeit | Winter |", "|---|---:|---:|---:|"]
    for k, t in TITEL.items():
        L.append(f"| {t} | {_s(mittel(erg, 'zeit', k))} | {_s(mittel(erg, 'ort_zeit', k))} | "
                 f"{_s(mittel(erg, 'winter', k))} |")
    for name in ("zeit", "ort_zeit", "winter"):
        for fname, f in erg.get(name, {}).items():
            if name == "ort_zeit":
                continue
            L += ["", f"### {name} {fname} (Training {f['_n'][0]}, Test {f['_n'][1]})", "",
                  "| Modell | Mittel | Unterschied zur App | " + " | ".join(S.GROB_DE[c] for c in S.LERN) + " |",
                  "|---|---:|---:|" + "---:|" * len(S.LERN)]
            for k, t in TITEL.items():
                if k not in f:
                    continue
                ci = (f.get("_ci") or {}).get(k)
                d = f[k]["_j"] - f["app"]["_j"]
                L.append(f"| {t} | **{_s(f[k]['_j'])}** | " + ("–" if k == "app" else _s(d) + (
                    f" [{_s(ci[0])}, {_s(ci[1])}]" if ci else "")) + " | "
                    + " | ".join(f"{_s(f[k][c]['j'])} ({_p(f[k][c]['hit'])}/{_p(f[k][c]['fa'])})" for c in S.LERN) + " |")
            for q, qs in f.get("_quelle", {}).items():
                L.append(f"\nQuelle {q}: Stufen {_s(qs['stufen']['_j'])}, App {_s(qs['app']['_j'])} "
                         f"(n = {qs['stufen']['_n']})")
            if "_menge" in f:
                L.append(f"\nMengen-Labels (z. B. «Kruste»): {f['_menge']['n']}, Vorhersage passt: {_p(f['_menge']['stufen'])}")
            if "_fein" in f:
                L.append(f"\nStufe 3 (Feinklasse, wo Grobklasse richtig): {_p(f['_fein']['richtig'])} von {f['_fein']['n']}")
            L.append(f"\nPhysik-Tor «kein Schnee» trotz gemeldetem Schnee: {_p(f['_tor_falsch'])} (gewählt: "
                     f"{ST.PARAM.get('tor')} < {ST.PARAM['hs_min_cm']:.0f} cm; Varianten: "
                     + ", ".join(f"{k} {_p(v)}" for k, v in f.get("_tor_var", {}).items()) + ")")
    L += ["", "Zellen je Klasse: Treffer − Fehlalarm (Treffer / Fehlalarm)."]
    return "\n".join(L) + "\n"


def modellkarte(rows, erg, tore, freigabe, model, info):
    """Öffentliche Beschreibung des Modells: nur Anzahlen, Kennzahlen, Tore (keine Daten)."""
    return {"format": MD.FORMAT, "version": info.get("version"), "freigabe": freigabe,
            "tore": tore, "model_ref": info.get("model_ref"), "trainiert": model["trainiert"] if model else None,
            "merkmal_version": M.MERKMAL_VERSION, "stufen_version": ST.STUFEN_VERSION, "param": ST.PARAM,
            "daten": model["daten"] if model else None, "merkmale": len(model["namen"]) if model else None,
            "kennzahlen": {"zeit_j": mittel(erg, "zeit", "stufen"), "zeit_app_j": mittel(erg, "zeit", "app"),
                           "ort_zeit_j": mittel(erg, "ort_zeit", "stufen"),
                           "ort_zeit_app_j": mittel(erg, "ort_zeit", "app"),
                           "winter_j": mittel(erg, "winter", "stufen"), "winter_app_j": mittel(erg, "winter", "app")}}
