#!/usr/bin/env python3
"""Die Kartenklasse über 4 Winter gegen die SLF-Beobachter (Vorschläge 1, 2, 5, 7, 8, 9).

Grundlage: der Hindcast mit --app-dir (run_model.py schreibt je Profil die Kartenklasse classify_ski6,
gerechnet mit dem aktuellen App-Code: Digest-Metriken je 2-h-Bild, Windindex, Nachtfrost, Sonnenharsch).
Jeder Winter einmal Test, trainiert auf den übrigen; Unterschiede gepaart, 95 %-Intervall per
Bootstrap über Beobachtungstage.

  A  Kartenklasse (ski6) gegen App-Label und RF; RF-Karte (V1); RF mit Entscheidungsgewichten und mit
     Windgeschichte (V8); Kälte-Krusten.
  B  Gemessener Antrieb (V5: nur Kurzwelle, V7: alles wie live) gegen ICON, gleiche Profile.
  C  Schneehöhe: SNOWPACK gegen ICON snow_depth an den Profilen, und ein Nachbau mit ICON-Schneehöhe (V9).
Schreibt ausserdem ml/ski6_rows.json für die Schwellen-Kalibrierung (ski6_calib.py, eigener Prozess).

  python hindcast/kartenklasse.py --model-dir model --profiles "data/profiles_*.jsonl" \
      --exp c_kt_p120="dl/out/model_c_kt_p120_*.jsonl" --exp c_kt_obs="dl/out/model_c_kt_obs_*.jsonl" \
      --base c_kt_p120 --icon data/icon_hs.json --out ml
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mehrwert as MW  # noqa: E402
import surface_rf_app as APP  # noqa: E402
import surface_rf_train as T  # noqa: E402

CL = APP.CLASSES
WIND_KEYS = ["wind7_h_since_snow", "transport_since_snow", "vw_max_since_snow", "luv_h_since_snow",
             "lee_h_since_snow", "vw700_max_since_snow", "luv700_h_since_snow", "h_above0_168",
             "hoar_hours168", "clear_night_h168", "lee72", "lee700_72", "vw700_max72", "h_since_snow"]


def load_profiles(pats):
    prof = {}
    for f in sorted({x for p in pats for x in glob.glob(p)}):
        for line in open(f, encoding="utf-8"):
            p = json.loads(line)
            prof[p["id"]] = p
    return prof


def load_exp(pat, prof, cl, wx_keys=None):
    rows, seen = [], set()
    for f in sorted(glob.glob(pat)):
        for line in open(f, encoding="utf-8"):
            m = json.loads(line)
            if m["profile_id"] in seen:
                continue
            seen.add(m["profile_id"])
            rows.append(m)
    if wx_keys is None:
        wx_keys = sorted({k for m in rows for k, v in (m.get("wx") or {}).items()
                          if isinstance(v, (int, float)) and not isinstance(v, bool)})
    out = {}
    for m in rows:
        p = prof.get(m["profile_id"])
        if not p or p.get("surface") not in CL or not m.get("wx"):
            continue
        ts = T.make_ts(m["model"], False)
        q = cl.assess_ski_quality(ts) if ts["n"] else {"label": "no_snow", "total_hs_cm": 0.0}
        month = int(p["t"][5:7])
        S = APP.features(ts, q, m.get("run_elev"), m.get("run_slope"), m.get("run_aspect"), month)
        elev = m.get("run_elev") if m.get("run_elev") is not None else p.get("elev")
        sl = float((m.get("run_slope") if m.get("run_slope") is not None else p.get("slope")) or 0.0)
        asp = MW.aspect_deg(m.get("run_aspect") if m.get("run_aspect") is not None else p.get("aspect"))
        hour = int(p["t"][11:13]) + int(p["t"][14:16]) / 60 if len(p["t"]) >= 16 else 12.0
        lage = [float(elev or np.nan), sl,
                math.sin(math.radians(asp)) * sl / 45 if asp is not None else 0.0,
                math.cos(math.radians(asp)) * sl / 45 if asp is not None else 0.0, month, hour]
        wx = m["wx"]
        out[m["profile_id"]] = {
            "S": S, "W": lage + [float(wx[k]) if isinstance(wx.get(k), (int, float)) else np.nan for k in wx_keys],
            "WIND": [float(wx[k]) if isinstance(wx.get(k), (int, float)) else np.nan for k in WIND_KEYS],
            "y": p["surface"], "app": APP.APP_TO_CLASS.get(q.get("label"), "?"),
            "ski6": (m.get("app") or {}).get("mod"), "app_m": m.get("app"),
            "seas": T.season_of(p["t"]), "day": p["t"][:10], "hs_mod": (m.get("model") or {}).get("hs"),
            "hs_obs": p.get("hs"), "elev": elev, "ta_max168": wx.get("ta_max168")}
    return out, wx_keys


def X(rows, ids, key):
    return np.nan_to_num(np.array([rows[i][key] for i in ids], dtype=float), nan=-999.0)


def tune_weights(P, y, grid=(0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0), max_acc_loss=0.03, passes=2):
    """Faktoren je Klasse auf den kalibrierten Wahrscheinlichkeiten: balanciert maximal,
    Treffer höchstens max_acc_loss unter dem ungewichteten Wert."""
    yi = np.array([CL.index(v) for v in y])

    def score(w):
        pr = (P * w).argmax(axis=1)
        acc = float((pr == yi).mean())
        bal = float(np.mean([(pr[yi == j] == j).mean() for j in range(len(CL)) if (yi == j).any()]))
        return acc, bal
    w = np.ones(len(CL))
    acc0, best = score(w)
    for _ in range(passes):
        for j in range(len(CL)):
            for g in grid:
                t = w.copy()
                t[j] = g
                a, b = score(t)
                if a >= acc0 - max_acc_loss and b > best + 1e-9:
                    w, best = t, b
    return w


def rf_calibrated(Xa, y, seas, tr, te):
    cal = T.fit_iso(T.oof(Xa, y, seas, tr), [y[i] for i in tr])
    rf = T.rf_fit(Xa[tr], [y[i] for i in tr])
    return T.apply_iso(T.proba7(rf, Xa[te]), cal)


def loo(Xa, y, seas, weights=False):
    """Kalibrierte RF-Wahrscheinlichkeiten je Testwinter; mit weights: Entscheidungsgewichte nested
    (nur aus Vorhersagen für die Trainingswinter, je von einem Modell ohne diesen Winter)."""
    n = len(y)
    P = np.zeros((n, len(CL)))
    pred, predw, W = [None] * n, [None] * n, {}
    for w in sorted(set(seas)):
        tr = [i for i in range(n) if seas[i] != w]
        te = [i for i in range(n) if seas[i] == w]
        P[te] = rf_calibrated(Xa, y, seas, tr, te)
        for k, i in enumerate(te):
            pred[i] = CL[int(P[i].argmax())]
        if weights:
            Pin, yin = [], []
            for v in sorted(set(seas[i] for i in tr)):
                tr2 = [i for i in tr if seas[i] != v]
                te2 = [i for i in tr if seas[i] == v]
                Pin.append(rf_calibrated(Xa, y, seas, tr2, te2))
                yin += [y[i] for i in te2]
            W[w] = tune_weights(np.vstack(Pin), yin)
            for i in te:
                predw[i] = CL[int((P[i] * W[w]).argmax())]
    return pred, predw, P, W


def table(L, y, R, days, pairs):
    n = len(y)
    L += ["| Verfahren | Treffer | balanc. | " + " | ".join(f"{c}" for c in CL) + " |", "|---|---|---|" + "---|" * len(CL)]
    for nm, p in R.items():
        ac, ba = MW.acc_bal(y, p)
        rec = []
        for c in CL:
            ii = [i for i in range(n) if y[i] == c]
            rec.append(f"{np.mean([p[i] == c for i in ii]):.0%}" if ii else "–")
        L.append(f"| {nm} | {ac:.3f} | {ba:.3f} | " + " | ".join(rec) + " |")
    L += ["", "_Spalten je Klasse: Anteil der beobachteten Fälle, die das Verfahren erkennt._", ""]
    if pairs:
        L += ["| Vergleich | Δ Treffer | Δ balanc. |", "|---|---|---|"]
        for a_, b_ in pairs:
            cells = []
            for j in (0, 1):
                f = lambda idx, a_=a_, b_=b_, j=j: MW.acc_bal(y, R[a_], idx)[j] - MW.acc_bal(y, R[b_], idx)[j]
                d0 = f(list(range(n)))
                lo, hi = MW.boot(days, f)
                cells.append(f"{100 * d0:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
            L.append(f"| {a_} − {b_} | " + " | ".join(cells) + " |")
        L += ["", "_Prozentpunkte, 95 %-Intervall über Beobachtungstage; enthält es 0, ist der Unterschied nicht gesichert._", ""]


def bal_wo_none(L, y, R, days, pairs, drop="none"):
    """Balancierte Treffer ohne die Klasse `drop` (bei "none" nur eine Handvoll Profile: ein Treffer
    dort verschiebt die balancierten Treffer über 7 Klassen um mehrere Punkte)."""
    keep = [i for i in range(len(y)) if y[i] != drop]
    n_drop = len(y) - len(keep)

    def bal(p, idx):
        cs = sorted({y[i] for i in idx})
        return float(np.mean([np.mean([p[i] == c for i in idx if y[i] == c]) for c in cs]))
    L += [f"**Balanciert ohne `{drop}`** (dort nur {n_drop} Profile; Mittel der Trefferquoten der übrigen Klassen)", "",
          "| Verfahren | balanc. ohne " + drop + " |", "|---|---|"]
    for nm, p in R.items():
        L.append(f"| {nm} | {bal(p, keep):.3f} |")
    L += ["", "| Vergleich | Δ balanc. ohne " + drop + " |", "|---|---|"]
    dk = [days[i] for i in keep]
    for a_, b_ in pairs:
        f = lambda idx, a_=a_, b_=b_: bal(R[a_], [keep[j] for j in idx]) - bal(R[b_], [keep[j] for j in idx])
        d0 = f(list(range(len(keep))))
        lo, hi = MW.boot(dk, f)
        L.append(f"| {a_} − {b_} | {100 * d0:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] |")
    L += [""]


def confusion(L, y, p, title):
    L += [f"**{title}** (Zeilen beobachtet, Spalten Modell)", "", "| beob. \\ Modell | " + " | ".join(CL) + " |",
          "|---|" + "---|" * len(CL)]
    c = Counter(zip(y, p))
    for o in CL:
        L.append(f"| {o} | " + " | ".join(str(c.get((o, m), 0)) for m in CL) + " |")
    L.append("")


def main(a):
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from variant_a import classify as cl
    prof = load_profiles(a.profiles)
    exps = dict(e.split("=", 1) for e in a.exp)
    base = a.base
    data, wx_keys = {}, None
    for nm, pat in exps.items():
        data[nm], wk = load_exp(pat, prof, cl, wx_keys)
        wx_keys = wx_keys or wk
        print(f"{nm}: {len(data[nm])} Profile", flush=True)
    B = data[base]
    ids = sorted(i for i in B if B[i]["ski6"])
    y = [B[i]["y"] for i in ids]
    seas = [B[i]["seas"] for i in ids]
    days = [B[i]["day"] for i in ids]
    L = ["# Kartenklasse über 4 Winter gegen die SLF-Beobachter", "",
         f"{len(ids)} Profile mit Kartenklasse (Winter " + ", ".join(f"{w}: {c}" for w, c in sorted(Counter(seas).items()))
         + "). Jeder Winter einmal Test, trainiert auf den übrigen. Alles aus echten Läufen.", ""]
    if not ids:
        L.append("**Keine Kartenklasse in den Modell-Ausgaben** (Hindcast ohne --app-dir?).")
    else:
        # ── A ──
        S = X(B, ids, "S")
        SW = np.hstack([S, X(B, ids, "WIND")])
        rf, rfw, P, Wt = loo(S, y, seas, weights=True)
        rf_wind, _, _, _ = loo(SW, y, seas)
        R = {"App-Label (assess_ski_quality)": [B[i]["app"] for i in ids],
             "Kartenklasse heute (classify_ski6)": [B[i]["ski6"] for i in ids],
             "RF-Karte (V1: Klasse aus den RF-Wahrscheinlichkeiten)": rf,
             "RF-Karte + Entscheidungsgewichte (V8)": rfw,
             "RF + Windgeschichte (V8)": rf_wind}
        L += ["## A. Kartenklasse, RF-Karte, Gewichte, Windgeschichte", ""]
        table(L, y, R, days, [("Kartenklasse heute (classify_ski6)", "App-Label (assess_ski_quality)"),
                              ("RF-Karte (V1: Klasse aus den RF-Wahrscheinlichkeiten)", "Kartenklasse heute (classify_ski6)"),
                              ("RF-Karte + Entscheidungsgewichte (V8)", "RF-Karte (V1: Klasse aus den RF-Wahrscheinlichkeiten)"),
                              ("RF + Windgeschichte (V8)", "RF-Karte (V1: Klasse aus den RF-Wahrscheinlichkeiten)"),
                              ("RF-Karte + Entscheidungsgewichte (V8)", "Kartenklasse heute (classify_ski6)")])
        bal_wo_none(L, y, R, days, [("RF-Karte (V1: Klasse aus den RF-Wahrscheinlichkeiten)", "Kartenklasse heute (classify_ski6)"),
                                    ("RF-Karte + Entscheidungsgewichte (V8)", "Kartenklasse heute (classify_ski6)"),
                                    ("RF-Karte + Entscheidungsgewichte (V8)", "RF-Karte (V1: Klasse aus den RF-Wahrscheinlichkeiten)")])
        L += ["Entscheidungsgewichte je Testwinter (nur aus den Trainingswintern bestimmt; Faktor auf die kalibrierte "
              "Wahrscheinlichkeit, Treffer dort höchstens 3 Punkte unter ungewichtet):", ""]
        L += ["| Testwinter | " + " | ".join(CL) + " |", "|---|" + "---|" * len(CL)]
        for w, v in sorted(Wt.items()):
            L.append(f"| {w} | " + " | ".join(f"{x:g}" for x in v) + " |")
        mw = np.exp(np.mean([np.log(v) for v in Wt.values()], axis=0))
        L += ["", f"Mittel (geometrisch, für die App): `{json.dumps({c: round(float(x), 2) for c, x in zip(CL, mw)})}`", ""]
        wall = tune_weights(P, y)
        L += [f"Zum Vergleich, gesucht auf den Testwinter-Vorhersagen aller 4 Winter: "
              f"`{json.dumps({c: round(float(x), 2) for c, x in zip(CL, wall)})}`", ""]
        confusion(L, y, R["Kartenklasse heute (classify_ski6)"], "Kartenklasse heute")
        confusion(L, y, rf, "RF-Karte")
        # Kälte-Krusten
        cold = [k for k, i in enumerate(ids) if y[k] == "crust" and B[i]["ta_max168"] is not None and B[i]["ta_max168"] < 1.4]
        if cold:
            L += [f"**Kälte-Krusten** (beobachtet Kruste, Tmax der letzten 7 Tage < 1.4 °C, n {len(cold)}): erkannt von "
                  + ", ".join(f"{nm} {np.mean([p[k] == 'crust' for k in cold]):.0%}" for nm, p in R.items()), ""]
        # Wie oft unterscheiden sich Karte und RF
        L += [f"Kartenklasse und RF-Karte gleich in {np.mean([R['Kartenklasse heute (classify_ski6)'][k] == rf[k] for k in range(len(ids))]):.0%} der Profile.", ""]
        # Zeilen für die Schwellen-Kalibrierung
        rows = [{"id": i, "season": B[i]["seas"], "obs": B[i]["y"], "m": B[i]["app_m"]["m"], "ser": B[i]["app_m"]["ser"]}
                for i in ids]
        Path(a.out).mkdir(parents=True, exist_ok=True)
        Path(a.out, "ski6_rows.json").write_text(json.dumps({"rows": rows}))
        Path(a.out, "rf_weights.json").write_text(json.dumps({c: round(float(x), 3) for c, x in zip(CL, mw)}))
    # ── B ──
    others = [e for e in exps if e != base]
    if others:
        L += ["## B. Gemessener Antrieb gegen ICON (gleiche Profile)", ""]
        for e in others:
            D2 = data[e]
            cid = sorted(i for i in B if i in D2 and B[i]["ski6"] and D2[i]["ski6"])
            if not cid:
                L += [f"{e}: keine gemeinsamen Profile mit Kartenklasse.", ""]
                continue
            yy = [B[i]["y"] for i in cid]
            ss = [B[i]["seas"] for i in cid]
            dd = [B[i]["day"] for i in cid]
            rb, _, _, _ = loo(X(B, cid, "S"), yy, ss)
            re_, _, _, _ = loo(X(D2, cid, "S"), yy, ss)
            R2 = {f"App-Label {base}": [B[i]["app"] for i in cid], f"App-Label {e}": [D2[i]["app"] for i in cid],
                  f"Karte {base}": [B[i]["ski6"] for i in cid], f"Karte {e}": [D2[i]["ski6"] for i in cid],
                  f"RF {base}": rb, f"RF {e}": re_}
            L += [f"### {e} ({len(cid)} Profile)", ""]
            table(L, yy, R2, dd, [(f"App-Label {e}", f"App-Label {base}"), (f"Karte {e}", f"Karte {base}"),
                                  (f"RF {e}", f"RF {base}")])
            dh = {nm: [D[i]["hs_mod"] - D[i]["hs_obs"] for i in cid
                       if D[i]["hs_mod"] is not None and isinstance(D[i]["hs_obs"], (int, float))]
                  for nm, D in ((base, B), (e, D2))}
            L += ["Schneehöhe Modell − Profil (cm): " + ", ".join(
                f"{nm} Mittel {np.mean(v):+.1f}, mittlerer Betrag {np.mean(np.abs(v)):.1f}" for nm, v in dh.items() if v), ""]
    # ── C ──
    if a.icon and Path(a.icon).exists():
        ic = json.loads(Path(a.icon).read_text())
        L += ["## C. Schneehöhe: SNOWPACK gegen ICON-Schneehöhe an den Profilen (V9)", ""]
        cid = [i for i in sorted(B) if i in ic and isinstance(B[i]["hs_obs"], (int, float)) and B[i]["hs_mod"] is not None]
        for m in ("icon_d2", "icon_seamless"):
            sub = [i for i in cid if ic[i].get(m) is not None]
            if not sub:
                L += [f"{m}: keine Werte.", ""]
                continue
            o = np.array([B[i]["hs_obs"] for i in sub], float)
            sp = np.array([B[i]["hs_mod"] for i in sub], float)
            ih = np.array([ic[i][m] for i in sub], float)
            L += [f"**{m}** ({len(sub)} Profile): Modell − Profil in cm, Mittel / mittlerer Betrag / Korrelation", "",
                  "| | SNOWPACK | ICON |", "|---|---|---|",
                  f"| alle | {np.mean(sp - o):+.1f} / {np.mean(np.abs(sp - o)):.1f} / {np.corrcoef(sp, o)[0, 1]:.2f} | "
                  f"{np.mean(ih - o):+.1f} / {np.mean(np.abs(ih - o)):.1f} / {np.corrcoef(ih, o)[0, 1]:.2f} |"]
            el = np.array([float(B[i]["elev"] or 0) for i in sub])
            for lo, hi, nm in ((0, 2000, "unter 2000 m"), (2000, 2500, "2000–2500 m"), (2500, 9000, "über 2500 m")):
                k = (el >= lo) & (el < hi)
                if k.sum() > 20:
                    L.append(f"| {nm} (n {k.sum()}) | {np.mean(sp[k] - o[k]):+.1f} / {np.mean(np.abs(sp[k] - o[k])):.1f} | "
                             f"{np.mean(ih[k] - o[k]):+.1f} / {np.mean(np.abs(ih[k] - o[k])):.1f} |")
            thin_o, thin_s, thin_i = o < 50, sp < 50, ih < 50
            L += ["", f"Dünne Decke (< 50 cm) richtig erkannt: SNOWPACK {np.mean(thin_s == thin_o):.1%}, ICON {np.mean(thin_i == thin_o):.1%}.", ""]
        # Nachbau mit ICON-Schneehöhe als Merkmal
        sub = [i for i in ids if i in ic and ic[i].get("icon_d2") is not None] if ids else []
        if len(sub) > 500:
            yy = [B[i]["y"] for i in sub]
            ss = [B[i]["seas"] for i in sub]
            dd = [B[i]["day"] for i in sub]
            Wx = X(B, sub, "W")
            Wi = np.hstack([Wx, np.array([[ic[i]["icon_d2"]] for i in sub], float)])
            R3 = {"Nachbau nur Wetter": loo(Wx, yy, ss)[0], "Nachbau Wetter + ICON-Schneehöhe": loo(Wi, yy, ss)[0],
                  "SNOWPACK + RF": loo(X(B, sub, "S"), yy, ss)[0]}
            L += [f"**Schliesst die ICON-Schneehöhe die Lücke des Nachbaus?** ({len(sub)} Profile)", ""]
            table(L, yy, R3, dd, [("Nachbau Wetter + ICON-Schneehöhe", "Nachbau nur Wetter"),
                                  ("SNOWPACK + RF", "Nachbau Wetter + ICON-Schneehöhe")])
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "kartenklasse.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--profiles", nargs="+", required=True)
    ap.add_argument("--exp", action="append", required=True, help="name=muster der Modell-Ausgaben")
    ap.add_argument("--base", default="c_kt_p120")
    ap.add_argument("--icon")
    ap.add_argument("--out", default="ml")
    main(ap.parse_args())
