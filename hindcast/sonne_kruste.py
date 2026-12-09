#!/usr/bin/env python3
"""Zeigt die App an sonnigen Südhängen zu lange «Pulver» statt «Kruste»? Gegen die SLF-Beobachter, 4 Winter.

Nutzt kartenklasse.py (load_profiles, load_exp, loo, X) und mehrwert.py (boot); nichts davon doppelt.
Je Profil: beobachtete Oberflächenklasse, App-Regelklasse (classify_ski6 aus dem Digest des Hindcasts,
ohne RF), App mit RF (kalibrierte RF-Wahrscheinlichkeiten, jeder Winter einmal Test, mal die
Entscheidungsgewichte der App), App-Label (assess_ski_quality), Lage, Zeit, Wettermerkmale.
Ausgegeben werden nur Kennzahlen je Gruppe, keine einzelnen Profile.

  python hindcast/sonne_kruste.py --model-dir model --profiles "data/profiles_*.jsonl" \\
      --exp c_kt_p120="dl/out/model_c_kt_p120_*.jsonl" --base c_kt_p120 --out ml
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kartenklasse as K  # noqa: E402
import mehrwert as MW  # noqa: E402

CL = K.CL
CR, PW = CL.index("crust"), CL.index("powder")
# Entscheidungsgewichte der App (snow-mapper-v17, config/model_params.yaml, rf_map)
W_APP = {"powder": 0.59, "crust": 0.64, "wet": 1.54, "hard": 0.64, "faceted": 1.29, "thin": 1.67, "none": 1.0}
METHODS = ("Regeln", "App mit RF", "App-Label")
LAGE_N = 6                      # kartenklasse: W = [Höhe, Neigung, sin, cos, Monat, Stunde] + wx_keys
SER_7D = 84                     # 7 Tage in 2-h-Schritten (ser.dt_h)


# ── Kennzahlen ──────────────────────────────────────────────────────────────

def m_all(y, p, idx):
    """Kennzahlen auf den Indizes idx: Anteil beobachtet Kruste, Kruste-Recall, -Präzision,
    Anteil (beobachtet Kruste, Modell Pulver), Gesamttreffer."""
    idx = list(idx)
    if not idx:
        return dict.fromkeys(("obs_cr", "rec", "prec", "cr_pw", "acc"), np.nan)
    yo = np.array([y[i] for i in idx])
    po = np.array([p[i] for i in idx])
    oc, pc = yo == "crust", po == "crust"
    return {"obs_cr": oc.mean(), "rec": (pc & oc).sum() / oc.sum() if oc.any() else np.nan,
            "prec": (pc & oc).sum() / pc.sum() if pc.any() else np.nan,
            "cr_pw": (oc & (po == "powder")).mean(), "acc": (yo == po).mean()}


def ci(days, idx, f):
    """95 %-Intervall über Beobachtungstage für f(Teilmenge von idx)."""
    idx = list(idx)
    sub_days = [days[i] for i in idx]
    lo, hi = MW.boot(sub_days, lambda jj: f([idx[j] for j in jj]), n=400)
    return lo, hi


def bal_wo_none(y, p, idx):
    idx = [i for i in idx if y[i] != "none"]
    cs = sorted({y[i] for i in idx})
    return float(np.mean([np.mean([p[i] == c for i in idx if y[i] == c]) for c in cs])) if cs else np.nan


def pct(x):
    return "–" if x is None or not np.isfinite(x) else f"{100 * x:.0f}"


def group_table(L, title, groups, y, R, days):
    """groups: [(Name, Indizes)]. Für jede Gruppe und jedes Verfahren Kennzahlen mit 95 %-Intervall."""
    L += [f"### {title}", "",
          "| Gruppe | n | beob. Kruste % | Verfahren | Kruste-Recall % | Kruste-Präzision % | beob. Kruste, Modell Pulver % | Treffer % |",
          "|---|---|---|---|---|---|---|---|"]
    for gname, idx in groups:
        idx = list(idx)
        n = len(idx)
        flag = " ⚠ n < 30" if n < 30 else ""
        for k, nm in enumerate(METHODS):
            p = R[nm]
            m = m_all(y, p, idx)
            cells = []
            for key in ("rec", "prec", "cr_pw", "acc"):
                if n < 30 or not np.isfinite(m[key]):
                    cells.append(pct(m[key]))
                    continue
                lo, hi = ci(days, idx, lambda jj, key=key: m_all(y, p, jj)[key])
                cells.append(f"{pct(m[key])} [{pct(lo)}–{pct(hi)}]")
            head = f"| {gname}{flag} | {n} | {pct(m['obs_cr'])} |" if k == 0 else "| | | |"
            L.append(f"{head} {nm} | " + " | ".join(cells) + " |")
    L += ["", "_95 %-Intervall: Bootstrap über Beobachtungstage. Gruppen mit n < 30 (⚠) nur zur Vollständigkeit, "
              "nicht interpretieren._", ""]


# ── Ableitungen aus den Modell-Ausgaben ────────────────────────────────────

def ser_feats(app_m):
    """Aus der 10-Tage-Serie des Digests (2-h-Schritte): top_lw-Maximum der letzten 7 Tage, Neuschnee seit
    diesem Maximum (Zunahme der Schneehöhe), gefrorene Nächte seither (top_lw fällt nach > 0.1 % unter 0.05 %),
    Schmelz-Gefrier-Zyklen in 7 Tagen."""
    s = (app_m or {}).get("ser") or {}
    lw, hs = s.get("top_lw") or [], s.get("hs") or []
    if not lw or len(lw) != len(hs):
        return None
    lw, hs = lw[-SER_7D:], hs[-SER_7D:]
    k = int(np.argmax(lw))
    gain = max(0.0, max(hs[k:]) - hs[k]) if hs else 0.0
    froze_after = any(v < 0.05 for v in lw[k + 1:]) if lw[k] > 0.1 else False
    cyc, wet = 0, False
    for v in lw:
        if v > 0.1:
            wet = True
        elif v < 0.05 and wet:
            cyc += 1
            wet = False
    return {"lw_max7": float(lw[k]), "hn_since_max": float(gain), "froze_after": froze_after, "cycles7": cyc}


def main(a):
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from variant_a import classify as cl
    prof = K.load_profiles(a.profiles)
    exps = dict(e.split("=", 1) for e in a.exp)
    B, wx_keys = K.load_exp(exps[a.base], prof, cl)
    ids = sorted(i for i in B if B[i]["ski6"])
    y = [B[i]["y"] for i in ids]
    seas = [B[i]["seas"] for i in ids]
    days = [B[i]["day"] for i in ids]
    n = len(ids)
    Wm = K.X(B, ids, "W")
    wx = lambda key: np.array([Wm[k, LAGE_N + wx_keys.index(key)] if key in wx_keys else -999.0 for k in range(n)])

    # Lage: beobachtete Exposition/Neigung/Höhe am Profil (sonst die des Modellhangs)
    def num(v):
        return float(v) if isinstance(v, (int, float)) else None
    asp = np.array([np.nan if MW.aspect_deg(prof[i].get("aspect")) is None else MW.aspect_deg(prof[i].get("aspect"))
                    for i in ids], float)
    slope = np.array([num(prof[i].get("slope")) if num(prof[i].get("slope")) is not None else Wm[k, 1]
                      for k, i in enumerate(ids)], float)
    elev = np.array([num(prof[i].get("elev")) if num(prof[i].get("elev")) is not None else Wm[k, 0]
                     for k, i in enumerate(ids)], float)
    month = np.array([int(prof[i]["t"][5:7]) for i in ids])
    hour = np.array([int(prof[i]["t"][11:13]) if len(prof[i]["t"]) >= 13 else 12 for i in ids])

    # Verfahren
    S = K.X(B, ids, "S")
    _, _, P, _ = K.loo(S, y, seas)
    wv = lambda wc=W_APP["crust"]: np.array([wc if c == "crust" else W_APP[c] for c in CL])
    rf_cls = lambda PP, w: [CL[int(k)] for k in (PP * w).argmax(axis=1)]
    R = {"Regeln": [B[i]["ski6"] for i in ids], "App mit RF": rf_cls(P, wv()), "App-Label": [B[i]["app"] for i in ids]}

    # Gruppen
    flat = slope < 15
    south = ~flat & (asp >= 135) & (asp <= 225)
    north = ~flat & ((asp >= 315) | (asp <= 45))
    ew = ~flat & ~south & ~north & np.isfinite(asp)
    ha0, cln, hss = wx("h_above0_168"), wx("clear_night_h168"), wx("h_since_snow")
    # «Sonnige Tage» seit dem letzten Schneefall (Näherung aus den vorhandenen wx-Merkmalen, s. Bericht):
    # Tage seit Schneefall, gedeckelt durch die Tage mit Plusgraden bzw. klaren Nächten der letzten 7 Tage
    d_since = np.where(hss >= 0, hss / 24.0, 0.0)
    d_warm = np.where(ha0 >= 0, ha0 / 6.0, 0.0)          # 6 h über 0 °C = ein warmer Tag
    d_clear = np.where(cln >= 0, cln / 8.0, 0.0)          # 8 h klar in der Nacht = eine klare Nacht
    sunny_days = np.minimum(d_since, np.maximum(d_warm, d_clear))
    feb_apr = (month >= 2) & (month <= 4)
    ix = np.arange(n)

    L = ["# Sonnenkruste: zeigt die App an Südhängen zu lange Pulver?", "",
         f"{n} SLF-Profile mit Kartenklasse aus dem Hindcast (Winter "
         + ", ".join(f"{w}: {c}" for w, c in sorted(Counter(seas).items())) + "). Alles aus echten Läufen.", "",
         "**Verfahren**",
         "- *Regeln*: classify_ski6 ohne RF, aus dem Digest des Hindcasts (App-Stand des Laufs, damals ohne RF-Karte).",
         "- *App mit RF*: kalibrierte RF-Wahrscheinlichkeiten, jeder Winter einmal Test (kartenklasse.loo), "
         "Klasse = argmax(P × RF_W_*) mit den Gewichten der App.",
         "- *App-Label*: assess_ski_quality.", "",
         "**Sonnige Phase**: Tage seit dem letzten Schneefall (wx `h_since_snow`), höchstens so viele wie Tage mit "
         "Plusgraden in den letzten 7 Tagen (`h_above0_168` / 6 h) oder klare Nächte (`clear_night_h168` / 8 h), "
         "je der grössere der beiden. Eine Näherung: die wx-Merkmale zählen über 7 Tage, nicht genau seit dem Schneefall.", ""]

    L += ["## 1. Gruppen", ""]
    group_table(L, "Exposition (alle Monate)", [("Süd 135–225°", ix[south]), ("Nord 315–45°", ix[north]),
                                               ("Ost/West", ix[ew]), ("flach < 15°", ix[flat])], y, R, days)
    group_table(L, "Höhe", [(nm, ix[(elev >= lo) & (elev < hi)]) for nm, lo, hi in
                            (("< 2000 m", 0, 2000), ("2000–2500 m", 2000, 2500), ("2500–3000 m", 2500, 3000),
                             ("> 3000 m", 3000, 9999))], y, R, days)
    group_table(L, "Monat", [("Dez–Jan", ix[(month == 12) | (month == 1)]), ("Feb", ix[month == 2]),
                             ("März", ix[month == 3]), ("April+", ix[(month >= 4) & (month <= 6)])], y, R, days)
    group_table(L, "Sonnige Phase (alle Monate)", [("0 Tage", ix[sunny_days < 1]), (">= 1 Tag", ix[sunny_days >= 1]),
                                                   (">= 2 Tage", ix[sunny_days >= 2])], y, R, days)

    # ── Hauptvergleich ──
    L += ["## 2. Hauptvergleich: Süd gegen Nord, Februar bis April, nach sonnigen Tagen", ""]
    main_groups = []
    for dmin in (1, 2):
        for nm, msk in (("Süd", south), ("Nord", north)):
            main_groups.append((f"{nm}, >= {dmin} sonnige(r) Tag(e)", ix[msk & feb_apr & (sunny_days >= dmin)]))
    group_table(L, "Feb–April", main_groups, y, R, days)
    L += ["**Kruste-Recall App mit RF − Regeln (gepaart, gleiche Profile)**", "",
          "| Gruppe | n beob. Kruste | Δ Recall (RF − Regeln) |", "|---|---|---|"]
    for gname, idx in main_groups:
        cr = [i for i in idx if y[i] == "crust"]
        if len(cr) < 10:
            L.append(f"| {gname} | {len(cr)} | zu wenig |")
            continue
        f = lambda jj: np.mean([R["App mit RF"][i] == "crust" for i in jj]) - np.mean([R["Regeln"][i] == "crust" for i in jj])
        d0 = f(cr)
        lo, hi = ci(days, cr, f)
        L.append(f"| {gname} | {len(cr)} | {100 * d0:+.0f} [{100 * lo:+.0f}, {100 * hi:+.0f}] Punkte |")
    L.append("")

    # ── Varianten ──
    L += ["## 3. Varianten (jeder Winter einmal Test, gepaart gegen heute = App mit RF)", ""]
    sf = [ser_feats(B[i]["app_m"]) for i in ids]
    have = np.array([s is not None for s in sf])
    lwmax = np.array([s["lw_max7"] if s else 0.0 for s in sf])
    hn_after = np.array([s["hn_since_max"] if s else 99.0 for s in sf])
    froze = np.array([bool(s and s["froze_after"]) for s in sf])
    cyc = np.array([s["cycles7"] if s else 0 for s in sf], float)
    L += [f"Serie top_lw/HS aus dem Digest bei {have.sum()} von {n} Profilen.", ""]
    today = R["App mit RF"]
    V = {}
    for thr in (0.3, 0.4, 0.6):
        rule = have & (lwmax >= thr) & (hn_after < 5.0) & froze
        V[f"a) Sonnenkruste überstimmt RF (top_lw >= {thr} %, < 5 cm Neuschnee, gefrorene Nacht)"] = \
            ["crust" if rule[k] else today[k] for k in range(n)]
    for wc in (0.8, 1.0, 1.2):
        V[f"b) RF_W_CRUST {wc}"] = rf_cls(P, wv(wc))
    extra = np.column_stack([lwmax, hn_after, cyc, froze.astype(float), d_warm, d_clear, d_since,
                             np.where(np.isfinite(asp), np.cos(np.radians(asp - 180)) * np.sin(np.radians(np.nan_to_num(slope))), 0.0),
                             wx("iswr_sum72")])
    _, _, Pc, _ = K.loo(np.hstack([S, np.nan_to_num(extra, nan=-999.0)]), y, seas)
    V["c) RF + top_lw-Max, Neuschnee seither, Zyklen, gefrorene Nacht, warme/klare Tage, Südlage, Strahlung 72 h"] = rf_cls(Pc, wv())

    s_fa, n_fa = list(ix[south & feb_apr]), list(ix[north & feb_apr])
    s_cr, n_cr = [i for i in s_fa if y[i] == "crust"], [i for i in n_fa if y[i] == "crust"]
    L += [f"Kruste-Recall Süd/Nord: beobachtete Krusten an Süd- bzw. Nordhängen Feb–April (n {len(s_cr)} / {len(n_cr)}).", "",
          "| Variante | Treffer | Δ Treffer | balanc. ohne none | Δ balanc. | Recall Kruste Süd | Δ | Recall Kruste Nord | Δ |",
          "|---|---|---|---|---|---|---|---|---|"]
    allx = list(range(n))

    def row(nm, p):
        acc = np.mean([p[i] == y[i] for i in allx])
        bal = bal_wo_none(y, p, allx)
        cells = [f"{acc:.3f}"]
        if p is today:
            cells.append("–")
        else:
            f = lambda jj: np.mean([p[i] == y[i] for i in jj]) - np.mean([today[i] == y[i] for i in jj])
            lo, hi = ci(days, allx, f)
            cells.append(f"{100 * f(allx):+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
        cells.append(f"{bal:.3f}")
        if p is today:
            cells.append("–")
        else:
            f = lambda jj: bal_wo_none(y, p, jj) - bal_wo_none(y, today, jj)
            lo, hi = ci(days, allx, f)
            cells.append(f"{100 * f(allx):+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
        for grp in (s_cr, n_cr):
            r = np.mean([p[i] == "crust" for i in grp]) if grp else np.nan
            cells.append(pct(r))
            if p is today or len(grp) < 10:
                cells.append("–")
            else:
                f = lambda jj: np.mean([p[i] == "crust" for i in jj]) - np.mean([today[i] == "crust" for i in jj])
                lo, hi = ci(days, grp, f)
                cells.append(f"{100 * f(grp):+.0f} [{100 * lo:+.0f}, {100 * hi:+.0f}]")
        L.append(f"| {nm} | " + " | ".join(cells) + " |")
        return acc, bal

    res = {"heute (App mit RF)": row("heute (App mit RF)", today), "Regeln allein": row("Regeln allein", R["Regeln"])}
    for nm, p in V.items():
        res[nm] = row(nm, p)
    L += ["", "_Δ gegen heute in Prozentpunkten, 95 %-Intervall über Beobachtungstage. «balanc. ohne none»: Mittel der "
              "Trefferquoten der beobachteten Klassen ohne «kein Schnee» (dort nur eine Handvoll Profile)._", ""]

    # ── Empfehlung ──
    a0, b0 = res["heute (App mit RF)"]
    rec_today_s = np.mean([today[i] == "crust" for i in s_cr]) if s_cr else np.nan
    best, best_gain = None, 0.0
    lines = []
    for nm, p in V.items():
        acc, bal = res[nm]
        rs = np.mean([p[i] == "crust" for i in s_cr]) if s_cr else np.nan
        # Bedingung: Gesamttreffer höchstens 0.5 Punkte schlechter, balanciert nicht schlechter, Südkruste besser
        ok = acc >= a0 - 0.005 and bal >= b0 - 0.002 and rs > rec_today_s + 0.03
        lines.append(f"- {nm}: Treffer {100 * (acc - a0):+.1f}, balanciert {100 * (bal - b0):+.1f}, "
                     f"Kruste Süd {100 * (rs - rec_today_s):+.0f} Punkte → {'erfüllt' if ok else 'nicht erfüllt'}")
        if ok and bal - b0 > best_gain:
            best, best_gain = nm, bal - b0
    L += ["## 4. Empfehlung", "",
          "Kriterium: Gesamttreffer höchstens 0,5 Punkte schlechter als heute, balancierte Treffer nicht schlechter, "
          "Kruste-Recall an Südhängen (Feb–April) mindestens 3 Punkte besser. Unter den erfüllten die mit dem grössten "
          "Gewinn bei den balancierten Treffern.", ""] + lines + [""]
    if best:
        L += [f"**Empfehlung: {best}.** Die Intervalle in der Tabelle oben zeigen, ob der Gewinn gesichert ist.", ""]
    else:
        L += ["**Empfehlung: nichts ändern.** Keine Variante verbessert die Südhang-Krusten, ohne die Gesamttreffer "
              "oder die balancierten Treffer zu verschlechtern.", ""]

    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "sonne_kruste.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--profiles", nargs="+", required=True)
    ap.add_argument("--exp", action="append", required=True, help='name="glob" der Modell-Ausgaben')
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", default="ml")
    main(ap.parse_args())
