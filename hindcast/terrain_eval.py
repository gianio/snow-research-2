#!/usr/bin/env python3
"""Gelände-Vorschläge ohne Alpine3D, gegen die SLF-Profile über 4 Winter.

Liest die Modellprofile der Experimente (profile-hindcast, mit --terrain gerechnet):
  c_kt_p120  Basis (wie die App), mit Gelände-Merkmalen je Profil
  t_hor      derselbe virtuelle Hang, aber mit dem echten Horizont des Profilorts (MeteoIO SHADE)
  t_north    Nordhang gleicher Höhe und Neigung (nur Profile mit >= 20 % Geländeschatten)
  t_lee/t_luv  Niederschlag +40 % / -30 %
  t_w06/t_w14  Wind x0.6 / x1.4

Geprüft (jeder Winter einmal Test, RF je Testwinter neu trainiert, Gewichte wie in der App):
  S1  Schatten: echter Horizont gegen keinen Schatten und gegen die Mischung der Karte
      (RF-Wahrscheinlichkeiten eigener Hang / Nordhang, gewichtet mit dem Schattenanteil)
  W2  Niederschlag nach Lee/Luv (Sx beim Schneefall): t_lee im Lee, t_luv am Grat, sonst Basis
  W3  Wind nach Gelände (Liston: Krümmung + Neigung im Wind): t_w06 / t_w14 / Basis
  W1+S2  Gelände als RF-Merkmale (Sx unter Transportwind, Lee/Luv-Stunden, Krümmung, Himmelsanteil,
      Schattenstunden morgens/nachmittags)
  N2  Messung als Merkmal: Schneehöhe der nächsten IMIS/SMN-Station (optional, --obs)

  python hindcast/terrain_eval.py --model-dir model --profiles "data/profiles_*.jsonl" \\
      --out-glob "dl/out/model_{e}_*.jsonl" [--obs obs/obs_hist.npz] --out ml
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kartenklasse as K  # noqa: E402
import mehrwert as MW  # noqa: E402
import surface_rf_train as T  # noqa: E402

CL = K.CL
# Entscheidungsgewichte wie in der App (config/model_params.yaml, rf_map)
W_APP = np.array([{"powder": 0.59, "crust": 0.64, "wet": 1.54, "hard": 0.64, "faceted": 1.29,
                   "thin": 1.67, "none": 1.0}[c] for c in CL])
TER_KEYS = ["sx300_tr72", "sx100_tr72", "sx300_trss", "sx100_trss", "oms_trss", "lee_h72", "luv_h72",
            "lee_hss", "luv_hss", "sx300_snow", "curv", "svf", "sun_blocked", "sun_am_h", "sun_pm_h",
            "dem_slope", "dem_aspect_n", "dem_aspect_e"]


def load_terrain(pat):
    out = {}
    for f in sorted(glob.glob(pat)):
        for line in open(f, encoding="utf-8"):
            m = json.loads(line)
            out.setdefault(m["profile_id"], m.get("terrain") or {})
    return out


def probs(Xtr_all, y, seas, Xs_test):
    """Kalibrierte RF-Wahrscheinlichkeiten je Testwinter. Xtr_all: Merkmale zum Trainieren (alle Profile);
    Xs_test: Liste weiterer Merkmalsfelder (gleiche Zeilen), für die das Testwinter-Modell vorhersagt."""
    n = len(y)
    outs = [np.zeros((n, len(CL))) for _ in Xs_test]
    for w in sorted(set(seas)):
        tr = [i for i in range(n) if seas[i] != w]
        te = [i for i in range(n) if seas[i] == w]
        cal = T.fit_iso(T.oof(Xtr_all, y, seas, tr), [y[i] for i in tr])
        rf = T.rf_fit(Xtr_all[tr], [y[i] for i in tr])
        for o, Xt in zip(outs, Xs_test):
            o[te] = T.apply_iso(T.proba7(rf, Xt[te]), cal)
    return outs


def cls(P):
    return [CL[int(k)] for k in (P * W_APP).argmax(axis=1)]


def bal_wo_none(y, p, idx=None):
    idx = range(len(y)) if idx is None else idx
    idx = [i for i in idx if y[i] != "none"]
    cs = sorted({y[i] for i in idx})
    return float(np.mean([np.mean([p[i] == c for i in idx if y[i] == c]) for c in cs]))


def table(L, y, R, days, base_name, sub=None, title=None):
    """Treffer, balanciert ohne none, Trefferquote je Klasse; Δ gegen base_name mit 95 %-Intervall über Tage."""
    idx = list(range(len(y))) if sub is None else list(sub)
    if title:
        L += [title, ""]
    L += ["| Verfahren | n | Treffer | balanc. ohne none | " + " | ".join(c for c in CL if c != "none")
          + " | Δ Treffer | Δ balanc. |", "|---|---|---|---|" + "---|" * (len(CL) - 1) + "---|---|"]
    dsub = [days[i] for i in idx]
    for nm, p in R.items():
        acc = np.mean([p[i] == y[i] for i in idx])
        bal = bal_wo_none(y, p, idx)
        rec = []
        for c in CL:
            if c == "none":
                continue
            ii = [i for i in idx if y[i] == c]
            rec.append(f"{np.mean([p[i] == c for i in ii]):.0%}" if ii else "–")
        if nm == base_name:
            d1 = d2 = "–"
        else:
            b = R[base_name]
            fa = lambda jj: np.mean([p[idx[j]] == y[idx[j]] for j in jj]) - np.mean([b[idx[j]] == y[idx[j]] for j in jj])
            fb = lambda jj: bal_wo_none(y, p, [idx[j] for j in jj]) - bal_wo_none(y, b, [idx[j] for j in jj])
            a0, b0 = fa(range(len(idx))), fb(range(len(idx)))
            la, ha = MW.boot(dsub, fa)
            lb, hb = MW.boot(dsub, fb)
            d1 = f"{100 * a0:+.1f} [{100 * la:+.1f}, {100 * ha:+.1f}]"
            d2 = f"{100 * b0:+.1f} [{100 * lb:+.1f}, {100 * hb:+.1f}]"
        L.append(f"| {nm} | {len(idx)} | {acc:.3f} | {bal:.3f} | " + " | ".join(rec) + f" | {d1} | {d2} |")
    L += ["", "_Δ gegen die erste Zeile, Prozentpunkte, 95 %-Intervall über Beobachtungstage; enthält es 0, "
              "ist der Unterschied nicht gesichert._", ""]


def hs_line(L, name, D, ids):
    v = [D[i]["hs_mod"] - D[i]["hs_obs"] for i in ids
         if D[i]["hs_mod"] is not None and isinstance(D[i]["hs_obs"], (int, float))]
    if v:
        L.append(f"| {name} | {len(v)} | {np.mean(v):+.1f} | {np.mean(np.abs(v)):.1f} |")


def obs_hs(obs_path, prof, ids):
    """{id: (HS jetzt, Änderung 72 h)} der nächsten Station mit Schneehöhe (<= 15 km, |dz| <= 400 m)."""
    z = np.load(obs_path, allow_pickle=False)
    data, qs = z["data"], [str(q) for q in z["qs"]]
    t0 = datetime.fromisoformat(str(z["t0"]))
    lat, lon, el = z["lat"].astype(float), z["lon"].astype(float), z["elev"].astype(float)
    hs = data[:, qs.index("hs"), :].astype(np.float32)
    out = {}
    for i in ids:
        p = prof[i]
        k = int((datetime.fromisoformat(p["t"][:13] + ":00") - t0).total_seconds() // 3600)
        if not 72 <= k < hs.shape[1]:
            continue
        d = np.hypot((lon - p["lon"]) * 111.2 * np.cos(np.radians(p["lat"])), (lat - p["lat"]) * 111.2)
        dz = np.abs(el - float(p.get("elev") or 0))
        for s in np.argsort(d):
            if d[s] > 15:
                break
            if dz[s] > 400:
                continue
            a, b = hs[s, k], hs[s, k - 72]
            if np.isfinite(a) and np.isfinite(b):
                out[i] = (float(a), float(a - b))
                break
    return out


def main(a):
    sys.path.insert(0, str(Path(a.model_dir).resolve()))
    from variant_a import classify as cl
    prof = K.load_profiles(a.profiles)
    pat = lambda e: a.out_glob.format(e=e)
    data, wx_keys = {}, None
    for e in ("c_kt_p120", "t_hor", "t_north", "t_lee", "t_luv", "t_w06", "t_w14"):
        if not glob.glob(pat(e)):
            print(f"{e}: keine Ausgaben", flush=True)
            continue
        data[e], wk = K.load_exp(pat(e), prof, cl, wx_keys)
        wx_keys = wx_keys or wk
        print(f"{e}: {len(data[e])} Profile", flush=True)
    B = data["c_kt_p120"]
    ter = load_terrain(pat("c_kt_p120"))
    ids = sorted(i for i in B if ter.get(i))
    y = [B[i]["y"] for i in ids]
    seas = [B[i]["seas"] for i in ids]
    days = [B[i]["day"] for i in ids]
    S = K.X(B, ids, "S")
    L = ["# Gelände-Vorschläge ohne Alpine3D, gegen die SLF-Profile", "",
         f"{len(ids)} Profile mit Gelände (Copernicus GLO-30), Winter "
         + ", ".join(f"{w}: {c}" for w, c in sorted(Counter(seas).items()))
         + ". Jeder Winter einmal Test; RF je Testwinter neu trainiert, Klassen mit den Entscheidungsgewichten der App. "
           "Alles aus echten Läufen.", ""]
    P_base, = probs(S, y, seas, [S])
    R0 = {"Basis (heute, ohne Schatten im Lauf)": cls(P_base)}

    # ── S1 Schatten ──
    blk = np.array([float((ter[i].get("sun_blocked") or 0.0)) for i in ids])
    L += ["## S1. Geländeschatten", "",
          "Anteil der direkten Sonne (klarer Himmel, Profiltag), den das Gelände wegnimmt: "
          + ", ".join(f"{lo:.0%}–{hi:.0%}: {int(((blk >= lo) & (blk < hi)).sum())}"
                      for lo, hi in ((0, .1), (.1, .3), (.3, .6), (.6, 1.01))), ""]
    if "t_hor" in data:
        H = data["t_hor"]
        cid = [k for k, i in enumerate(ids) if i in H]
        Sh = S.copy()
        for k in cid:
            Sh[k] = K.X(H, [ids[k]], "S")[0]
        P_hor, = probs(Sh, y, seas, [Sh])
        R = {**R0, "echter Horizont im Lauf (SHADE)": cls(P_hor)}
        if "t_north" in data:
            N = data["t_north"]
            Sn = S.copy()
            have_n = np.zeros(len(ids), bool)
            for k, i in enumerate(ids):
                if i in N:
                    Sn[k] = K.X(N, [i], "S")[0]
                    have_n[k] = True
            P_own, P_n = probs(S, y, seas, [S, Sn])
            b = np.where(have_n, blk, 0.0)[:, None]
            R["Mischung wie die Karte (eigener Hang / Nordhang)"] = cls((1 - b) * P_own + b * P_n)
        table(L, y, R, days, "Basis (heute, ohne Schatten im Lauf)", sub=cid, title=f"**Alle Profile** ({len(cid)})")
        for lo, hi, nm in ((0.3, 1.01, "Schatten >= 30 %"), (0.6, 1.01, "Schatten >= 60 %")):
            sub = [k for k in cid if lo <= blk[k] < hi]
            if len(sub) >= 50:
                table(L, y, R, days, "Basis (heute, ohne Schatten im Lauf)", sub=sub, title=f"**{nm}** ({len(sub)})")
        L += ["Schneehöhe Modell − Profil (cm):", "", "| Lauf | n | Mittel | mittlerer Betrag |", "|---|---|---|---|"]
        hs_line(L, "Basis", B, [i for i in ids if i in H])
        hs_line(L, "echter Horizont", H, [i for i in ids if i in H])
        L.append("")

    # ── W2 Niederschlag nach Lee/Luv ──
    sxs = np.array([np.nan if ter[i].get("sx300_snow") is None else ter[i]["sx300_snow"] for i in ids])
    if "t_lee" in data and "t_luv" in data and np.isfinite(sxs).sum() > 100:
        q25, q75 = np.nanpercentile(sxs, [25, 75])
        L += ["## W2. Niederschlag nach Lee und Luv (Winstral-Sx beim Schneefall, 300 m)", "",
              f"Lee: Sx >= {q75:.1f}° (oberstes Viertel), Grat/Luv: Sx <= {q25:.1f}° (unterstes Viertel), dazwischen Basis.", ""]
        Lx, Ux = data["t_lee"], data["t_luv"]
        choice = ["lee" if s >= q75 else "luv" if s <= q25 else "base" if np.isfinite(s) else "base" for s in sxs]
        Sw = S.copy()
        ok = np.ones(len(ids), bool)
        for k, i in enumerate(ids):
            D = Lx if choice[k] == "lee" else Ux if choice[k] == "luv" else None
            if D is not None:
                if i in D:
                    Sw[k] = K.X(D, [i], "S")[0]
                else:
                    ok[k] = False
        P_w, = probs(Sw, y, seas, [Sw])
        sub = [k for k in range(len(ids)) if ok[k]]
        R = {**R0, "Niederschlag nach Lee/Luv": cls(P_w)}
        table(L, y, R, days, "Basis (heute, ohne Schatten im Lauf)", sub=sub, title=f"**Alle Profile** ({len(sub)})")
        for c, nm in (("lee", "nur Lee-Profile"), ("luv", "nur Grat/Luv-Profile")):
            ss = [k for k in sub if choice[k] == c]
            if len(ss) >= 50:
                table(L, y, R, days, "Basis (heute, ohne Schatten im Lauf)", sub=ss, title=f"**{nm}** ({len(ss)})")
        L += ["Schneehöhe Modell − Profil (cm):", "", "| Lauf | n | Mittel | mittlerer Betrag |", "|---|---|---|---|"]
        for c, D, nm in (("lee", Lx, "Lee"), ("luv", Ux, "Grat/Luv")):
            ii = [ids[k] for k in sub if choice[k] == c]
            hs_line(L, f"{nm}: Basis", B, ii)
            hs_line(L, f"{nm}: angepasster Niederschlag", D, [i for i in ii if i in D])
        L.append("")

    # ── W3 Wind nach Gelände (Liston) ──
    if "t_w06" in data and "t_w14" in data:
        curv = np.array([ter[i].get("curv") or 0.0 for i in ids])
        oms = np.array([np.nan if ter[i].get("oms_trss") is None else ter[i]["oms_trss"] for i in ids])
        oms = np.nan_to_num(oms)
        oc = np.clip(curv / (2 * np.percentile(np.abs(curv), 99) + 1e-9), -0.5, 0.5)
        os_ = np.clip(oms / (2 * np.percentile(np.abs(oms), 99) + 1e-9), -0.5, 0.5)
        Wf = 1 + 0.5 * os_ + 0.5 * oc
        lo_t, hi_t = np.percentile(Wf, [25, 75])
        L += ["## W3. Wind nach Gelände (Liston: Krümmung + Neigung im Wind)", "",
              f"Windfaktor 1 + 0.5·Ωs + 0.5·Ωc; unterstes Viertel (<= {lo_t:.2f}) rechnet mit Wind x0.6, oberstes "
              f"(>= {hi_t:.2f}) mit x1.4, dazwischen Basis.", ""]
        Dl, Dh = data["t_w06"], data["t_w14"]
        Sw = S.copy()
        ok = np.ones(len(ids), bool)
        ch = ["low" if w <= lo_t else "high" if w >= hi_t else "base" for w in Wf]
        for k, i in enumerate(ids):
            D = Dl if ch[k] == "low" else Dh if ch[k] == "high" else None
            if D is not None:
                if i in D:
                    Sw[k] = K.X(D, [i], "S")[0]
                else:
                    ok[k] = False
        P_w, = probs(Sw, y, seas, [Sw])
        sub = [k for k in range(len(ids)) if ok[k]]
        R = {**R0, "Wind nach Gelände": cls(P_w)}
        table(L, y, R, days, "Basis (heute, ohne Schatten im Lauf)", sub=sub, title=f"**Alle Profile** ({len(sub)})")
        for c, nm in (("low", "nur geschützt (Wind x0.6)"), ("high", "nur exponiert (Wind x1.4)")):
            ss = [k for k in sub if ch[k] == c]
            if len(ss) >= 50:
                table(L, y, R, days, "Basis (heute, ohne Schatten im Lauf)", sub=ss, title=f"**{nm}** ({len(ss)})")

    # ── W1 + S2 Gelände als RF-Merkmale ──
    Tf = np.array([[np.nan if ter[i].get(k) is None else float(ter[i][k]) for k in TER_KEYS] for i in ids])
    Tf = np.nan_to_num(Tf, nan=-999.0)
    St = np.hstack([S, Tf])
    P_t, = probs(St, y, seas, [St])
    wind_k = [j for j, k in enumerate(TER_KEYS) if k.startswith(("sx", "lee", "luv", "oms", "curv"))]
    sun_k = [j for j, k in enumerate(TER_KEYS) if k.startswith(("svf", "sun"))]
    P_wk, = probs(np.hstack([S, Tf[:, wind_k]]), y, seas, [np.hstack([S, Tf[:, wind_k]])])
    P_sk, = probs(np.hstack([S, Tf[:, sun_k]]), y, seas, [np.hstack([S, Tf[:, sun_k]])])
    R = {**R0, "+ Wind-Gelände (Sx, Lee/Luv, Krümmung)": cls(P_wk), "+ Sonne-Gelände (Himmel, Schattenstunden)": cls(P_sk),
         "+ alles Gelände": cls(P_t)}
    L += ["## W1 + S2. Gelände als Merkmale für den RF", "",
          "Ohne neue Läufe: die Werte der 50-m-Zelle (hier am Profilort) gehen zusätzlich in den RF.", ""]
    table(L, y, R, days, "Basis (heute, ohne Schatten im Lauf)")
    rf = T.rf_fit(St, y)
    imp = sorted(zip(rf.feature_importances_[S.shape[1]:], TER_KEYS), reverse=True)[:8]
    L += ["Wichtigste Gelände-Merkmale im RF (alle Winter): " + ", ".join(f"{k} {v:.3f}" for v, k in imp), ""]

    # ── N2 Messung als Merkmal ──
    if a.obs and Path(a.obs).exists():
        oh = obs_hs(a.obs, prof, ids)
        sub = [k for k, i in enumerate(ids) if i in oh]
        L += ["## N2. Messung einrechnen (einfach): Schneehöhe der nächsten Station als Merkmal", "",
              f"Nächste IMIS/SMN-Station mit Schneehöhe (<= 15 km, <= 400 m Höhenunterschied): {len(sub)} von {len(ids)} Profilen.", ""]
        if len(sub) > 500:
            yy, ss, dd = [y[k] for k in sub], [seas[k] for k in sub], [days[k] for k in sub]
            Ss = S[sub]
            hsm = np.array([[B[ids[k]]["hs_mod"] or 0.0] for k in sub], float)
            O = np.array([[oh[ids[k]][0], oh[ids[k]][1], hsm[j, 0] - oh[ids[k]][0]] for j, k in enumerate(sub)], float)
            So = np.hstack([Ss, O])
            P1, = probs(Ss, yy, ss, [Ss])
            P2, = probs(So, yy, ss, [So])
            table(L, yy, {"Basis (heute, ohne Schatten im Lauf)": cls(P1), "+ Stationsschneehöhe, 72-h-Änderung, Modell − Station": cls(P2)},
                  dd, "Basis (heute, ohne Schatten im Lauf)")
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "terrain_eval.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--profiles", nargs="+", required=True)
    ap.add_argument("--out-glob", default="dl/out/model_{e}_*.jsonl")
    ap.add_argument("--obs")
    ap.add_argument("--out", default="ml")
    main(ap.parse_args())
