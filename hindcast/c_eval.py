#!/usr/bin/env python3
"""C: Physik-Experimente gegen die SLF-Profile -- gepaart gegen die Basis.

Für jedes Experiment dieselben Profile (Schnittmenge), Modell-Profile stündlich (step_h = 1),
damit die Oberflächentemperatur zur Beobachtungszeit passt. Kennzahlen (Modell − Beobachtung):
Schneehöhe, Oberflächentemperatur, Temperatur 10/30 cm tief (gesamt, Nord-/Südhänge, Windstille),
Oberflächenklasse (SNOWPACK direkt): Treffer, balanciert, Kruste/nass/hart erkannt.
Unterschiede zur Basis mit 95 %-Intervall (Bootstrap über Beobachtungstage).

  python hindcast/c_eval.py --model-dir model --profiles "data/profiles_*.jsonl" \
      --exp c_base="dl/out/model_c_base_*.jsonl" --exp c_k08=... --base c_base --out ml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import error_diag as E  # noqa: E402

CL = ["powder", "crust", "wet", "hard", "faceted", "thin", "none"]


def metrics(R, ids):
    rows = [R[i] for i in ids]
    out = {}

    def col(k, sel=lambda r: True):
        return np.array([r[k] if r.get(k) is not None and sel(r) else np.nan for r in rows], float)
    north = lambda r: r["slope"] >= 20 and r["asp_cos"] > 0.7
    south = lambda r: r["slope"] >= 20 and r["asp_cos"] < -0.7
    calm = lambda r: (r.get("wx_vw_mean24") or 9) < 1.5
    for k, nm in (("hs_err", "HS"), ("tss_err", "T Oberfl."), ("t10_err", "T 10 cm"), ("t30_err", "T 30 cm")):
        out[nm] = col(k)
    out["T Oberfl. Nordhang"] = col("tss_err", north)
    out["T Oberfl. Südhang"] = col("tss_err", south)
    out["T Oberfl. windstill"] = col("tss_err", calm)
    out["T 10 cm Nordhang"] = col("t10_err", north)
    o = np.array([CL.index(r["obs_s"]) if r.get("obs_s") in CL else -1 for r in rows])
    m = np.array([CL.index(r["mod_s"]) if r.get("mod_s") in CL else -2 for r in rows])
    out["_o"], out["_m"] = o, m
    out["_day"] = np.array([r["day"] for r in rows])
    return out


def summ(v):
    v = v[~np.isnan(v)]
    return (np.mean(v), np.mean(np.abs(v)), len(v)) if len(v) else (np.nan, np.nan, 0)


def cls_scores(o, m, idx=None):
    if idx is not None:
        o, m = o[idx], m[idx]
    k = o >= 0
    o, m = o[k], m[k]
    rec = {c: ((m[o == j] == j).mean() if (o == j).any() else np.nan) for j, c in enumerate(CL)}
    bal = np.nanmean([rec[c] for c in CL if (o == CL.index(c)).sum() >= 5])
    return {"acc": (o == m).mean(), "bal": bal, **rec}


def boot(days, f, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    ud = np.unique(days)
    ix = {d: np.where(days == d)[0] for d in ud}
    vals = []
    for _ in range(n):
        s = np.concatenate([ix[d] for d in rng.choice(ud, len(ud))])
        vals.append(f(s))
    return np.nanpercentile(vals, 2.5), np.nanpercentile(vals, 97.5)


def main(a):
    exps = dict(e.split("=", 1) for e in a.exp)
    data = {}
    for name, pat in exps.items():
        ns = argparse.Namespace(model_dir=a.model_dir, profiles=a.profiles, model_out=[pat])
        R, _ = E.load(ns)
        data[name] = {r["id"]: r for r in R if r["season"] != E.NEW}
        print(f"{name}: {len(data[name])} Profile", file=sys.stderr)
    common = sorted(set.intersection(*[set(d) for d in data.values()]))
    M = {n: metrics(d, common) for n, d in data.items()}
    base = a.base
    L = ["# C: Physik-Experimente gegen die SLF-Profile", "",
         f"{len(common)} gemeinsame Profile (alle Experimente haben sie). Vorzeichen Modell − Beobachtung; "
         f"Klammern: mittlerer Betrag. Δ = Experiment − {base}, 95 %-Intervall über Beobachtungstage.", ""]
    keys = ["HS", "T Oberfl.", "T Oberfl. Nordhang", "T Oberfl. Südhang", "T Oberfl. windstill", "T 10 cm",
            "T 10 cm Nordhang", "T 30 cm"]
    L += ["## Bias und mittlerer Fehler", "", "| Experiment | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for n in exps:
        cells = []
        for k in keys:
            b, mae, cnt = summ(M[n][k])
            cells.append(f"{b:+.1f} ({mae:.1f})")
        L.append(f"| {n} | " + " | ".join(cells) + " |")
    L.append("| n | " + " | ".join(str(summ(M[base][k])[2]) for k in keys) + " |")
    L += ["", "_HS in cm, Temperaturen in °C._", ""]
    L += ["## Oberflächenklasse (SNOWPACK direkt)", "",
          "| Experiment | Treffer | balanc. | " + " | ".join(f"{c} erkannt" for c in CL[:6]) + " |", "|---|---|---|" + "---|" * 6]
    for n in exps:
        s = cls_scores(M[n]["_o"], M[n]["_m"])
        L.append(f"| {n} | {s['acc']:.3f} | {s['bal']:.3f} | " + " | ".join(f"{s[c]:.0%}" for c in CL[:6]) + " |")
    L.append("")
    # Δ gegen Basis
    days = M[base]["_day"]
    L += [f"## Unterschied zur Basis ({base})", "",
          "| Experiment | Δ MAE HS [cm] | Δ MAE T Oberfl. [°C] | Δ MAE T 10 cm | Δ Treffer Klasse | Δ balanc. Klasse |",
          "|---|---|---|---|---|---|"]
    for n in exps:
        if n == base:
            continue
        cells = []
        for k in ("HS", "T Oberfl.", "T 10 cm"):
            x, y = np.abs(M[n][k]), np.abs(M[base][k])
            f = lambda s, x=x, y=y: np.nanmean(x[s] - y[s])
            lo, hi = boot(days, f)
            cells.append(f"{np.nanmean(x - y):+.2f} [{lo:+.2f}, {hi:+.2f}]")
        for key in ("acc", "bal"):
            f = lambda s, key=key: cls_scores(M[n]["_o"], M[n]["_m"], s)[key] - cls_scores(M[base]["_o"], M[base]["_m"], s)[key]
            d0 = f(np.arange(len(common)))
            lo, hi = boot(days, f, n=400)
            cells.append(f"{100 * d0:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
        L.append(f"| {n} | " + " | ".join(cells) + " |")
    L += ["", "_Negatives Δ MAE = kleinerer Fehler = besser; Δ Klasse in Prozentpunkten. Enthält das Intervall 0, ist der Unterschied nicht gesichert._", ""]
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "c_eval.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--profiles", nargs="+", required=True)
    ap.add_argument("--exp", action="append", required=True)
    ap.add_argument("--base", default="c_base")
    ap.add_argument("--out", default="ml")
    main(ap.parse_args())
