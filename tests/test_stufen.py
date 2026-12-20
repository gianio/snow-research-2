"""Stufenmodell mit künstlichen Daten (keine echten Meldungen): Schema, Stufen, Prüfung, Speicher, Verschlüsselung.

    python -m pytest tests/test_stufen.py -q
"""
import json
import os
import subprocess
import sys
from datetime import date, timedelta

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "hindcast"))

from stufen import merkmale as M  # noqa: E402
from stufen import modell as MD  # noqa: E402
from stufen import pruefung as P  # noqa: E402
from stufen import schema as S  # noqa: E402
from stufen import stufen as ST  # noqa: E402

SF_CODE = {"locker_neu": "LOOSE_NEW_SNOW", "locker_kantig": "LOOSE_FACETS", "feucht": "MOIST",
           "tragfaehig": "HARD", "bruechig": "BREAKABLE"}


def fake_rows(n=3000, signal=True, seed=0, seasons=(2024, 2025), quelle="sf"):
    """Zeilen wie aus kombi.py run. Mit `signal` hängt die Klasse an den Merkmalen, sonst Zufall."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        s = int(rng.choice(seasons))
        d = date(s, 11, 1) + timedelta(days=int(rng.integers(0, 180)))
        new24, lwc, crust, soft = rng.gamma(1, 8), rng.gamma(1, 1), rng.gamma(1, 2), rng.gamma(1, 10)
        facet = rng.random()
        if signal:
            g = ("locker_neu" if new24 > 12 else "feucht" if lwc > 1.5 else "bruechig" if crust < 3 and soft > 12
                 else "locker_kantig" if facet > 0.7 else "tragfaehig")
            if rng.random() < 0.2:
                g = str(rng.choice(S.LERN))
        else:
            g = str(rng.choice(S.LERN))
        r = {"season": s, "date": d.isoformat(), "hour": int(rng.integers(8, 16)), "month": d.month,
             "side": str(rng.choice(["north", "south", "flat"])), "loc": f"L{rng.integers(0, 400)}",
             "region": int(rng.integers(0, 16)), "quelle": quelle, "w": 1.0, "holdout": False,
             "terrain": {"elev": float(rng.uniform(1200, 3000)), "slope": float(rng.uniform(0, 40)),
                         "aspect": float(rng.uniform(0, 360)), "svf": 0.9, "tpi_s": 0.0, "tpi_l": 0.0, "rough": 0.1},
             "va": {"total_hs_cm": float(rng.uniform(20, 200)), "surface_lw": lwc, "crust_thick_cm": crust,
                    "powder_depth_cm": new24, "surface_density": float(rng.uniform(80, 450))},
             "state": {"new24": new24, "lwc": lwc, "crust_cm": crust, "soft_below": soft, "facet": facet,
                       "mf_cycles": float(rng.integers(0, 4)), "crust_kind": int(rng.integers(0, 4))},
             "forms": {"gully": 0.0, "ridge": 0.0, "rough": 0.1},
             "ski6": None, "rules": str(rng.choice(M.SNOWCLASS)), "comb": str(rng.choice(M.SNOWCLASS))}
        if quelle == "sf":
            r["obs"] = SF_CODE[g]
        else:
            r["grob"], r["grob_menge"] = g, [g]
        rows.append(r)
    return rows


def test_quellen_labels():
    assert S.grob_aus("sf", "BREAKABLE") == ("bruechig", ("bruechig",))
    assert S.grob_aus("sf", "UNEVEN") == (None, None)
    assert S.grob_aus("app_zone", "suncrust") == (None, ("tragfaehig", "bruechig"))
    assert S.grob_aus("app_typ", "firn") == ("feucht", ("feucht",))
    for f in S.FEIN:                                   # jede Feinklasse liegt in ihrer Grobklasse
        assert f in S.GROB_ZU_FEIN[S.FEIN_ZU_GROB[f]]


def L(bottom, top, form, hardness, crust=False, wet=1):
    return {"bottom": bottom, "top": top, "form": form, "hardness": hardness, "crust": crust, "wet": wet}


def test_profil_tragfaehig_bruechig():
    breakable = [L(0, 80, "RG", 2), L(80, 82, "MF", 4, crust=True)]   # 2 cm Kruste auf 80 cm weich
    carrying = [L(0, 80, "RG", 4), L(80, 90, "MF", 4, crust=True)]    # 10 cm Kruste auf hart
    powder = [L(0, 80, "RG", 3), L(80, 100, "PP", 1)]
    facets = [L(0, 80, "RG", 3), L(80, 90, "FC", 2)]
    wet = [L(0, 80, "RG", 3), L(80, 90, "MF", 2, wet=3)]
    assert S.profil_grob(breakable, 82)[0] == "bruechig"
    assert S.profil_grob(carrying, 90)[0] == "tragfaehig"
    assert S.profil_grob(powder, 100)[0] == "locker_neu"
    assert S.profil_grob(facets, 90)[0] == "locker_kantig"
    assert S.profil_grob(wet, 90)[0] == "feucht"
    assert S.profil_grob([], 1)[0] == "kein_schnee"


def test_stufe1_und_3():
    assert ST.stufe1({"va.total_hs_cm": 2.0}) == "kein_schnee"
    assert ST.stufe1({"va.total_hs_cm": 50.0}) is None
    assert ST.stufe1({"st.hs": 1.0}) == "kein_schnee"         # ohne SNOWPACK: eigene Physik
    assert ST.stufe1({}) is None
    assert ST.stufe3("feucht", {"st.mf_cycles": 3, "st.wet_depth": 5})[0] == "firn"
    assert ST.stufe3("feucht", {"st.mf_cycles": 0, "st.wet_depth": 30})[0] == "wet_snow"
    assert ST.stufe3("tragfaehig", {"st.crust_kind": 2})[0] == "hard_ice"
    assert ST.stufe3("tragfaehig", {"va.wind_scour": 0.8})[0] == "wind_pressed"
    assert ST.stufe3("tragfaehig", {})[0] == "compact"
    for g in S.GROB:                                          # Stufe 3 bleibt in der Grobklasse
        assert ST.stufe3(g, {})[0] in S.GROB_ZU_FEIN[g]


def _lift(rows):
    from stufen import quellen as Q
    return [Q.aus_kombi(r, r.get("region")) for r in rows]


def test_signal_wird_gelernt_zufall_nicht():
    good = _lift(fake_rows(2500, signal=True))
    rnd = _lift(fake_rows(2500, signal=False, seed=1))
    tr, te = good[:1800], good[1800:]
    p = [x["grob"] for x in MD.vorhersage(MD.trainiere(tr), te, tor=False)]
    assert P.scores([r["grob"] for r in te], p)["_j"] > 0.4
    tr, te = rnd[:1800], rnd[1800:]
    p = [x["grob"] for x in MD.vorhersage(MD.trainiere(tr), te, tor=False)]
    assert abs(P.scores([r["grob"] for r in te], p)["_j"]) < 0.1


def test_aufteilungen_ueberlappen_nicht():
    rows = _lift(fake_rows(2000))
    for name, folds in P.aufteilungen(rows).items():
        for _, tr, te in folds:
            assert not ({id(r) for r in tr} & {id(r) for r in te}), name
            if name == "ort_zeit":
                assert not ({r["region"] for r in tr} & {r["region"] for r in te})
            if name == "winter":
                assert not ({r["season"] for r in tr} & {r["season"] for r in te})


def test_holdout_und_mengen_nie_im_training():
    rows = _lift(fake_rows(300))
    rows[0]["holdout"] = True
    rows[1]["grob"], rows[1]["grob_menge"] = None, ["tragfaehig", "bruechig"]
    assert not MD.trainierbar(rows[0]) and not MD.trainierbar(rows[1])


def test_pruefen_tore_und_speicher(tmp_path):
    rows = fake_rows(3000)
    a = tmp_path / "rows_2024_3.jsonl"                    # alter kombi-Lauf, Region aus dem Dateinamen
    a.write_text("".join(json.dumps(r) + "\n" for r in rows))
    b = tmp_path / "neu.jsonl"                            # neue Quelle (App-Typ) dazu, eine Doppelte
    app = fake_rows(400, seed=5, quelle="app_typ")
    b.write_text("".join(json.dumps(r) + "\n" for r in app + app[:1]))
    out = tmp_path / "speicher.jsonl"
    env = {**os.environ, "PROFILE_DATA_KEY": "test-schluessel"}
    cli = [sys.executable, os.path.join(ROOT, "hindcast", "stufenmodell.py")]
    r = subprocess.run(cli + ["speicher", str(a), str(b), "--out", str(out)], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    man = json.loads(r.stdout)
    assert man["zeilen"] == 3400 and man["doppelt"] == 1
    r = subprocess.run(cli + ["pruefen", "--model-dir", str(tmp_path), "--rows", str(out),
                              "--bericht", str(tmp_path / "b.md"), "--karte", str(tmp_path / "k.json"),
                              "--modell", str(tmp_path / "m.enc")], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-2000:]
    karte = json.loads((tmp_path / "k.json").read_text())
    assert karte["tore"]["daten"] is True and karte["kennzahlen"]["zeit_j"] > 0.3
    assert b"fake" not in (tmp_path / "m.enc").read_bytes()[:5]
    model = MD.lade(str(tmp_path / "m.enc"), "test-schluessel")
    with pytest.raises(ValueError):
        MD.lade(str(tmp_path / "m.enc"), "falsch")
    v = MD.vorhersage(model, _lift(rows[:5]))
    assert all(x["fein"] in S.GROB_ZU_FEIN[x["grob"]] for x in v)


def fake_raeumlich(n=6000, seed=3, versteckt=0.8, tage=15):
    """Zeilen mit Ort und Zeit; ein Anteil `versteckt` der Klasse hängt an einem lokalen Tageszustand
    (Gebiet 20 km x Tag), den die Merkmale nicht kennen -> Meldungen in der Nähe sollten helfen."""
    from stufen import quellen as Q
    rng = np.random.default_rng(seed)
    rows = fake_rows(n, signal=True, seed=seed)
    hidden = {}
    for i, r in enumerate(rows):
        d = date(r["season"], 12, 1) + timedelta(days=int(rng.integers(0, tage)))   # dicht: wenige Tage je Winter
        r["date"], r["month"] = d.isoformat(), d.month
        E, N = 2600000 + rng.uniform(0, 120000), 1150000 + rng.uniform(0, 80000)
        key = (int(E // 20000), int(N // 20000), r["date"])
        hidden.setdefault(key, str(rng.choice(S.LERN)))
        r.update({"_E": E, "_N": N, "loc": f"c{i}"})
        if rng.random() < versteckt:
            r["obs"] = SF_CODE[hidden[key]]
    # mehrere Meldungen je Gebiet und Tag
    return [Q.aus_kombi(r, r["region"]) for r in rows]


def test_auswertung_forcing(tmp_path):
    from stufen import auswertung as A
    rows = fake_raeumlich()
    A.GRID = {"D": (5.0, 20.0), "Z": (300.0,), "T": (24.0,), "s": (1.0,), "a": (1.0, 4.0)}
    A.main(rows, tmp_path)
    md = (tmp_path / "stufen_forcing.md").read_text()
    zeile = [l for l in md.splitlines() if l.startswith("| A |") or l.startswith("| B |")]
    assert len(zeile) == 2
    for l in zeile:
        cells = [c.strip().strip("*") for c in l.strip("|").split("|")]
        assert float(cells[3]) > float(cells[2])      # mit Meldungen besser als ohne
    assert (tmp_path / "abdeckung_karte.html").exists()
    assert "Je Region" in (tmp_path / "stufen_abdeckung.md").read_text()
    assert "Verwechslungen" in (tmp_path / "stufen_einsichten.md").read_text()


def test_wetternetz_lernt_aus_wetter(tmp_path, monkeypatch):
    """Künstliches Wetter, Klasse hängt am Wetter, Physik-Merkmale sind Rauschen: das Wetter-Netz muss gewinnen."""
    import base64, gzip
    from datetime import datetime
    from pyproj import Transformer
    from stufen import quellen as Q
    from stufen import wetter as W
    from stufen import wetternetz as WN
    monkeypatch.setattr(W, "BBOX", (2700000, 1160000, 2740000, 1200000))
    rng = np.random.default_rng(0)
    cache = tmp_path / "wx"
    cache.mkdir()
    t0 = datetime(2024, 9, 1)
    n_h = 24 * 240
    times = [(t0 + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(n_h)]
    for (i, j) in W.zellen():
        day = np.repeat(rng.normal(0, 6, n_h // 24), 24)
        T = day - 4 + 5 * np.sin(np.arange(n_h) / 24 * 2 * np.pi)
        sf = np.where(rng.random(n_h) < 0.03, rng.gamma(2, 1.5, n_h), 0.0) * (T < 1)
        h = {"time": times, "temperature_2m": T.tolist(), "relative_humidity_2m": [80.0] * n_h,
             "precipitation": (sf / 7).tolist(), "snowfall": sf.tolist(), "wind_speed_10m": rng.gamma(2, 2, n_h).tolist(),
             "wind_direction_10m": rng.uniform(0, 360, n_h).tolist(), "shortwave_radiation": [200.0] * n_h,
             "cloud_cover": [50.0] * n_h}
        (cache / f"2024_{i}_{j}.json").write_text(json.dumps({"elevation": 2000.0, "hourly": h}))
    tr = Transformer.from_crs(2056, 4326, always_xy=True)
    cats = "SURFACE_HOAR_LARGE|SURFACE_HOAR_SMALL|LOOSE_FACETS|LOOSE_NEW_SNOW|MOIST|HARD|BREAKABLE|UNEVEN|OTHER"
    lines = ["#" + cats]
    for _ in range(2500):
        E, N = rng.uniform(2700000, 2740000), rng.uniform(1160000, 1200000)
        lon, lat = tr.transform(E, N)
        t = t0 + timedelta(days=int(rng.integers(10, 230)), hours=int(rng.integers(8, 15)))
        lines.append(f"{t:%Y-%m-%dT%H:%M},{lat:.5f},{lon:.5f},5,,")
    monkeypatch.setenv("SF1", base64.b64encode(gzip.compress("\n".join(lines).encode())).decode())
    W.sequenzen(2024, cache, tmp_path / "seq.npz")
    d = np.load(tmp_path / "seq.npz")
    rows = []
    for k, Hh, Aa in zip(d["keys"], d["H"].astype(np.float32), d["A"]):
        season, dat, hour, side, loc = json.loads(str(k))
        sf72, tmax24 = Hh[:, 3].sum(), Hh[-24:, 0].max()
        g = "locker_neu" if sf72 > 8 else "feucht" if tmax24 > 4 else "tragfaehig" if Aa[1] > 6 else "bruechig"
        r = fake_rows(1, seed=len(rows))[0]
        r.update({"season": season, "date": dat, "hour": hour, "side": side, "loc": loc, "month": int(dat[5:7]),
                  "obs": SF_CODE[g]})
        r["terrain"]["elev"] = 2000.0
        rows.append(Q.aus_kombi(r, 0))
    rows, H, D, A = WN.lade(rows, [tmp_path / "seq.npz"])
    assert len(rows) > 1500
    md = WN.vergleich(rows, H, D, A, budget_min=20)
    (tmp_path / "wn.md").write_text(md)
    print(md)
    zeile = {l.split("|")[1].strip(): l for l in md.splitlines() if l.startswith("| ")}
    j = lambda name: float(zeile[name].split("|")[2])  # noqa: E731
    assert j("Wetter-Netz (rohe Zeitreihen)") > j("Stufenmodell (Physik)") + 0.2
    assert j("Gradient Boosting auf Wetter") > 0.4


def test_live_pruefung_und_export(tmp_path, monkeypatch):
    """Live-Modell (nur Merkmale, die die App pro Hang hat): Prüfung, Nachführung, JSON-Bäume = scikit-learn."""
    from datetime import datetime, timezone

    from pyproj import Transformer

    from stufen import auswertung as A
    from stufen import live as L
    from stufen import live_pruefung as LP
    from stufen import tss_zyklen as Z
    rows = fake_raeumlich(n=2500)
    for r in rows:
        r["ski6"], r["ski18"] = None, None
    t0 = datetime(2024, 8, 1, tzinfo=timezone.utc)
    h0 = int((t0 - Z.EPOCH).total_seconds() // 3600)
    n = 2 * 366 * 24
    tr = Transformer.from_crs(2056, 4326, always_xy=True)
    rng = np.random.default_rng(1)
    data = {}
    for k in range(6):
        lon, lat = tr.transform(2600000 + 20000 * k, 1180000)
        hh = np.arange(n)
        tss = -8 + 7 * np.sin(2 * np.pi * (hh % 24) / 24) + rng.normal(0, 1, n)
        data[f"S{k}"] = {"s": {"lat": lat, "lon": lon, "elev": 2000.0 + 100 * k, "typ": "SNOW_FLAT"},
                         "tss": tss.astype(np.float32), "ta": (tss + 2).astype(np.float32),
                         "rh": np.full(n, 80, np.float32), "vw": np.full(n, 3, np.float32),
                         "hs": np.full(n, 120, np.float32), "rswr": np.full(n, np.nan, np.float32)}
    monkeypatch.setattr(Z, "lade", lambda cache, a, b, log=print: (data, h0))
    A.GRID = {"D": (5.0, 20.0), "Z": (300.0,), "T": (24.0,), "s": (1.0,), "a": (1.0, 4.0)}
    out, mod = tmp_path / "stufen_live.md", tmp_path / "stufen_live.json.gz"
    LP.main(rows, tmp_path, out, mod)
    md = out.read_text()
    assert "Live-Merkmale + Frost-Tau-Zyklen" in md and "Nachführung" in md
    m = L.lade(mod)
    assert m["forcing"]["a"] in (1.0, 4.0) and m["n_klassen"] == 5
    assert any(n_.startswith("zy.") for n_ in m["namen"]) and not any(n_.startswith("st.") for n_ in m["namen"])
    p = L.wahrscheinlichkeiten(m, L.merkmale({"total_hs_cm": 80.0}, 2200, 30, 0, 1, 10, "north"))
    assert abs(sum(p.values()) - 1) < 1e-9


def test_live_baeume_gleich_wie_sklearn():
    """JSON-Bäume (einzeln und vektorisiert) = scikit-learn, auch mit kategorischen, unbekannten und fehlenden Werten."""
    import json as _json

    from sklearn.ensemble import HistGradientBoostingClassifier

    from stufen import live as L
    rng = np.random.default_rng(0)
    n = 3000
    X = rng.normal(size=(n, 5))
    X[:, 3] = rng.integers(0, 13, n)
    X[:, 4] = rng.integers(0, 21, n)
    X[rng.random(n) < .15, 0] = np.nan
    y = np.array(L.LERN)[(X[:, 1] > 0).astype(int) + 2 * (X[:, 3] % 3 == 0) + (X[:, 4] > 15)]
    g = HistGradientBoostingClassifier(max_iter=40, categorical_features=np.array([0, 0, 0, 1, 1], bool),
                                       random_state=0).fit(X, y)
    names = ["a", "b", "c", "kl.ski6", "kl.ski18"]
    m = _json.loads(_json.dumps(L.exportiere(g, names)))
    m["_ix"] = {k: i for i, k in enumerate(names)}
    Xt = rng.normal(size=(500, 5))
    Xt[:, 3] = rng.integers(-1, 16, 500)
    Xt[:, 4] = rng.integers(0, 25, 500)
    Xt[rng.random(500) < .2, 0] = np.nan
    P = g.predict_proba(Xt)
    Q1 = np.array([[L.wahrscheinlichkeiten(m, dict(zip(names, x)))[c] for c in g.classes_] for x in Xt])
    Q2 = L.wahrscheinlichkeiten_matrix(m, Xt)
    assert np.abs(P - Q1).max() < 1e-12 and np.abs(P - Q2).max() < 1e-12
