"""Prüft Windfeld und Engine an Fällen, deren Ergebnis man kennt:  python -m pytest hindcast/wind/test_wind.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as E  # noqa: E402
import feld as F  # noqa: E402
import gelaende as G  # noqa: E402
import muster as M  # noqa: E402


def _grat(achse="ns", n=240, h=300.0, breite=300.0):
    x = (np.arange(n) - n / 2) * 50.0
    form = h * np.exp(-(x / breite) ** 2)
    return np.tile(form, (n, 1)) if achse == "ns" else np.tile(form[:, None], (1, n))


def test_grat_quer_zum_wind_ist_exponiert_laengs_nicht():
    S = F.stroemung(_grat("ns"))                               # Grat läuft Nord-Süd
    m = 120
    quer, laengs = F.exposition(S, 270.0)[m, m], F.exposition(S, 0.0)[m, m]
    assert quer > 0.3 and abs(laengs) < 0.05
    fuss = F.exposition(S, 270.0)[m, m + 12]                   # 600 m daneben: Schutz
    assert fuss < 0


def test_hoeherer_grat_mehr_exposition():
    a, b = (F.exposition(F.stroemung(_grat("ns", h=h)), 270.0)[120, 120] for h in (100.0, 300.0))
    assert abs(b / a - 3) < 0.05                               # linear


def test_achse_zwischen_den_stuetzen():
    S = np.arange(4.0)[:, None, None] * np.ones((4, 2, 2))
    assert np.allclose(F.exposition(S, 22.5), 0.5)
    assert np.allclose(F.exposition(S, 157.5), 1.5)            # zwischen 135 und 180 = 0
    assert np.allclose(F.exposition(S, np.full((2, 2), 270.0)), 2.0)
    assert np.allclose(F.exposition(S, 250.0), F.exposition(S, 70.0))


def test_transport_station_am_ort_gibt_ihren_wert():
    q = F.antrieb(np.array([[12.0, 4.0, np.nan], [20.0, 20.0, 20.0]]))
    w = F.gewichte([0.0], [0.0], [2500.0], [0.0, 80000.0], [0.0, 0.0], [2500.0, 2500.0])
    T = F.transport(q, w, [0.71, 0.71], [2500.0, 2500.0], [2500.0])
    assert abs(T[0, 0] - 343.0) < 2 and T[0, 1] < 2            # 80 km weit weg zählt fast nichts
    assert T[0, 2] == 15 ** 3                                  # nur wenn nichts Näheres misst


def test_transport_rechnet_auf_gelaende_um():
    q = F.antrieb(np.array([[15.0]]))
    w = F.gewichte([0.0], [0.0], [2500.0], [0.0], [0.0], [2500.0])
    a = F.transport(q, w, [0.0], [2500.0], [2500.0], E=0.0)[0, 0]
    b = F.transport(q, w, [0.0], [2500.0], [2500.0], E=0.71)[0, 0]
    assert abs(a - 1000) < 1e-6 and abs(b / a - np.exp(0.71)) < 1e-6
    assert abs(F.am_ort(b, 0.0) - a) < 1e-6


def test_vorhersage_nimmt_den_staerkeren_wind():
    q = F.antrieb_icon([3.0, 12.0, 4.0], [15.0, 6.0, np.nan])
    assert np.allclose(q, [1000.0, 343.0, 0.0])


def test_richtung_folgt_dem_starken_wind():
    q, dw = F.antrieb(np.array([[15.0], [6.0]])), np.array([[270.0], [90.0]])
    d, _ = F.richtung(q, dw, np.array([[1.0, 1.0]]))
    assert abs(d[0, 0] - 270.0) < 1


def _sturm(u, stunden=24, neu=20.0, ta=-6.0):
    """20 cm Neuschnee in den ersten 10 Stunden ohne Wind, dann Wind u am freien Grat."""
    n = 10 + stunden
    p = np.zeros(n)
    p[:10] = neu / 10
    q = np.zeros(n)
    q[10:] = F.antrieb(u)
    return E.reihe(p[None], np.full((1, n), ta), q[None])


def _am(r, e, lee=0.0, fang=None):
    return E.fleck(r["quelle"][0, -1], r["spur"][0, -1], e, fang, lee)


def test_kein_wind_ungestoert():
    z, ab, b = _am(_sturm(4.0), np.array([-0.3, 0.0, 0.7, 1.5]))
    assert (z == E.UNGESTOERT).all() and (ab == 0).all() and (b == 0).all()


def test_sturm_vier_zustaende():
    t = _sturm(16.0)
    z, ab, _ = _am(t, np.array([1.2, 0.71, 0.2, -0.3]), np.array([0.0, 0.0, 0.0, 0.5]))
    assert z[0] == z[1] == E.ABGETRAGEN
    assert z[2] in (E.WINDGEPRESST, E.VERBLASEN)
    assert z[3] == E.ABGELAGERT and ab[3] >= 5


def test_mehr_wind_nie_weniger_bewegt():
    a = [_am(_sturm(u), 0.3)[2] for u in (6, 8, 10, 14, 20)]
    assert all(x < y + 1e-9 for x, y in zip(a, a[1:])) and a[-1] > 0.7


def test_warmer_und_gebundener_schnee_bleibt_liegen():
    kalt, warm = _sturm(10.0, ta=-10.0), _sturm(10.0, ta=1.0)
    assert warm["frisch"][0, -1] < 0.5 * kalt["frisch"][0, -1]
    n = 34
    p, q, g = np.zeros((1, n)), np.zeros((1, n)), np.zeros((1, n), bool)
    p[0, :10], q[0, 11:], g[0, 10] = 2.0, F.antrieb(20.0), True
    assert E.reihe(p, np.full((1, n), -6.0), q, g)["frisch"][0, -1] == 0


def test_windspur_bleibt_bis_neuschnee_sie_zudeckt():
    n, m = 34, 34 + 20 * 24
    p, q, ta = np.zeros((2, m)), np.zeros((2, m)), np.full((2, m), -6.0)
    p[:, :10], q[:, 10:n] = 2.0, F.antrieb(16.0)
    p[1, n:n + 10] = 3.0                                       # zweiter Ort: danach 30 cm ohne Wind
    s = E.reihe(p, ta, q)["spur"]
    assert s[0, n - 1] > 0.9 and s[0, n + 72] > 0.5            # drei Tage später noch zu sehen
    assert s[0, -1] < 0.1                                      # nach drei Wochen nicht mehr
    assert s[1, n + 72] < 0.5 * s[0, n + 72]                   # Neuschnee deckt sie zu
    assert E.fleck(0.0, s[0, n + 72], 0.71)[0] == E.ABGETRAGEN


def test_ohne_neuschnee_nichts_zu_bewegen():
    n = 48
    t = E.reihe(np.zeros((1, n)), np.full((1, n), -8.0), np.full((1, n), 5000.0))
    assert t["frisch"].max() == 0 and _am(t, 1.0)[0] == E.UNGESTOERT


def test_masse_bleibt():
    """Lose + verfrachtet = gefallen, wenn nichts altert."""
    v = E.Vorrat.leer(())
    alt, E.TAU_LOSE_H = E.TAU_LOSE_H, 1e9
    try:
        weg = 0.0
        for t in range(30):
            vor = float(v.lose) + (1.0 if t < 10 else 0.0)
            E.stunde(v, 1.0 if t < 10 else 0.0, -6.0, 800.0)
            weg += vor - float(v.lose)
        assert abs(float(v.lose) + weg - 10.0) < 1e-6
    finally:
        E.TAU_LOSE_H = alt


def test_kurze_formel_trifft_die_volle_rechnung():
    """Vom Grat in einem Schritt auf den Fleck gerechnet gegen Stunde für Stunde am Fleck."""
    rng = np.random.default_rng(3)
    n = 120
    u = np.clip(8 + np.cumsum(rng.normal(0, 1.2, n)), 0, 28)
    p = np.where(rng.random(n) < 0.25, rng.gamma(1.0, 1.2, n), 0.0)
    ta = -6 + 4 * np.sin(np.arange(n) / 24 * 2 * np.pi)
    q = F.antrieb(u).astype(float)
    grat = E.reihe(p[None], ta[None], q[None])
    for e in np.linspace(-0.45, 1.8, 12):
        voll = E.reihe(p[None], ta[None], q[None] * np.exp(e - F.E0))
        kurz = E.anteil_am_fleck(grat["bewegt"][0], e)
        assert np.abs(kurz - voll["bewegt"][0])[24:].mean() < 0.05
    assert np.allclose(E.anteil_am_fleck(grat["bewegt"][0], F.E0), grat["bewegt"][0], atol=1e-5)


def test_netto_kuppe_mulde_lee_luv():
    assert E.netto(-1.0) < E.netto(0.0) == 0 < E.netto(0.8)
    assert E.netto(0.0, 1.0) == E.LEE and E.netto(0.0, -1.0) == -E.LEE
    assert E.netto(0.0, 0.5) == E.LEE / 2 and E.netto(0.0, 3.0) == E.LEE            # linear, ab 30 Grad gleich
    assert E.netto(-5.0) == E.NETTO_MIN and E.netto(5.0) == E.NETTO_MAX


def test_hang_im_wind():
    assert abs(E.hang_im_wind(30.0, 90.0, 270.0) - 1) < 1e-9                       # Westwind, Hang schaut nach Osten: Lee
    assert abs(E.hang_im_wind(30.0, 270.0, 270.0) + 1) < 1e-9
    assert abs(E.hang_im_wind(30.0, 180.0, 270.0)) < 1e-9 and E.hang_im_wind(0.0, 90.0, 270.0) == 0


def test_fang_aus_exposition_faellt():
    f = M.aus_exposition(np.linspace(-0.8, 1.2, 41))
    assert (np.diff(f) <= 0).all() and abs(M.aus_exposition(0.0)) < 0.05 and M.aus_exposition(F.E0) <= -0.95


def test_steiler_leehang_bekommt_triebschnee_luv_wird_gepresst():
    quelle, spur, E0 = 28.0, 0.9, np.zeros(3)
    z, cm, _ = E.fleck(quelle, spur, E0, np.zeros(3), E.hang_im_wind(38.0, np.array([135.0, 315.0, 45.0]), 315.0))      # Nordwestwind
    assert list(z) == [E.ABGELAGERT, E.WINDGEPRESST, E.WINDGEPRESST] and abs(cm[0] - E.LEE * quelle) < 1e-6


def test_abgetragen_heisst_neuschnee_mehrheitlich_weg():
    # gleiche Kuppe, gleiche Spur am Fleck: ist am Grat nur gut die Hälfte unterwegs, fehlt am Fleck noch keine Hälfte
    z = [E.zustand(0.7, g, 10.0, -0.8)[0] for g in (0.55, 0.90)]
    assert z == [E.WINDGEPRESST, E.ABGETRAGEN]


def test_fehlender_fang_wird_ersetzt():
    a = E.fleck(20.0, 0.8, np.array([0.8, -0.4]))
    b = E.fleck(20.0, 0.8, np.array([0.8, -0.4]), np.array([np.nan, np.nan]))
    assert all(np.array_equal(x, y) for x, y in zip(a, b)) and list(a[0]) == [E.ABGETRAGEN, E.ABGELAGERT]


def test_formwerte_kuppe_und_mulde():
    y, x = np.mgrid[0:800, 0:800] * 10.0
    berg = 60 * np.exp(-((x - 2500) ** 2 + (y - 4000) ** 2) / 200 ** 2) - 60 * np.exp(-((x - 5500) ** 2 + (y - 4000) ** 2) / 200 ** 2)
    z = (2000 + berg).astype(np.float32)
    X = M.formwerte(z, M.wellen(M.block(z, 5), 50.0, M.BAENDER_50))
    assert len(X) == 24 and all(v.shape == (160, 160) and np.isfinite(v).all() for v in X.values())
    kuppe, mulde = (80, 50), (80, 110)
    assert X["b_200"][kuppe] > 0 > X["b_200"][mulde] and X["w300_mit"][kuppe] < -5 < 5 < X["w300_mit"][mulde]
    d = {k: np.rot90(v) for k, v in X.items()}                                     # Drehen des Geländes ändert nichts
    r_ = M.formwerte(np.rot90(z).copy(), M.wellen(M.block(np.rot90(z), 5), 50.0, M.BAENDER_50))
    assert all(np.abs(d[k] - r_[k])[20:-20, 20:-20].max() < 0.05 * max(1.0, np.abs(d[k]).max()) for k in X)


def test_karte_schreiben_und_lesen(tmp_path):
    f = np.array([[np.nan, -1.23], [0.0, 1.51]], np.float32)
    M.schreiben(f, tmp_path / "k.png")
    g = M.lesen(tmp_path / "k.png")
    assert np.isnan(g[0, 0]) and np.allclose(g[[0, 1, 1], [1, 0, 1]], [-1.2, 0.0, 1.5], atol=0.051)
    assert np.isnan(M.am_ort(g, G.X0 + 25, G.Y1 - 25)) and M.am_ort(g, G.X0 + 25, G.Y1 - 75) == 0


def test_gelaende_sx_und_neigung():
    Z = np.tile(np.arange(100) * 25.0, (100, 1)).astype(np.float32)      # steigt nach Osten, 26.6 Grad
    n, a = G.neigung(Z)
    assert abs(n[50, 50] - 26.565) < 0.01 and abs(a[50, 50] - 270) < 0.01
    assert G.sx_raster(Z, 90.0, 300)[50, 50] > 20 > -20 > G.sx_raster(Z, 270.0, 300)[50, 50]


def test_karte_im_repo():
    g = M.lesen()
    m = np.isfinite(g)
    assert g.shape == (4600, 7200) and 7e6 < m.sum() < 8e6 and abs(g[m].mean()) < 0.1
    assert 0.02 < (g[m] < -0.55).mean() < 0.12 and 0.02 < (g[m] > 0.55).mean() < 0.12


if __name__ == "__main__":
    import inspect
    import tempfile
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            with tempfile.TemporaryDirectory() as o:
                f(*([Path(o)] if inspect.signature(f).parameters else []))
            print("ok", k)
