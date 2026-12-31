"""Prüft die Strahlungsrechnung an bekannten Werten:  python -m pytest hindcast/strahlung/test_strahlung.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strahlung as R  # noqa: E402
import uebertragen as U  # noqa: E402

LAT, LON = 46.8, 9.8
TAGE = {"21. Dez.": 355, "20. März": 79, "21. Juni": 172}


def test_sonnenhoehe_mittag():
    for tag, soll in ((355, 90 - LAT - 23.44), (172, 90 - LAT + 23.44), (80, 90 - LAT)):
        h, az = R.sonne(tag, np.arange(10, 13, 1 / 60), LAT, LON)
        k = int(np.argmax(h))
        assert abs(h[k] - soll) < 0.5 and abs(az[k] - 180) < 1.5


def test_sonne_geht_im_osten_auf():
    t = np.arange(0, 24, 0.05)
    h, az = R.sonne(80, t, LAT, LON)
    auf, unter = az[np.flatnonzero(h > 0)[[0, -1]]]
    assert abs(auf - 90) < 3 and abs(unter - 270) < 3


def test_klarer_himmel_plausibel():
    """Klarer Mittag im Dezember auf 2500 m: rund 380 W/m² waagrecht, davon rund 50 diffus; oben mehr als unten."""
    h, _ = R.sonne(355, 11.35, LAT, LON)
    a, b = R.klarer_himmel(h, 2500.0, 355)
    g = a * np.sin(np.radians(h)) + b
    assert 360 < g < 410 and 900 < a < 1100 and 40 < b < 65
    a0, b0 = R.klarer_himmel(h, 500.0, 355)
    assert g > a0 * np.sin(np.radians(h)) + b0
    assert R.klarer_himmel(-1.0, 2000.0, 355) == (0, 0)


def _wand(hoehe=1000.0, n=81, res=50.0):
    """Ebene mit einer Wand im Süden, 1 km entfernt."""
    Z = np.zeros((n, n), np.float32)
    Z[n // 2 + 20:, :] = hoehe
    return Z


def test_horizont_wand_im_sueden():
    H = R.horizont(_wand(), 50.0, n_az=32, weit=2000.0)
    m = 40
    assert abs(H[16, m, m] - 45) < 1                           # 1000 m hoch, 1000 m weg
    assert H[0, m, m] == 0
    P = R.horizont_punkte(_wand(), [0.0], [0.0], -81 * 25.0, 81 * 25.0, n_az=32, weit=1900.0)
    assert abs(P[0, 16] - 45) < 1.5 and P[0, 0] == 0


def test_himmelsanteil_grenzfaelle():
    H = np.zeros((32, 1))
    assert abs(R.himmelsanteil(H, 0.0, 0.0)[0] - 1) < 1e-6
    for b in (20, 40):                                         # freier Hang: (1 + cos b) / 2
        assert abs(R.himmelsanteil(H, float(b), 180.0)[0] - (1 + np.cos(np.radians(b))) / 2) < 0.01
    assert abs(R.himmelsanteil(np.full((32, 1), 30.0), 0.0, 0.0)[0] - np.cos(np.radians(30)) ** 2) < 1e-6


def test_einfall():
    assert abs(R.einfall(30.0, 180.0, 60.0, 180.0) - 1) < 1e-9     # Sonne senkrecht auf den Hang
    assert R.einfall(20.0, 180.0, 38.0, 0.0) == 0                  # Nordhang im Winter: Sonne dahinter
    assert abs(R.einfall(30.0, 90.0, 0.0, 0.0) - 0.5) < 1e-9


def _stationen():
    """Zwei Stationen am selben Ort: eine frei, eine mit einer Wand von 35 Grad rundum im Süden."""
    H = np.zeros((2, 32))
    H[1, 10:23] = 35.0
    tag, std = np.full(24, 355), np.arange(24)
    lat, lon, z = np.full(2, LAT), np.full(2, LON), np.array([2000.0, 2000.0])
    k = U.himmel_stunde(tag, std, lat, lon, z, H)
    F0 = np.array([1.0, float(R.himmelsanteil(H[1][:, None], 0.0, 0.0)[0])])
    klar = k["direkt_h"] + k["diffus"] * F0[:, None] + 0.5 * (1 - F0[:, None]) * (k["direkt"] + k["diffus"])
    return tag, std, k, F0, klar


def test_schattenstation_macht_den_ort_nicht_trueb():
    tag, std, k, F0, klar = _stationen()
    c = U.klarheit(klar, k, F0)                                # klarer Tag: beide messen genau ihren klaren Himmel
    assert np.isnan(c[1]).all() and abs(np.nanmean(c[0]) - 1) < 1e-6
    ort = U.himmel_stunde(tag, std, [LAT], [LON], [2400.0])
    voll = (ort["direkt"] + ort["diffus"])[0]
    # Schattenstation 5 km, freie Station 20 km weg
    d, dz = np.array([20.0, 5.0]), np.array([400.0, 400.0])
    neu, alt = U.sonne_am_ort(klar, c, ort, d, dz), U.mische(klar, d, dz)
    assert abs(neu.sum() / voll.sum() - 1) < 0.02
    assert alt.sum() / voll.sum() < 0.4                        # so rechnet die App heute


def test_wolken_kommen_an():
    tag, std, k, F0, klar = _stationen()
    c = U.klarheit(0.4 * klar, k, F0)
    ort = U.himmel_stunde(tag, std, [LAT], [LON], [2000.0])
    neu = U.sonne_am_ort(0.4 * klar, c, ort, np.array([10.0, 5.0]), np.zeros(2))
    assert abs(neu.sum() / (ort["direkt"] + ort["diffus"]).sum() - 0.4) < 0.01


def test_ohne_messung_bleibt_luecke():
    G = np.full((2, 24), np.nan)
    tag, std, k, F0, _ = _stationen()
    ort = U.himmel_stunde(tag, std, [LAT], [LON], [2000.0])
    x = U.sonne_am_ort(G, U.klarheit(G, k, F0), ort, np.array([10.0, 5.0]), np.zeros(2))
    assert np.isnan(x[11]) and x[0] == 0


def test_hoehenfaktor():
    f = U.hoehenfaktor(np.full(3, 355), np.array([10, 11, 12]), LAT, LON, 2000.0, np.array([1000.0, 2000.0, 3000.0]))
    assert (f[0] < 1).all() and np.allclose(f[1], 1) and (f[2] > 1).all() and f.max() < 1.15


def test_suedhang_im_dezember_bekommt_ein_vielfaches_vom_nordhang():
    s, n, f = (float(U.tagesenergie(355, LAT, LON, 2400.0, b, a, himmel=(1 + np.cos(np.radians(b))) / 2)) for b, a in ((38.0, 180.0), (38.0, 0.0), (0.0, 0.0)))
    assert s > 2 * f and n < 0.45 * f


def test_mischanteil_trifft_die_energie():
    e, n = 20.0, 3.0
    for ziel in (3.0, 8.0, 20.0):
        s = U.schatten_am_fleck(ziel, e, n)
        assert abs((1 - s) * e + s * n - ziel) < 1e-6
    assert U.schatten_am_fleck(25.0, e, n) == 0


def test_truebung_stetig():
    t = np.array([float(R.truebung(d, 1800.0)) for d in range(1, 366)])
    assert np.abs(np.diff(t)).max() < 0.02 and abs(t[0] - t[-1]) < 0.02
    a = R.truebung(np.array([10, 200]), np.array([800.0, 2500.0]))
    assert np.allclose(a, [R.truebung(10, 800.0), R.truebung(200, 2500.0)])


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
