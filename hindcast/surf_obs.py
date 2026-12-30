#!/usr/bin/env python3
"""Beobachtete Schneeoberfläche (Nord / Süd / flach) aus den Secrets SF1..SFn lesen.

Die Daten liegen NICHT im Repo (öffentlich) und dürfen nicht öffentlich werden: nur aus Secrets, nur im
Arbeitsspeicher des Runners; Ausgaben dieses Moduls und der Auswertungen sind ausschliesslich Aggregate.
Format im Secret (gzip oder xz, dann base64, auf mehrere Secrets verteilt): Kopfzeile «#KAT1|KAT2|...», dann je Zeile
«Zeit(UTC, Minute),lat,lon,Code Nord,Code Süd,Code flach» (leer = keine Angabe).

  from surf_obs import load      # -> Liste von dict(t, lat, lon, north, south, flat)
"""
import base64, gzip, os

# Legende wie in SLF Pro, Karte «Schneeoberfläche – Beschaffenheit»
LEGENDE = {
    "SURFACE_HOAR_LARGE": "Oberflächenreif gross (> 2 mm)",
    "SURFACE_HOAR_SMALL": "Oberflächenreif klein (< 2 mm)",
    "LOOSE_FACETS": "locker (kantig aufgebaut)",
    "LOOSE_NEW_SNOW": "locker (Neuschnee)",
    "MOIST": "feucht",
    "HARD": "tragfähig",
    "BREAKABLE": "brüchig",
    "UNEVEN": "unregelmässig (Wind)",
    "OTHER": "andere",
}


def _decode(raw: str) -> bytes:
    """base64 -> Bytes, gzip oder xz (am Anfang erkannt)."""
    import lzma
    b = base64.b64decode(raw)
    return lzma.decompress(b) if b[:6] == b"\xfd7zXZ\x00" else gzip.decompress(b)


def _parse(text: str):
    lines = text.splitlines()
    cats = lines[0].lstrip("#").split("|")
    out = []
    for l in lines[1:]:
        t, la, lo, n, s, f = l.split(",")
        dec = lambda c: cats[int(c)] if c != "" else None
        out.append({"t": t, "lat": float(la), "lon": float(lo), "north": dec(n), "south": dec(s), "flat": dec(f)})
    return out


# Je Präfix eine Datei, verteilt auf <Präfix>1..<Präfix>20 (je <= 48 KB):
#   SF   Winter 2024/25 + 2025/26 (gzip)
#   SFX  Winter 2020/21 - 2023/24 + 2026/27 (xz, hindcast/sf_secrets_packen.py)
PREFIXES = ("SF", "SFX")


def obs_key(t: str, lat: float, lon: float):
    """Gleiche Meldung = gleiche Minute und gleicher Ort auf ~1 m (5 Kommastellen). Packen und Lesen gleich."""
    return (t[:16], round(float(lat), 5), round(float(lon), 5))


def load(prefixes=PREFIXES, max_parts=20):
    """Alle Beobachtungen aus allen Präfixen; doppelte (gleiche Zeit und Ort) nur einmal."""
    if isinstance(prefixes, str):
        prefixes = (prefixes,)
    out, seen, found = [], set(), False
    for pre in prefixes:
        parts = [os.environ.get(f"{pre}{i}", "").strip() for i in range(1, max_parts + 1)]
        raw = "".join(p for p in parts if p)
        if not raw:
            continue
        found = True
        try:
            text = _decode(raw).decode()
        except Exception as e:                     # noqa: BLE001
            raise SystemExit(f"Secrets {pre}1..: unvollständig oder beschädigt ({sum(1 for p in parts if p)} Teile "
                             f"gefunden, {type(e).__name__}) - fehlt ein Teil?") from None
        for r in _parse(text):
            k = obs_key(r["t"], r["lat"], r["lon"])
            if k not in seen:
                seen.add(k)
                out.append(r)
    if not found:
        raise SystemExit("Secrets SF1.. / SFX1.. fehlen")
    return out


if __name__ == "__main__":
    from collections import Counter
    d = load()
    print(f"Oberflächen-Beobachtungen: {len(d)}; Winter: "
          + ", ".join(f"{k}: {v}" for k, v in sorted(Counter((r['t'][:4] if r['t'][5:7] >= '09' else str(int(r['t'][:4]) - 1)) for r in d).items())))


ASP = {"north": (0.0, 35.0, "n"), "south": (180.0, 35.0, "s"), "flat": (None, 0.0, "f")}


def point_id(r, side):
    """Feste Kennung je Beobachtung und Exposition (gleich im Hindcast und in der Auswertung)."""
    import hashlib
    h = hashlib.sha1(f"{r['t']}|{r['lat']:.4f}|{r['lon']:.4f}".encode()).hexdigest()[:12]
    return f"sf_{h}_{ASP[side][2]}"
