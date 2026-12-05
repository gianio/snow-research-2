"""Gemessener Antrieb wie live (variant_a/obs.py, Vorschläge 5 und 7): SwissMetNet- und IMIS-Messungen
Stunde für Stunde über den ICON-Antrieb jedes Wetterpunkts, dieselbe Interpolation wie live
(hindcast/obs_hist.py). Im Hindcast ist jede Stunde vergangen, also überall gemessen, wo eine Station
in der Nähe misst. Niederschlag bleibt ICON (CombiPrecip liegt im OGD nur 14 Tage).

params: obs_vars, z. B. "sw" (nur Kurzwelle: Test von Vorschlag 5) oder "ta,rh,vw,dw,sw" (alles wie live).
Braucht OBS_HIST_FILE (npz aus obs_hist.py prep); fehlt sie, bricht der Lauf ab."""
from pathlib import Path

FILES = [("variant_a/obs_hist.py", str(Path(__file__).resolve().parent.parent / "obs_hist.py"))]


def edits(params):
    v = str(params.get("obs_vars", "ta,rh,vw,dw,sw"))
    return [("variant_a/forcing.py",
             '''    def write(wid, h, m):
        used[wid] = m
''',
             f'''    _obs_w = {{w["id"]: w for w in wps}}

    def write(wid, h, m):
        from variant_a import obs_hist as _oh
        h = _oh.overlay(h, _obs_w[wid], "{v}")
        used[wid] = m
''')]
