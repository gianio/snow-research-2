"""Beliebige Schlüssel im Abschnitt [SnowpackAdvanced] setzen (Empfindlichkeits-Lauf, Phase 1 Schritt 3).

params["adv"] = {"THRESH_RAIN": "0.5", "WATERTRANSPORTMODEL_SNOW": "RICHARDSEQUATION", ...}"""


def edits(params):
    adv = params.get("adv") or {}
    lines = "".join(f"{k} = {v}\n" for k, v in adv.items())
    return [("variant_a/snowpack_runner.py", "[FILTERS]\nTA::filter1", f"[SNOWPACKADVANCED]\n{lines}[FILTERS]\nTA::filter1")]
