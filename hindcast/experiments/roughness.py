"""Rauigkeitslänge der Schneeoberfläche (turbulente Flüsse): Standard 0.003 m."""


def edits(params):
    z0 = float(params.get("z0", 0.003))
    return [("variant_a/snowpack_runner.py", "ROUGHNESS_LENGTH = 0.003", f"ROUGHNESS_LENGTH = {z0:g}")]
