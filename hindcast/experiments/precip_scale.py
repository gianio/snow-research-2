"""Niederschlag im Antrieb skalieren (Faktor precip). C zeigte: eine wärmere, realistischere
Oberfläche kostet 10-17 cm Schneehöhe -- vermutlich war zu wenig Niederschlag bisher durch die
zu kalte Oberfläche (zu wenig Setzung/Schmelze) verdeckt."""


def edits(params):
    f = float(params.get("precip", 1.0))
    return [("variant_a/forcing.py", "{max(0.0,p or 0.0):.3f}", f"{{max(0.0,(p or 0.0)*{f:.3f}):.3f}}")]
