"""Wie ilwr_damped, aber mit frei wählbarer Dämpfung der Wolkenwirkung: Bewölkung x ilwr_k.
Setzt ilwr_cloud voraus (statt ilwr_damped verwenden)."""


def edits(params):
    k = float(params.get("ilwr_k", 0.6))
    return [("variant_a/forcing.py",
             '''    c = min(1.0, max(0.0, cc / 100.0))''',
             f'''    c = {k:.3f} * min(1.0, max(0.0, cc / 100.0))''')]
