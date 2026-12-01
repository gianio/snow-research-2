"""Wie ilwr_cloud, aber mit gedämpfter Wolkenwirkung (Bewölkung x 0.6).

ilwr_cloud brachte keine SNOWPACK-Abstürze mehr und bessere Härte, aber ~10 cm zu wenig
Schnee (mehr Energie -> mehr Schmelze). Hier zählt eine Bewölkung von 100 % wie 60 %."""
EDITS = [(
    "variant_a/forcing.py",
    '''    c = min(1.0, max(0.0, cc / 100.0))''',
    '''    c = 0.6 * min(1.0, max(0.0, cc / 100.0))''',
)]
