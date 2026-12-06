"""Ohne Bodenwärmestrom (SOIL_FLUX = FALSE, GEO_HEAT wird ignoriert).

Der Bodenwärmestrom hält die Basis warm und treibt im Frühwinter den Gradienten an der
Basis (Becher, DH). Test, ob die Verwechslungen an der Basis (DH <-> MF, FC -> DH) davon
kommen."""
EDITS = [(
    "variant_a/snowpack_runner.py",
    '''SNP_SOIL = FALSE
SOIL_FLUX = TRUE
GEO_HEAT''',
    '''SNP_SOIL = FALSE
SOIL_FLUX = FALSE
GEO_HEAT''',
)]
