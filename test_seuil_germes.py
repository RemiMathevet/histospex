"""Plancher du seuil des germes (noyaux.seuil_germes, v0.9) : relatif au niveau de la lame, de la même façon à tous les grossissements, donc
insensible au gain de l'échelle commune. Usage : python test_seuil_germes.py"""
import numpy as np

import noyaux as NX


def main():
    H = np.full((60, 60), 0.10); H[:2, :2] = 0.11                  # κ (p99 − p50) ≈ 0 : le plancher décide
    t = np.ones_like(H, bool)
    s = lambda ref, mpp, g=1.0: NX.seuil_germes(H * g, t, ref, mpp)
    for mpp in (0.25, 0.5, 1.0, 2.0, 4.0):
        assert s(None, mpp) == s(np.nan, mpp) == NX.PLANCHER
        assert abs(s(NX.H_REF, mpp) - NX.PLANCHER) < 1e-12
        assert abs(s(0.30, mpp) - NX.PLANCHER * 0.30 / NX.H_REF) < 1e-12   # lame pâle : abaissé en proportion
        assert abs(s(0.10, mpp) - NX.PLANCHER * NX.REF_BORNES[0]) < 1e-12 and abs(s(9.0, mpp) - NX.PLANCHER * NX.REF_BORNES[1]) < 1e-12
        for g in (0.4, 1.3):                                       # échelle commune : H et ref_lame × gain -> seuil × gain, mêmes noyaux
            assert abs(s(1.34 * g, mpp, g) - g * s(1.34, mpp)) < 1e-12
    print("seuil_germes OK : même règle de x40 à x2,5, insensible au gain ; lame pâle", round(s(0.30, 1.0), 3), "| GTEx", s(1.34, 1.0))


if __name__ == "__main__":
    main()
