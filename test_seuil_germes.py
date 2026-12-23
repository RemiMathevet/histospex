"""Plancher du seuil des germes (noyaux.seuil_germes, v0.6) : relatif à la lame à x20 / x40 dans les deux sens ; à x10,
abaissé seulement pour une lame deux fois plus pâle que GTEx (placenta HES) ; inchangé à x5. Usage : python test_seuil_germes.py"""
import numpy as np

import noyaux as NX


def main():
    H = np.full((60, 60), 0.10); H[:2, :2] = 0.11                  # κ (p99 − p50) ≈ 0 : le plancher décide
    t = np.ones_like(H, bool)
    s = lambda ref, mpp: NX.seuil_germes(H, t, ref, mpp)
    assert s(None, 1.0) == NX.PLANCHER
    assert s(1.20, 1.0) == NX.PLANCHER and s(0.70, 1.0) == NX.PLANCHER   # lame GTEx, même pâle : x10 inchangé
    assert abs(s(0.30, 1.0) - NX.PLANCHER * 0.30 / 1.20) < 1e-12         # placenta : abaissé en proportion
    assert abs(s(0.10, 1.0) - NX.PLANCHER * NX.REF_BORNES[0]) < 1e-12    # borne basse
    assert s(0.30, 2.0) == NX.PLANCHER                                    # x5 inchangé
    assert abs(s(2.0, 0.5) - NX.PLANCHER * 2.0 / 1.34) < 1e-12 and s(0.30, 0.5) < NX.PLANCHER   # x20 : deux sens
    print("seuil_germes OK : x10 placenta", round(s(0.30, 1.0), 3), "| x10 GTEx", s(1.2, 1.0), "| x20 sombre", round(s(2.0, 0.5), 3))


if __name__ == "__main__":
    main()
