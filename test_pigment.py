"""Pigment : noyaux avec un grain brun d'un côté, noyaux nus, stroma. Usage : python test_pigment.py"""
import numpy as np

import pigment as PG
import test_noyaux as TN


def main():
    yy, xx = np.indices((224, 224)) * 0.5
    c = [(20 + 24 * i, 20 + 24 * j) for i in range(4) for j in range(4)]
    im = TN.rendre([(y, x, 3, 3, 0, 1.0, 1.0) for y, x in c]).astype(np.uint8)
    nu = PG.pigment(TN.NORM, im, 0.5, TN.I0, None, 1.2)
    for y, x in c[:6]:                                                 # grain brun de 1,2 µm au bord de 6 noyaux sur 16
        im[np.hypot(yy - y, xx - x - 3.4) < 1.2] = (120, 75, 20)
    f = PG.pigment(TN.NORM, im, 0.5, TN.I0, None, 1.2)
    assert set(f) == set(PG.noms()) and nu["pigment_cell_part"] == 0 and np.isnan(nu["pigment_q_med"]), nu
    assert abs(f["pigment_cell_part"] - 6 / 16) < 0.05 and f["pigment_polarite_med"] > 0.7, f
    g = PG.pigment(TN.NORM, np.ascontiguousarray(np.rot90(im)), 0.5, TN.I0, None, 1.2)
    assert all(abs(f[k] - g[k]) < 1e-6 * (1 + abs(f[k])) for k in f), (f, g)
    assert all(np.isnan(v) for v in PG.pigment(TN.NORM, im, 1.0, TN.I0).values())
    print("pigment OK :", {k: round(v, 3) for k, v in f.items()})


if __name__ == "__main__":
    main()
