"""Tests de la famille « marques nucléaires » : (1) variogramme sur des points — tailles ségrégées par moitiés (γ < 1),
alternées en damier (γ > 1), tirées au hasard (γ ≈ 1), support insuffisant (NaN) ; (2) famille complète sur une image
synthétique (petits noyaux à gauche, gros à droite) : γ_diam proche < 1, et invariance D4. Usage : python test_marques.py"""
import numpy as np

import marques as MQ
from test_semis import MPP, N, NORM, rendre


def points():
    g = np.random.default_rng(1)
    yy, xx = np.meshgrid(np.arange(0, 200, 10.0), np.arange(0, 200, 10.0), indexing="ij")
    c = np.c_[yy.ravel(), xx.ravel()]
    segr = np.where(c[:, 1] < 100, 1.0, 2.0)
    damier = np.where(((c[:, 0] + c[:, 1]) // 10) % 2 == 0, 1.0, 2.0)
    hasard = g.permutation(segr)
    vs, vd, vh = (MQ.variogramme(c, v) for v in (segr, damier, hasard))
    assert vs[0] < 0.2 and vs[2] < 0.5, vs
    assert vd[0] > 1.8, vd                                # plus proches voisins (10 µm) toujours différents
    assert all(0.8 < x < 1.2 for x in vh), vh
    assert all(np.isnan(MQ.variogramme(c[:10], segr[:10])))
    print("variogramme OK : ségrégé", np.round(vs, 2), "damier", np.round(vd, 2), "hasard", np.round(vh, 2))


def image():
    cen = [(y, x, r, r, 0.0) for y in np.arange(8, N * MPP - 8, 14.0) for x in np.arange(8, N * MPP - 8, 14.0)
           for r in [2.5 if x < N * MPP / 2 else 4.5]]
    img = rendre(cen, fond_H=0.1)
    f = MQ.marques(NORM, img, MPP)
    assert set(f) == set(MQ.noms())
    assert f["marque_diam_g25"] < 0.5, f                 # maille de 14 µm : plus proches voisins dans 12-25 µm
    assert np.isnan(f["marque_diam_g12"]) and np.isnan(f["marque_ar_g25"]), f   # pas de paire < 12 µm ; ar sans variance
    for k in range(4):
        for flip in (False, True):
            im = np.rot90(img[:, ::-1] if flip else img, k)
            g = MQ.marques(NORM, np.ascontiguousarray(im), MPP)
            for n in f:
                a, b = f[n], g[n]
                assert (np.isnan(a) and np.isnan(b)) or abs(a - b) <= 1e-6 + 1e-3 * abs(a), (n, k, flip, a, b)
    print("famille OK (D4) :", {k: round(v, 2) for k, v in f.items() if np.isfinite(v)})


if __name__ == "__main__":
    points()
    image()
