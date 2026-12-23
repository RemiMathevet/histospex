"""Raisons des NaN : sur des images synthétiques, une dimension dite « hors échelle » n'est jamais finie, et la plupart des autres
le sont ; safran sur H&E ; compartiment absent. Usage : python test_absences.py"""
import numpy as np

import absences as AB
import dims_tuile as DT
import test_noyaux as TN
import test_tampon as TT


def main():
    vu = {}
    for mpp in (0.25, 0.5, 1.0, 2.0):
        ims = [TT.image(min(mpp, 1.0), np.random.default_rng(k)) for k in (3, 4)]
        F = [DT.toutes(TN.NORM, im, mpp, TN.I0, 1.2) for im in ims]
        noms = sorted(F[0]); X = np.array([[f[n] for n in noms] for f in F])
        ok = np.array([AB.a_l_echelle(n, mpp, 224) for n in noms])
        faux = [n for n, o, x in zip(noms, ok, X.T) if not o and np.isfinite(x).any()]
        assert not faux, (mpp, faux[:8])
        R = AB.raisons(X, noms, mpp, 224); assert ((R == 0) == np.isfinite(X)).all() and (R[:, ~ok] == 1).all()
        vu[mpp] = (int(ok.sum()), int(np.isfinite(X[:, ok]).any(0).sum()))
    d = {"comp_fibreux_part": 0.01, "fibreux__E_p50": np.nan, "polarite_S_1um": np.nan, "energie_E_64um_p50": np.nan, "pavage_clair_25um_taille_cv": np.nan, "T_p50": 1.0}
    assert AB.raisons(list(d.values()), d, 0.5, 224, safran=False)[0].tolist() == [0, 3, 2, 1, 4, 0]
    print("absences OK : dims à l'échelle, dont finies sur deux images synthétiques :", vu)


if __name__ == "__main__":
    main()
