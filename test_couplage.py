"""Tests de la famille « couplage H–E » sur des cartes synthétiques (224 px à 1 µm/px) : noyaux H entourés d'une couronne
de cytoplasme E (exclusion au même point, pic de couplage au rayon de la couronne), H = E (couplage 1), H et E
indépendants (≈ 0), pas de tissu (NaN), et invariance D4. Usage : python test_couplage.py"""
import numpy as np

import couplage as CP

N = 224


def couronnes():
    g = np.random.default_rng(0)
    yy, xx = np.indices((N, N))
    H, E = np.zeros((N, N)), np.zeros((N, N))
    for cy, cx in g.uniform(10, N - 10, (60, 2)):
        rho = np.hypot(yy - cy, xx - cx)
        H[rho < 3] = 1.0
        E[(rho >= 5) & (rho < 9)] = 1.0
    E[H > 0] = 0.0
    return {"H": H, "E": E, "S": 1.0 - E, "T": H + E + 0.3}     # collagène partout où il n'y a pas de cytoplasme


def main():
    d = couronnes()
    f = CP.couplage(None, None, 1.0, d=d)
    assert set(f) == set(CP.noms())
    assert f["couplage_HE_1um"] < -0.2, f                       # exclusion au même point à l'échelle du noyau ; à 4 µm le
    assert f["couplage_HE_4um_r6"] > f["couplage_HE_4um"] and f["couplage_HE_decalage_um"] == 6.0, f  # noyau et sa couronne
    assert f["couplage_HE_4um_r24"] < 0.2, f                    # font un seul blob dans les deux canaux ; pic à la couronne
    assert np.isnan(f["couplage_HE_32um"]) and np.isnan(f["couplage_HE_64um"])         # > 1/8 du patch
    assert abs(f["couplage_ES_4um"] + 1) < 1e-9 and abs(f["couplage_HS_4um"] + f["couplage_HE_4um"]) < 1e-9, f
    he = CP.couplage(None, None, 1.0, d={**d, "_safran": False})                       # H&E : NaN sur S, le reste inchangé
    assert all(np.isnan(he[n]) if n.startswith(("couplage_HS", "couplage_ES")) else he[n] == f[n] or np.isnan(f[n]) for n in f), he
    for k, t in ((1, lambda x: np.rot90(x)), (2, lambda x: x.T), (3, lambda x: np.flipud(x))):
        ft = CP.couplage(None, None, 1.0, d={c: t(v) for c, v in d.items()})
        assert all(np.isnan(f[n]) and np.isnan(ft[n]) or abs(f[n] - ft[n]) < 1e-9 for n in f), k
    same = CP.couplage(None, None, 1.0, d={"H": d["H"], "E": d["H"], "S": d["S"], "T": d["T"]})
    assert abs(same["couplage_HE_4um"] - 1) < 1e-9 and same["couplage_HE_decalage_um"] == 0.0
    g = np.random.default_rng(1)
    ind = CP.couplage(None, None, 1.0, d={"H": g.random((N, N)), "E": g.random((N, N)), "S": g.random((N, N)), "T": np.ones((N, N))})
    assert abs(ind["couplage_HE_4um"]) < 0.1, ind
    assert all(np.isnan(v) for v in CP.couplage(None, None, 1.0, d={**d, "T": np.zeros((N, N))}).values())
    print("couplage OK :", {k: round(v, 3) for k, v in f.items() if np.isfinite(v)})


if __name__ == "__main__":
    main()
