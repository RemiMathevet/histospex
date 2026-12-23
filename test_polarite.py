"""Tests de la famille « polarité » sur des cartes synthétiques (224 px à 1 µm/px) : points denses épars sur fond clair
(B > 0), image inversée (B exactement opposé), bruit (≈ 0), pas de tissu (NaN), invariance D4. Usage : python test_polarite.py"""
import numpy as np

import polarite as PO

N = 224


def main():
    g = np.random.default_rng(0)
    yy, xx = np.indices((N, N))
    x = np.full((N, N), 0.2)
    for cy, cx in g.uniform(5, N - 5, (80, 2)):
        x[np.hypot(yy - cy, xx - cx) < 3] = 1.0
    d = {"H": x, "E": x, "S": x, "T": np.ones((N, N))}
    f = PO.polarite(None, None, 1.0, d=d)
    assert set(f) == set(PO.noms()) and f["polarite_H_4um"] > 0.3, f
    assert np.isnan(f["polarite_H_32um"])                                              # > 1/8 du patch
    inv = PO.polarite(None, None, 1.0, d={"H": 1.2 - x, "E": 1.2 - x, "S": 1.2 - x, "T": d["T"]})    # trous clairs dans une masse
    assert all(np.isnan(f[n]) or abs(f[n] + inv[n]) < 1e-9 for n in f), inv
    for t in (np.rot90, np.transpose, np.flipud):
        ft = PO.polarite(None, None, 1.0, d={c: t(v) for c, v in d.items()})
        assert all(np.isnan(f[n]) and np.isnan(ft[n]) or abs(f[n] - ft[n]) < 1e-9 for n in f)
    b = PO.polarite(None, None, 1.0, d={"H": g.standard_normal((N, N)), "E": x, "S": x, "T": d["T"], "_safran": False})
    assert np.isnan(b["polarite_S_1um"]) and abs(b["polarite_H_1um"]) < 0.05, b
    assert all(np.isnan(v) for v in PO.polarite(None, None, 1.0, d={**d, "T": np.zeros((N, N))}).values())
    print("polarite OK :", {k: round(v, 3) for k, v in f.items() if np.isfinite(v) and k.startswith("polarite_H")})


if __name__ == "__main__":
    main()
