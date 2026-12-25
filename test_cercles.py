"""Tests de la famille « cercles » : anneaux de 13 µm (loge claire dedans) contre bandes droites, bandes contre leur image inversée, tissu absent, hors échelle,
invariance D4. Usage : python test_cercles.py"""
import numpy as np

import cercles as CE

N = 224


def main():
    y, x = np.mgrid[:N, :N] * 1.0; g = np.random.default_rng(0)
    A = np.full((N, N), 0.1)
    for a in range(20, N, 34):
        for b in range(20, N, 34):
            A[np.abs(np.hypot(x - a, y - b) - 13) < 1.5] = 0.6
    f = CE.cercles(None, None, 1.0, d={"T": A})
    assert set(f) == set(CE.noms()) and all(np.isfinite(v) for v in f.values()), f
    assert max((k for k in f if k.endswith("moy")), key=f.get) == "cercle_clair_13um_moy" and f["cercle_rayon_um"] < 20, f
    s = CE.cercles(None, None, 1.0, d={"T": 0.7 - A})                                  # mêmes cercles, loges denses à paroi pâle
    assert s["cercle_sombre_13um_moy"] > 3 * s["cercle_clair_13um_moy"], s
    b = CE.cercles(None, None, 1.0, d={"T": np.sin(2 * np.pi * y / 9) * 0.1 + 0.4 + g.normal(0, 0.01, A.shape)})   # bandes droites
    assert b["cercle_clair_13um_p99"] < 0.4 * f["cercle_clair_13um_p99"], (b, f)
    T = A + g.normal(0, 0.05, A.shape); r = CE.cercles(None, None, 1.0, d={"T": T})
    for t in (np.rot90, np.transpose, np.flipud):
        q = CE.cercles(None, None, 1.0, d={"T": t(T).copy()})
        assert all(abs(q[n] - r[n]) < 1e-6 for n in r), max(abs(q[n] - r[n]) for n in r)
    assert all(np.isnan(v) for v in CE.cercles(None, None, 1.0, d={"T": np.zeros((N, N))}).values())
    assert np.isnan(CE.cercles(None, None, 4.0, d={"T": T})["cercle_clair_13um_moy"])    # 3 px
    print("cercles OK :", {k: round(v, 3) for k, v in f.items() if k.endswith("moy") or "rayon" in k})


if __name__ == "__main__":
    main()
