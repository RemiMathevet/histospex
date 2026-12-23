"""Globules libres : disques et faucilles roses sur fond blanc, à 0,2 µm/px. Usage : python test_globules.py"""
import numpy as np

import globules as GL


def main():
    N, mpp = 500, 0.2
    yy, xx = np.indices((N, N)) * mpp
    im = np.full((N, N, 3), 245, np.uint8)
    for k in range(16):                                                # 12 disques de 6 µm, 4 fuseaux de 13 × 3,4 µm à deux pointes
        cy, cx = 14 + 24 * (k // 4), 14 + 24 * (k % 4)
        m = np.hypot(yy - cy, xx - cx) < 3 if k < 12 else (np.abs(yy - cy) < 1.7 * (1 - (np.abs(xx - cx) / 6.5) ** 1.3).clip(0))
        im[m] = (225, 120, 130)
    f = GL.globules(None, im, mpp)
    assert set(f) == set(GL.noms()), f
    assert abs(f["globules_dens"] * (N * mpp) ** 2 / 1e6 - 16) < 1e-6 and abs(f["globules_drepano_part"] - 0.25) < 1e-9 and f["globules_ar_p50"] < 1.1, f
    g = GL.globules(None, np.ascontiguousarray(np.rot90(im)), mpp)
    assert all(abs(f[k] - g[k]) < 0.02 for k in f if k != "globules_dens"), (f, g)
    assert all(np.isnan(v) for v in GL.globules(None, im, 0.5).values())
    print("globules OK :", {k: round(v, 3) for k, v in f.items()})


if __name__ == "__main__":
    main()
