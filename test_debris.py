"""Tests « débris nucléaires » : stroma pâle semé de grains de 1 µm (et de quelques noyaux) contre le même stroma sans
grains ; grains groupés contre dispersés ; part d'hématies ; invariance D4. Usage : python test_debris.py"""
import numpy as np

import chroma
import debris as DB

S = np.column_stack([[0.65, 0.70, 0.29], [0.09, 0.99, 0.11], [0.10, 0.21, 0.97]])
S /= np.linalg.norm(S, axis=0)
I0 = np.array([240., 240., 240.])
NORM = chroma.CHROMA({"I0": I0.tolist(), "stats": {"mu": [0.] * 3, "sigma": [1.] * 3}, "stain_vectors": dict(zip("HES", S.T.tolist()))})
N, MPP = 400, 0.25                                     # 100 µm à x40
YY, XX = np.indices((N, N)) * MPP


def champ(grains=(), hematies=0, g=None, petit=None):
    od = np.zeros((N, N, 3)) + 0.3 * S[:, 1] + 0.05 * S[:, 0]
    for cy, cx in [(20, 20), (20, 80), (80, 20), (80, 80), (50, 50)] + ([petit] if petit else []):   # noyaux (exclus)
        od[(YY - cy) ** 2 + (XX - cx) ** 2 < (2.56 if (cy, cx) == petit else 9)] = 0.9 * S[:, 0]
    for cy, cx in grains:                                                         # grains de ~1 µm de diamètre
        od[(YY - cy) ** 2 + (XX - cx) ** 2 < 0.36] = 0.8 * S[:, 0]
    img = np.clip(I0 * 10.0 ** -(od + g.normal(0, 0.005, od.shape)), 0, 255).astype(np.uint8)
    for k in range(hematies):
        cy, cx = g.uniform(10, 90, 2)
        img[(YY - cy) ** 2 + (XX - cx) ** 2 < 9] = (200, 70, 70)
    return img


def main():
    g = np.random.default_rng(0)
    loin = lambda q: min(np.hypot(q[0] - a, q[1] - b) for a, b in [(20, 20), (20, 80), (80, 20), (80, 80), (50, 50)]) > 6
    disp = [q for q in g.uniform(5, 95, (80, 2)) if loin(q)][:40]
    grp = []
    for cy, cx in [(35, 65), (65, 35), (35, 35), (65, 65)]:
        grp += [(cy + g.normal(0, 1.5), cx + g.normal(0, 1.5)) for _ in range(10)]
    f0, fd, fg = (DB.debris(NORM, champ(x, g=g), MPP, I0=I0) for x in ((), disp, grp))
    assert set(fd) == set(DB.noms())
    assert fd["debris_taches_dens"] > 5 * max(f0["debris_taches_dens"], 0.1), (f0["debris_taches_dens"], fd["debris_taches_dens"])
    assert fd["debris_tophat_p999"] > f0["debris_tophat_p999"] + 0.1, (f0["debris_tophat_p999"], fd["debris_tophat_p999"])
    # groupes serrés (écart-type 1,5 µm) : des grains se touchent et fusionnent, d'où une part < 1
    assert fg["debris_amas"] > 0.5 > 0.3 > fd["debris_amas"], (fg["debris_amas"], fd["debris_amas"])
    fh = DB.debris(NORM, champ(disp, hematies=40, g=g), MPP, I0=I0)
    assert fh["debris_hematies_part"] > 0.05 > fd["debris_hematies_part"], (fh["debris_hematies_part"], fd["debris_hematies_part"])
    assert np.isnan(DB.debris(NORM, champ(disp, g=g)[::2, ::2], 0.5, I0=I0)["debris_taches_dens"])   # x20 : pas de taches
    c, *_ = DB.taches(NORM, champ(petit=(35.0, 65.0), g=g), MPP, I0=I0)      # v0.2 : petit noyau rond isolé (r 1,6 µm)
    assert len(c) and np.hypot(*(c * MPP - (35, 65)).T).min() < 1, c * MPP
    img = champ(grp, hematies=10, g=g)
    f = DB.debris(NORM, img, MPP, I0=I0)
    for k in range(4):
        for flip in (False, True):
            t = np.rot90(img, k)
            t = np.ascontiguousarray(t[:, ::-1] if flip else t)
            h = DB.debris(NORM, t, MPP, I0=I0)
            for n in f:
                a, b = f[n], h[n]
                assert (np.isnan(a) and np.isnan(b)) or abs(a - b) <= 1e-9 + 1e-6 * abs(a), (k, flip, n, a, b)
    print(f"debris OK : taches {f0['debris_taches_dens']:.1f} (sans grains) / {fd['debris_taches_dens']:.1f} par 1000 µm² ; "
          f"amas {fg['debris_amas']:.2f} groupés / {fd['debris_amas']:.2f} dispersés ; hématies {fh['debris_hematies_part']:.2f} ; "
          f"NaN à x20 ; invariance D4 à 1e-6 près")


if __name__ == "__main__":
    main()
