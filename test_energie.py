"""Tests de la famille « énergie et entropie » : vide vrai sur une plage blanche, matrice homogène sur une plage éosinophile
unie, stroma lâche texturé, flou qui fait baisser la netteté, invariance D4. Usage : python test_energie.py"""
import numpy as np
from scipy import ndimage as ndi

import chroma
import energie as EN

S = np.column_stack([[0.65, 0.70, 0.29], [0.09, 0.99, 0.11], [0.10, 0.21, 0.97]])
S /= np.linalg.norm(S, axis=0)
I0 = np.array([240., 240., 240.])
NORM = chroma.CHROMA({"I0": I0.tolist(), "stats": {"mu": [0.] * 3, "sigma": [1.] * 3}, "stain_vectors": dict(zip("HES", S.T.tolist()))})
g = np.random.default_rng(0)


def rendre(od):
    return np.clip(I0 * 10.0 ** -(od + g.normal(0, 0.003, od.shape)), 0, 255).astype(np.uint8)


def main():
    mpp = 0.5
    od = np.zeros((224, 224, 3))
    od[:, 75:150] = 0.6 * S[:, 1]                                              # bande centrale : matrice éosinophile unie
    tex = np.clip(ndi.gaussian_filter(g.normal(0, 1, (224, 224)), 1.5), 0, None)
    od[:, 150:] = (0.02 + 1.2 * tex[:, 150:, None]) * S[:, 1] + 0.1 * tex[:, 150:, None] * S[:, 0]   # droite : stroma lâche (fibres et vides)
    for cy, cx in g.integers(5, 219, (40, 2)):                                 # quelques noyaux dans la partie droite
        if cx > 155:
            od[max(cy - 3, 0):cy + 3, cx - 3:cx + 3] = 0.9 * S[:, 0]
    img = rendre(od)                                                           # gauche : blanc (vide vrai)
    f = EN.energie(NORM, img, mpp, I0=I0)
    assert set(f) == set(EN.noms())
    assert 0.2 < f["vide_vrai_part"] < 0.45, f["vide_vrai_part"]                # ≈ 1/3 de blanc
    assert 0.2 < f["matrice_homogene_part"] < 0.45, f["matrice_homogene_part"]  # ≈ 1/3 de matrice unie
    assert f["lache_texture_part"] > 0.05, f["lache_texture_part"]
    net = rendre((0.1 + 1.2 * tex[..., None]) * S[:, 1])                       # netteté : image toute en texture (la médiane ci-dessus
    dn = [EN.energie(NORM, i, mpp, I0=I0)["nettete_globale"] for i in          # tombe dans la bande unie, que le flou ne change pas)
          (net, np.clip(ndi.gaussian_filter(net.astype(float), (3, 3, 0)), 0, 255).astype(np.uint8))]
    assert dn[1] < dn[0] - 0.3, dn
    ref = f
    for k in range(4):
        for flip in (False, True):
            t = np.rot90(img, k)
            t = np.ascontiguousarray(t[:, ::-1] if flip else t)
            h = EN.energie(NORM, t, mpp, I0=I0)
            for n in ref:
                a, b = ref[n], h[n]
                assert (np.isnan(a) and np.isnan(b)) or abs(a - b) <= 1e-6 + 1e-6 * abs(a), (k, flip, n, a, b)
    if EN.njit is not None:                      # entropie compilée = scikit-image, au bit près, bords et petits disques compris
        from skimage.filters.rank import entropy
        from skimage.morphology import disk
        x = np.random.default_rng(1).uniform(0, 2.2, (60, 47))
        q = np.clip(np.floor(x / EN.C_MAX * EN.NIVEAUX), 0, EN.NIVEAUX - 1).astype(np.uint8)
        for r in (1, 4, 7, 28):
            assert np.array_equal(EN._entropie(x, r), entropy(q, disk(r))), r
    print(f"énergie OK : vide vrai {f['vide_vrai_part']:.2f}, matrice homogène {f['matrice_homogene_part']:.2f}, "
          f"lâche {f['lache_texture_part']:.2f}, netteté {dn[0]:.2f} → floue {dn[1]:.2f}, "
          f"invariance D4 exacte sur 8 transformations")


if __name__ == "__main__":
    main()
