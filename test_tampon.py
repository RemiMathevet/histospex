"""Cache partagé entre familles (tampon.py) : mêmes valeurs, au bit près, qu'en passes séparées, à x40, x20 et x10."""
import numpy as np

from scipy import ndimage as ndi

import dims_tuile as DT
import echelle
import tampon
import test_noyaux as TN


def image(mpp, g):
    """Noyaux ronds, fusiformes et amas, cytoplasme éosinophile ondulé, deux vides."""
    ech = 0.5 / mpp
    n = [(g.uniform(8, 104), g.uniform(8, 104), g.uniform(2, 4), g.uniform(2, 7), g.uniform(0, 3), h, h) for h in g.uniform(0.5, 1.6, 45)]
    im = TN.rendre(n).astype(float)
    yy, xx = np.indices(im.shape[:2]) * 0.5
    im[np.hypot(yy - 40, xx - 60) < 9] = im[np.hypot(yy - 90, xx - 20) < 5] = 240
    im[..., 1] -= 12 * (1 + np.sin(xx / 3 + yy / 9))
    im = np.clip(im + g.normal(0, 2, im.shape), 0, 255).astype(np.uint8)
    pas = max(1, round(1 / ech))                       # x40 : agrandie ; x10 : un pixel sur deux, mosaïque pour garder 224²
    return np.kron(im[:112, :112], np.ones((2, 2, 1), np.uint8)) if mpp < 0.5 else np.tile(im[::pas, ::pas], (pas, pas, 1))


def flous():
    """flou et log_gauss = scipy.ndimage, sur une image non carrée et sur un σ qui dépasse l'image."""
    x = np.random.default_rng(0).random((61, 100))
    for s in (4.0, 9.3, 25.0):
        assert np.abs(tampon.flou(x, s) - ndi.gaussian_filter(x, s, mode="reflect")).max() < 1e-12, s
        assert np.abs(tampon.log_gauss(x, s) - ndi.gaussian_laplace(x, s, mode="reflect")).max() < 1e-12, s


if __name__ == "__main__":
    flous()
    for mpp in (0.25, 0.5, 1.0):
        im = image(mpp, np.random.default_rng(3))
        sep = {}
        for fam in DT.FAMILLES:
            sep.update(DT.famille(fam, TN.NORM, im, mpp, TN.I0, None, 1.2))
        ens = DT.toutes(TN.NORM, im, mpp, TN.I0, 1.2)
        inv = DT.toutes(TN.NORM, im, mpp, TN.I0, 1.2, DT.FAMILLES[::-1])   # l'ordre des familles ne compte pas
        assert set(sep) == set(ens) == set(inv)
        for k, v in sep.items():
            assert np.array_equal(v, ens[k], equal_nan=True) and np.array_equal(v, inv[k], equal_nan=True), (mpp, k, v, ens[k], inv[k])
        assert np.isfinite(ens["noy_dens"]) and ens["noy_dens"] > 0
    # à l'échelle commune (echelle.Echelle), image non carrée : les lymphocytes gardent leur H brut ; H&E : pas de safran
    im, g = image(0.5, np.random.default_rng(3))[:150], np.array([1.6, 1.3, 2.0])
    ech = DT.toutes(echelle.Echelle(TN.NORM, g), im, 0.5, TN.I0, 1.2 * g[0])
    he = DT.toutes(echelle.Echelle(TN.NORM, (1.6, 1.3, 1.3)), im, 0.5, TN.I0, 1.2 * g[0])
    seul = DT.toutes(TN.NORM, im, 0.5, TN.I0, 1.2)
    assert set(ech) == set(sep) == set(he) and abs(ech["noy_lympho_dens"] - seul["noy_lympho_dens"]) <= 0.2 * seul["noy_lympho_dens"]
    assert np.isfinite(ech["polarite_S_1um"]) and np.isnan(he["polarite_S_1um"]) and np.isnan(he["energie_S_1um_p50"])
    print(f"tampon OK : {len(sep)} dimensions identiques, séparées, ensemble et en ordre inverse, à 0,25, 0,5 et 1 µm/px")
