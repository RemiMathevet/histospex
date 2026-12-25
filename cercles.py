"""DimDet, famille « cercles » (v0.1, recherche ; 24/12/2026 : le pavage par l'orientation) : parois couchées en rond autour
d'un point, sans loge à fermer.

pavage.py doit fermer chaque loge : une paroi lacunaire en réunit deux, et taille, allongement, contiguïté changent d'un scanner à
l'autre. Ici rien à fermer. z = champ d'orientation de T (tourbillons.champ, σ 1 µm, ρ 2 µm), nul à plus de 3 µm du tissu. Pour chaque rayon r :
    t_r(x) = −Re Σ_d z(x + d)·w_r(|d|)·e^(−2iφ(d)),   w_r = anneau gaussien de rayon r, d'écart-type 0,2 r, de somme 1 ;
    +1 = parois en cercle autour de x, 0 = sans ordre, −1 = en rayons.
Le dedans (T lissé à 0,45 r) contre l'anneau sépare les loges claires (graisse, lumières, alvéoles) des denses (fibres en coupe, acinus, nids).
Dimensions : cercle_<clair|sombre>_<r>um_moy (moyenne de max(t_r, 0)) et _p99, à au moins r du bord ; cercle_rayon_um = rayon moyen (log)
pondéré par la force des cercles, cercle_rayon_etendue = son écart-type (log). Rayon gardé si 4 px <= r <= 1/4 du patch, sinon NaN.
Rayons >= 13 µm seulement : dessous, le cercle est le bord d'un noyau, déjà mesuré par noyaux.py.
Bancs du 24/12 (7 scanners PLISM, 1 780 tuiles GTEx, donneurs exclus) : accord entre scanners 0,97 à x20 et 0,98 à x10, contre 0,75 et 0,69 pour
pavage ; à la place de pavage dans les 835 dims, 40 tissus reconnus à 0,452 contre 0,448 (x20) et 0,544 contre 0,542 (x10) : même apport, plus stable.
Invariance D4 : test_cercles.py.
"""
from functools import lru_cache

import numpy as np
from scipy import fft as sfft
from scipy import ndimage as ndi

from tampon import flou, matiere
from tourbillons import champ

RAYONS_UM = (13.0, 20.0, 30.0, 45.0)
T_TISSU = 0.08


def noms():
    return [f"cercle_{q}_{r:g}um_{m}" for r in RAYONS_UM for q in ("clair", "sombre") for m in ("moy", "p99")] + ["cercle_rayon_um", "cercle_rayon_etendue"]


@lru_cache(maxsize=64)
def _filtres(rp, h, w):
    """(R, taille de FFT, transformées du filtre de tangence et de l'anneau) pour une image h × w ; les mêmes d'une tuile à l'autre."""
    R = int(np.ceil(1.6 * rp)); dy, dx = np.mgrid[-R:R + 1, -R:R + 1]
    a = np.exp(-((np.hypot(dy, dx) - rp) / (0.2 * rp)) ** 2 / 2); a /= a.sum()
    n = tuple(sfft.next_fast_len(v + 2 * R) for v in (h, w))
    return R, n, sfft.fft2(np.conj(a * np.exp(2j * np.arctan2(dy, dx)))[::-1, ::-1], n), sfft.rfft2(a, n)


def cercles(norm, img, mpp, I0=None, d=None):
    d = norm.decompose(img, I0) if d is None else d
    f = dict.fromkeys(noms(), np.nan)
    T = np.asarray(d["T"], np.float64)
    tis = ndi.uniform_filter((matiere(d, mpp) >= T_TISSU).astype(float), int(8 / mpp) | 1) >= 0.5
    if tis.mean() < 0.05:
        return f
    z = champ(T, max(0.7, 1 / mpp), max(0.7, 2 / mpp), np.ones_like(tis), d)[0]
    z = np.where(ndi.binary_dilation(tis, iterations=max(1, int(3 / mpp))), z, 0)
    L = []
    for r in RAYONS_UM:
        rp = r / mpp
        if rp < 4 or rp > min(T.shape) / 4:
            continue
        h, w = T.shape; R, n, Kt, Ka = _filtres(rp, h, w)
        t = -sfft.ifft2(sfft.fft2(z, n) * Kt)[R:R + h, R:R + w].real
        # T bordé en miroir : le repliement circulaire de la FFT ne touche que la bordure, pas la zone lue
        dedans = flou(T, 0.45 * rp) - sfft.irfft2(sfft.rfft2(np.pad(T, R, mode="reflect"), n) * Ka, n)[2 * R:2 * R + h, 2 * R:2 * R + w]
        b = slice(int(rp), -int(rp)); L.append((r, np.maximum(t, 0).mean()))
        for q, g in (("clair", dedans[b, b] < 0), ("sombre", dedans[b, b] > 0)):
            v = np.where(g, np.maximum(t[b, b], 0), 0)
            f[f"cercle_{q}_{r:g}um_moy"], f[f"cercle_{q}_{r:g}um_p99"] = float(v.mean()), float(np.percentile(v, 99))
    if len(L) > 2 and sum(m for _, m in L) > 0:
        lr, m = np.log([r for r, _ in L]), np.array([m for _, m in L])
        mu = (m * lr).sum() / m.sum()
        f["cercle_rayon_um"], f["cercle_rayon_etendue"] = float(np.exp(mu)), float(np.sqrt((m * (lr - mu) ** 2).sum() / m.sum()))
    return f
