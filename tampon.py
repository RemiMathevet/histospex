"""Résultats partagés entre familles DimDet, rangés dans d (sortie de CHROMA.decompose, une par tuile) : calculés une fois,
relus ensuite. Rien n'est gardé d'une tuile à l'autre. Les tableaux rangés sont en lecture seule : une famille qui les
modifierait lève une erreur au lieu de fausser les suivantes.
flou() et log_gauss() : gaussienne et laplacien de gaussienne (bord en miroir) par transformée en cosinus au-delà de S_DCT px.
Un noyau symétrique avec ce bord y est un produit : mêmes valeurs que scipy.ndimage à 1e-15 près, temps indépendant de σ
(σ = 56 px sur 224² : 1,7 ms au lieu de 20).
Contrôle : test_tampon.py (mêmes valeurs, au bit près, qu'en passes séparées)."""
from functools import lru_cache

import numpy as np
from scipy import fft as sfft
from scipy import ndimage as ndi

S_DCT = 4.0


def _figer(r):
    for a in r if isinstance(r, (tuple, list)) else r.values() if isinstance(r, dict) else (r,):
        if isinstance(a, np.ndarray):
            a.setflags(write=False)
    return r


def garder(d, cle, calcul):
    """d[cle], calculé par calcul() à la première demande. d None : calcul simple."""
    if d is None:
        return calcul()
    if cle not in d:
        d[cle] = _figer(calcul())
    return d[cle]


def safran(d):
    """La lame porte-t-elle du safran (HES) ? Dit par echelle.Echelle ; sans elle, S est mesuré (sur une H&E, c'est un résidu)."""
    return d.get("_safran", True)


def canal(d, x):
    """Nom du canal de d dont x est le tableau même (pas une copie), sinon None."""
    return next((c for c in ("H", "E", "T", "S") if d.get(c) is x), None) if d is not None else None


@lru_cache(maxsize=256)
def _reponse(s, ordre, n):
    """Réponse en cosinus (DCT-II, n points) du noyau de scipy.ndimage.gaussian_filter1d (ordre 0 ou 2, coupé à 4 σ)."""
    r = int(4.0 * s + 0.5)
    k = np.arange(r + 1)
    w = np.exp(-0.5 * (k / s) ** 2)
    w /= w[0] + 2 * w[1:].sum()
    if ordre == 2:
        w = w * (k * k / s ** 4 - 1 / s ** 2)
    return w[0] + 2 * np.cos(np.pi * np.outer(np.arange(n), k[1:]) / n) @ w[1:]


def dct(x):
    return sfft.dctn(np.asarray(x, np.float64), type=2, norm="ortho")


def flou(x, s, X=None):
    """gaussian_filter(x, s, mode="reflect") ; X = dct(x) si elle est déjà calculée."""
    if s < S_DCT:
        return ndi.gaussian_filter(np.asarray(x, np.float64), s, mode="reflect")
    X = dct(x) if X is None else X
    return sfft.idctn(X * _reponse(s, 0, X.shape[0])[:, None] * _reponse(s, 0, X.shape[1])[None], type=2, norm="ortho")


def log_gauss(x, s, X=None):
    """gaussian_laplace(x, s, mode="reflect") ; X = dct(x) si elle est déjà calculée."""
    X = dct(x) if X is None else X
    (a0, a2), (b0, b2) = [[_reponse(s, o, n) for o in (0, 2)] for n in X.shape]
    return sfft.idctn(X * (a2[:, None] * b0[None] + a0[:, None] * b2[None]), type=2, norm="ortho")


def lisse(x, s, d=None, ordre=0):
    """Filtre gaussien (mode reflect) de x ; rangé dans d si x est un de ses canaux."""
    c = canal(d, x)
    f = lambda: (ndi.gaussian_filter(x, s, order=ordre, mode="reflect") if ordre or s < S_DCT
                 else flou(x, s, None if c is None else garder(d, ("_dct", c), lambda: dct(x))))
    return f() if c is None else garder(d, ("_lisse", c, float(s), ordre), f)
