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


BORD_NET, BRUT_VERRE, BRUT_PALE, BORD_MIN_UM2, PLAGE_MIN_UM2 = 4e-3, 0.02, 0.03, 40.0, 150.0


def matiere(d, mpp):
    """Carte où « moins de 0,08 » veut dire vide (24/12/2026 : l'énergie du blanc). Une plage pâle est un vide si son bord est net : moyenne sur
    le bord du carré du DoG 2-4 µm du blanc, 1 − T / 0,4 borné, >= BORD_NET. Bord mou ou absent (gelée de Wharton, verre plein champ) : sur l'HES, vide
    seulement si la densité optique brute, d'avant le gain de lame, est celle du verre ; sur l'H&E, vide si la plage n'a pas de bord dans l'image.
    Le reste est de la matière pâle : la carte y est relevée au-dessus du seuil. Plages de moins de PLAGE_MIN_UM2 : T inchangé (netteté mesurée au-dessus
    seulement ; plus bas, le DoG 2-4 µm efface le bord des petites lumières)."""
    return garder(d, "_matiere", lambda: _matiere(d, mpp))


def _matiere(d, mpp):
    T = np.asarray(d["T"], float)
    if mpp > 4:                                          # au-delà, 2 µm ne font plus un demi-pixel : aucun bord n'est net
        return T
    hes = safran(d) and "_brut" in d
    g = lambda a, um: ndi.gaussian_filter(a, max(0.5, um / mpp), mode="reflect")
    T2 = g(T, 2.0)
    pale = T2 < 0.08
    if hes:
        R2 = g(np.linalg.norm(np.asarray(d["_brut"]["od"], float), axis=-1), 2.0)
        pale |= R2 < BRUT_PALE
    lab, n = ndi.label(pale)
    if not n:
        return T
    blanc = np.clip(1 - T / 0.4, 0, 1)
    D, M, it = (g(blanc, 2.0) - g(blanc, 4.0)) ** 2, T.copy(), max(1, int(round(2 / mpp)))
    aire = np.bincount(lab.ravel())
    for k, sl in enumerate(ndi.find_objects(lab), 1):
        if aire[k] * mpp ** 2 < PLAGE_MIN_UM2:
            continue
        s = tuple(slice(max(0, q.start - 2 * it), q.stop + 2 * it) for q in sl)
        m = lab[s] == k
        bord = ndi.binary_dilation(m, iterations=it) & ~ndi.binary_erosion(m, iterations=it, border_value=1)
        vu = bord.sum() * mpp ** 2 >= BORD_MIN_UM2
        if (vu and D[s][bord].mean() >= BORD_NET) or (np.median(R2[s][m]) < BRUT_VERRE if hes else not vu):
            M[s][m & (T2[s] >= 0.08)] = 0.0              # verre que le gain de lame faisait passer pour du tissu
        else:
            M[s][m] = np.maximum(M[s][m], 0.1)
    return M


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
