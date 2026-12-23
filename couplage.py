"""DimDet, famille « couplage H–E des DoG signés » (v0.1, recherche ; 21/12/2026).

energie.py élève la bande de DoG D_s(c) = G_s ∗ c − G_2s ∗ c au carré et perd son signe. Ici le signe est gardé, pour voir
comment les détails de H et de E se placent les uns par rapport aux autres :
  - couplage_HE_<s>um = Σ_M D_s(H) D_s(E) / √(Σ_M D_s(H)² · Σ_M D_s(E)²) sur le tissu M (T ≥ 0,05) : +1 détails de H et de
    E au même endroit (dépôt dense dans les deux canaux, pli), −1 exclusion (noyau dans un cytoplasme éosinophile, à
    l'échelle du noyau), ≈ 0 indépendants ;
  - couplage_HE_4um_r<r> : même corrélation entre D_4(H) au point x et D_4(E) moyenné sur le cercle de rayon r autour de x
    (r = 3, 6, 12, 24 µm) : distance typique entre noyaux et cytoplasme ou matrice (couronnes cellulaires, travées) ;
  - couplage_HE_decalage_um : rayon (0 à 24 µm) où cette corrélation est maximale.
  - couplage_HS_<s>um, couplage_ES_<s>um : la même corrélation avec le safran (collagène), en HES ; NaN sur une H&E.
Échelles gardées si σ ≥ 0,7 px et ≤ 1/8 du patch (comme energie.py), rayons si ≥ 1 px et ≤ 1/8 du patch ; sinon NaN.
NaN aussi sous 5 % de tissu. Filtres gaussiens et cercles discrets symétriques : invariance D4 vérifiée par test_couplage.py.
Réserve : la décomposition CHROMA crée sa propre covariance H–E (épaisseur de coupe, plis) ; à juger au banc.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

from energie import SIGMAS_UM
from tampon import lisse, safran

S_DECALAGE_UM, RAYONS_UM = 4.0, (3.0, 6.0, 12.0, 24.0)
PAIRES_S = ("HS", "ES")  # 22/12, HES seulement : noyaux contre collagène, cytoplasme contre collagène
T_VERRE = 0.05   # pas le T_VIDE = 0,15 d'energie.py d'alors (calé sur GTEx) : il classait vides des tissus
                 # très pâles ; la corrélation pondère par le détail, ce masque n'écarte que le verre


def noms():
    return ([f"couplage_HE_{s:g}um" for s in SIGMAS_UM] + [f"couplage_HE_{S_DECALAGE_UM:g}um_r{r:g}" for r in RAYONS_UM]
            + ["couplage_HE_decalage_um"] + [f"couplage_{p}_{s:g}um" for p in PAIRES_S for s in SIGMAS_UM])


def _dog(x, sp, d=None):
    return lisse(x, sp, d) - lisse(x, 2 * sp, d)


def _corr(a, b, m):
    a, b = a[m], b[m]
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-12))


def _cercle(x, rp):
    """Moyenne de x sur le cercle de rayon rp px (anneau discret de 1 px, symétrique D4)."""
    k = int(np.ceil(rp + 0.5))
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    ker = (np.abs(np.hypot(yy, xx) - rp) < 0.5).astype(float)
    return fftconvolve(np.pad(x, k, mode="reflect"), ker / ker.sum(), mode="valid")


def couplage(norm, img, mpp, I0=None, d=None):
    d = norm.decompose(img, I0) if d is None else d
    H, E, T = (np.asarray(d[c], np.float64) for c in "HET")
    f = {n: np.nan for n in noms()}
    m, lim = T >= T_VERRE, min(T.shape) / 8
    if m.mean() < 0.05:
        return f
    for s in SIGMAS_UM:
        if 0.7 <= s / mpp <= lim:
            f[f"couplage_HE_{s:g}um"] = _corr(_dog(H, s / mpp, d), _dog(E, s / mpp, d), m)
            for p in PAIRES_S if safran(d) else ():
                f[f"couplage_{p}_{s:g}um"] = _corr(*(_dog(np.asarray(d[c], np.float64), s / mpp, d) for c in p), m)
    sp = S_DECALAGE_UM / mpp
    if 0.7 <= sp <= lim:
        dH, dE = _dog(H, sp, d), _dog(E, sp, d)
        courbe = {0.0: f[f"couplage_HE_{S_DECALAGE_UM:g}um"]}
        for r in RAYONS_UM:
            if 1 <= r / mpp <= lim:
                courbe[r] = f[f"couplage_HE_{S_DECALAGE_UM:g}um_r{r:g}"] = _corr(dH, _cercle(dE, r / mpp), m)
        f["couplage_HE_decalage_um"] = max(courbe, key=courbe.get)
    return f
