"""DimDet, famille « polarité des DoG » (v0.1, recherche ; 21/12/2026).

energie.py mesure D_s(c)² et perd le signe : un semis de points denses sur fond clair et un semis de trous clairs dans une
masse dense ont la même énergie. Ici :
    polarite_<c>_<s>um = (Σ_M D₊² − Σ_M D₋²) / Σ_M D²   ∈ [−1, +1],   D = G_s ∗ c − G_2s ∗ c,
+ : inclusions plus denses que leur voisinage (noyaux isolés, dépôts éosinophiles focaux, îlots denses), − : lacunes plus
pâles (vacuoles, lumières capillaires, flaques d'œdème). Figure contre fond : quand les objets deviennent jointifs, le fond
devient l'inclusion et le signe bascule. Le DoG a un profil en chapeau mexicain : un objet dense isolé laisse un anneau
négatif, |B| n'atteint pas 1 ; ≈ 0 pour une texture symétrique (bruit). Mesure d'asymétrie, pas un comptage.
Canaux H, E, T, et S en HES (22/12 : travées de collagène, + ; NaN sur une H&E) ; échelles et masque de verre comme couplage.py. Invariance D4 et B(1 − c) = −B(c) : test_polarite.py.
"""
import numpy as np

from couplage import T_VERRE, _dog
from energie import SIGMAS_UM
from tampon import safran

CANAUX = ("H", "E", "T", "S")


def noms():
    return [f"polarite_{c}_{s:g}um" for c in CANAUX for s in SIGMAS_UM]


def polarite(norm, img, mpp, I0=None, d=None):
    d = norm.decompose(img, I0) if d is None else d
    f = {n: np.nan for n in noms()}
    T = np.asarray(d["T"], np.float64)
    m, lim = T >= T_VERRE, min(T.shape) / 8
    if m.mean() < 0.05:
        return f
    for c in CANAUX:
        if c == "S" and not safran(d):
            continue
        x = np.asarray(d[c], np.float64)
        for s in SIGMAS_UM:
            if 0.7 <= s / mpp <= lim:
                D = _dog(x, s / mpp, d)[m]
                f[f"polarite_{c}_{s:g}um"] = float(np.sign(D) @ (D * D) / ((D * D).sum() + 1e-12))
    return f
