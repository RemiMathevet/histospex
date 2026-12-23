"""DimDet, famille « pavage » (v0.1, recherche ; 20/12/2026) : loges fermées par une paroi (« mosaïque, polygones,
mailles, cloisons, alvéoles »).

Dans les patchs décrits ainsi, deux polarités, plus des tapis de noyaux déjà couverts par les dimensions nucléaires.
  clair  : loges pâles, parois colorées (adipocytes, stéatose, alvéoles, cellules muqueuses) ; C = −T ;
  sombre : loges denses, cloisons pâles (fibres musculaires en coupe, acinus, travées hépatiques, nids, hématies tassées) ; C = T ;
  eosine : loges éosinophiles à paroi basophile (follicules thyroïdiens à colloïde : même T que la paroi) ; C = z(E − H).
  safran : loges cellulaires à cloisons de collagène (lobules, cordons ; 22/12, HES, NaN sur une H&E) ; C = z(H + E − S).
C en z robuste du patch (anneaux._z). Pour chaque diamètre de loge D ∈ DIAM_UM (gardé si 6 px ≤ D ≤ moitié du patch) :
  - parois = vallées fines et linéaires de C : σ²·(λ_max − 2·max(λ_min, 0)) du hessien à σ = D/25 au-dessus de TAU
    (0,25 z), composantes d'au moins D px (les noyaux, ronds ou fusiformes, ne font pas de paroi) ;
  - loges = partage des eaux de la distance aux parois (marqueurs : h-maxima, h = D/8), qui referme les parois lacunaires ;
  - loge gardée si son diamètre équivalent est dans [D/2, 2D], si une paroi passe à ≤ 2 px sur ≥ 60 % de son pourtour
    (hors bord d'image), si son intérieur (érodé de 3 px) porte ≤ 15 % de pixels de paroi et si la médiane de C à
    l'intérieur dépasse celle des parois de ≥ 1 z.
  Limite v0.1 : en polarité claire, le stroma cellulaire (fentes pâles bordées de noyaux et de fibres) donne autant
  de loges que les tissus décrits « mosaïque » (contrôle sur GTEx x10) ; la polarité sombre sépare (muscle, cœur,
  pancréas contre utérus).
  Une première version (bassins de C lissé) prenait les vallées larges (adipocytes entiers en polarité sombre) et le
  stroma cellulaire pour des loges.
Dimensions par (polarité, D) : densite (loges / mm²), part (surface des loges / patch), taille_cv (diamètres),
voisins_moy (loges gardées contiguës, à 3 px), solidite_med (aire / enveloppe convexe : polygone ≈ 0,9, festonné < 0,8),
cloison_contraste_med (médiane de C à l'intérieur − médiane sur les parois du pourtour, en z),
allongement_med (grand axe / petit axe, toutes loges gardées : coupe longitudinale contre transversale),
contiguite_med (part du pourtour qui a une autre loge à ≤ D/5 : loges jointives contre éparses).
v0.2 (20/12/2026) : polarité éosine, allongement, contiguïté. Statistiques de forme sur les loges
qui ne touchent pas le bord de l'image. Invariance D4 vérifiée par test_pavage.py.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import regionprops
from skimage.segmentation import watershed

from anneaux import _z
from rapide import h_maxima, trier_loges
from tampon import safran

POLARITES = ("clair", "sombre", "eosine", "safran")
DIAM_UM = (8.0, 25.0, 70.0)
TAU, COUV_MIN, INTERIEUR_MAX, CONTRASTE_MIN, BORD_PX = 0.25, 0.6, 0.15, 1.0, 2  # TAU bas + intérieur propre : le stroma, tapissé de vallées, est rejeté
MESURES = ("densite", "part", "taille_cv", "voisins_moy", "solidite_med", "cloison_contraste_med", "allongement_med", "contiguite_med")


def noms():
    return [f"pavage_{p}_{d:g}um_{m}" for p in POLARITES for d in DIAM_UM for m in MESURES]


def vallees(C, sp):
    """Force de vallée linéaire (paroi fine) : σ²·max(λ_max − 2·max(λ_min, 0), 0) du hessien de C à l'échelle σ.
    Une tache (noyau en polarité claire : λ_min ≈ λ_max > 0) s'annule, une ligne (λ_min ≈ 0) reste. Invariant D4."""
    g = lambda o: ndi.gaussian_filter(C, sp, order=o, mode="reflect")
    a, b, c = g((2, 0)), g((0, 2)), g((1, 1))
    r = np.sqrt(((a - b) / 2) ** 2 + c ** 2)
    lmax, lmin = (a + b) / 2 + r, (a + b) / 2 - r
    return sp ** 2 * np.maximum(lmax - 2 * np.maximum(lmin, 0), 0)


def loges(C, mpp, D):
    """-> (étiquettes des loges gardées, {étiquette: contraste}, étiquettes touchant le bord de l'image)."""
    V = vallees(C, max(0.7, D / 25 / mpp))
    paroi = V > TAU
    lab_p, n_p = ndi.label(paroi, structure=np.ones((3, 3)))
    if n_p:                                             # parois = lignes longues : segments < D px retirés (noyaux fusiformes)
        taille = np.bincount(lab_p.ravel())
        paroi = (taille >= D / mpp)[lab_p] & paroi
    dist = ndi.distance_transform_edt(~paroi)
    mk = ndi.label(h_maxima(dist, max(1.0, D / 8 / mpp)))[0]
    lab = watershed(-dist + 1e-3 * V, mk)               # V départage les ex-aequo de la distance (D4)
    proche = ndi.binary_dilation(paroi, structure=np.ones((2 * BORD_PX + 1,) * 2))
    Cf = ndi.gaussian_filter(C, 0.7, mode="reflect")
    a_min, a_max = np.pi * (D / 4 / mpp) ** 2, np.pi * (D / mpp) ** 2
    # gardée si fermée (paroi à ≤ 2 px sur ≥ 60 % du pourtour), propre (peu de parois à l'intérieur) et si la paroi est bien plus
    # « paroi » que l'intérieur (pas du bruit dans un vide)
    garde, ct, bord = trier_loges(lab, int(lab.max()), paroi, proche, Cf, a_min, a_max, COUV_MIN, INTERIEUR_MAX, CONTRASTE_MIN, BORD_PX)
    contraste = {int(k): float(ct[k]) for k in np.flatnonzero(np.isfinite(ct))}
    au_bord = {k for k in contraste if bord[k]}
    return garde, contraste, au_bord


def contiguite(lab, r, g):
    """Part du pourtour de la loge r qui a une autre loge à ≤ g px (loges jointives contre loges éparses dans du stroma)."""
    sl = tuple(slice(max(s.start - g - 1, 0), s.stop + g + 1) for s in r.slice)
    m = lab[sl] == r.label
    autres = ndi.binary_dilation((lab[sl] > 0) & ~m, structure=np.ones((2 * g + 1,) * 2))
    pourtour = m & ~ndi.binary_erosion(m)
    return float(autres[pourtour].mean())


def pavage(norm, img, mpp, I0=None, d=None):
    d = norm.decompose(img, I0) if d is None else d
    T = _z(np.asarray(d["T"], np.float64))
    EH = _z(np.asarray(d["E"], np.float64) - np.asarray(d["H"], np.float64))
    h, w = T.shape
    aire_mm2 = h * w * (mpp / 1000) ** 2
    f = {n: np.nan for n in noms()}
    cartes = [("clair", -T), ("sombre", T), ("eosine", EH)]
    if safran(d):
        cartes.append(("safran", _z(np.asarray(d["H"], np.float64) + np.asarray(d["E"], np.float64) - np.asarray(d["S"], np.float64))))
    for pol, C in cartes:
        for D in DIAM_UM:
            if not 6 <= D / mpp <= min(h, w) / 2:
                continue
            lab, contraste, au_bord = loges(C, mpp, D)
            cle = f"pavage_{pol}_{D:g}um_"
            f[cle + "densite"] = len(contraste) / aire_mm2
            f[cle + "part"] = float((lab > 0).mean())
            if contraste:
                f[cle + "cloison_contraste_med"] = float(np.median(list(contraste.values())))
            props = regionprops(lab)
            if props:                                   # bandes longitudinales : souvent au bord, donc toutes les loges comptent
                f[cle + "allongement_med"] = float(np.median([r.axis_major_length / max(r.axis_minor_length, 1.0) for r in props]))
            inter = [r for r in props if r.label not in au_bord]
            if len(inter) >= 2:
                dia = np.array([r.equivalent_diameter_area for r in inter])
                f[cle + "taille_cv"] = float(dia.std() / dia.mean())
                f[cle + "solidite_med"] = float(np.median([r.solidity for r in inter]))
                vois = []
                for r in inter:
                    sl = tuple(slice(max(s.start - 3, 0), s.stop + 3) for s in r.slice)
                    m = lab[sl] == r.label
                    anneau = ndi.binary_dilation(m, iterations=3) & ~m
                    vois.append(len(set(np.unique(lab[sl][anneau])) - {0, r.label}))
                f[cle + "voisins_moy"] = float(np.mean(vois))
                f[cle + "contiguite_med"] = float(np.median([contiguite(lab, r, max(3, round(D / 5 / mpp))) for r in inter]))
    return f
