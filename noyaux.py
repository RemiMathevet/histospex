"""DimDet, famille « noyaux » (v0.8, recherche ; 22/12/2026) : détecter les noyaux un par un, puis les caractériser.

Pourquoi un nouveau détecteur : celui de dims_determ (seuil d'Otsu sur H, composantes, sans séparation) fusionne les
amas de lymphocytes, perd les noyaux pris dans un cytoplasme basophile (acinus pancréatiques) et les noyaux vésiculeux
pâles (foie, surrénale).
Banc contre des détecteurs publics : banc_externe.py.

Détection (tous les réglages en µm, pas en pixels) :
  1. carte H de la décomposition CHROMA de la lame, lissée à 0,5 µm (au moins 0,7 px) : Hs ;
  2. laplacien de gaussienne normalisé (−σ²∇²G) sur Hs pour des rayons de noyau de 2 à 8 µm (σ = r/√2) ; réponse
     maximale sur les échelles = contraste centre-pourtour, donc relatif au fond local (un cytoplasme basophile ou un
     fond éosinophile dense relève le pourtour) ;
  3. germes = maxima locaux de la réponse au-dessus de max(PLANCHER, KAPPA × (p99 − p50 de H dans le tissu)) (plancher 0,2, κ 0,175 depuis la v0.4), dans le
     tissu, hors éosine dense (DD.masque_eosine_dense : garde « trop rouge pour être un noyau », sans lui le cytoplasme
     des myocytes donne de faux noyaux sur GTEx) : seuil relatif à la coloration (TCGA a des noyaux plus pâles que GTEx : p99 de H 0,97 contre
     1,42 ; même seuil optimal lu à 0,25 ou 0,5 µm/px, donc un effet de coloration, pas d'échelle). Un germe plus faible
     à moins de 0,9 × le rayon du plus fort est retiré (grains de chromatine d'un gros noyau) ;
  4. contour : partage des eaux de −Hs depuis les germes ; dans le bassin de chaque germe, pixels au-dessus de la
     mi-hauteur entre le pic (Hs au germe) et le fond (25e centile de Hs dans la couronne 1,5-2,5 r), à moins de 2 r,
     composante qui contient le germe, trous remplis (chromatine claire, nucléole) ;
  5. deux noyaux jointifs sans col entre eux (col ≥ 0,9 × le plus faible pic) sont fusionnés (noyau fusiforme coupé
     par le LoG isotrope). Gardé si 6 ≤ aire ≤ 400 µm².
v0.2 (allongés du muscle tronqués, pâles x40 prostate / utérus et très gros noyaux à
chromatine mottée manqués) : contour jusqu'à max(2 r, 10 µm) ; LoG et contour des rayons ≥ 4 µm sur H fermée à 1 µm
(mottes soudées), un grand germe contenant ≥ 2 petits germes forts est un amas ; pic du germe = 90e centile dans 0,5 r ;
second étage de germes (½ seuil – seuil, x20 / x40) gardés si forme de noyau et contraste ≥ 1,25 avec la couronne.
Limites connues : noyaux jointifs à moins de ~0,5 µm d'écart non séparés à x20 (fusionnés dans l'image) ; diaphonie de H
dans l'éosine très dense (muscle) : germes en trop sur les fibres à x10 ; noyaux PÂLES d'une lame pâlement colorée
(TCGA prostate : réponse 0,11-0,23 sous le plancher 0,2) manqués si l'appelant ne passe pas ref_lame (niveau nucléaire de
la LAME) ; un plancher relatif au bruit du patch fait moins bien partout ; contours
dentelés, et débordant sur un cytoplasme basophile (acinus) : mesures de forme bruitées là.
v0.5 (placenta x40 : trophoblaste et nœuds syncytiaux ratés) : germes = maxima
locaux dans l'espace-échelle (un amas ne masque plus ses petits noyaux) ; à x40, contour ∪ zone LoG > 0 à σ 0,7 µm
(point d'inflexion, indépendant de la hauteur du pic : noyaux sombres et mottés sans plateau), au-dessus de fond +
0,7 × (mi-hauteur − fond) et à ≤ 1 µm du contour à mi-hauteur. Sur une lame pâle, donner ref_lame est
indispensable.
v0.6 (21/12/2026 : noyaux pâles du trophoblaste basal, de la décidue et des membranes ratés à x10) : plancher des
germes relatif à la lame aussi à x10, pour les lames deux fois plus pâles que GTEx (placenta HES) ; GTEx inchangé.
v0.7 (21/12/2026, réglé sur un jeu interne de noyaux de placenta) : le type lymphocytaire exige un H moyen absolu (LYMPHO_H) et un
diamètre de 3 à 4,8 µm ; détection et autres dimensions inchangées.
v0.8 (22/12/2026) : dimension noy_grain_p50, hétérogénéité de la chromatine À L'INTÉRIEUR du noyau (un histiocyte a un noyau plus
gros et plus hétérogène qu'un lymphocyte). noy_chromatine_cv_p50 compte le dégradé du bord, qui pèse plus sur un petit noyau.
Deux comptes de mottes valables dès x20 et sur les petits noyaux : noy_objets_p50 (objets de H au-dessus d'un seuil, moyenne sur
14 seuils) et noy_motte_unique_part (part des noyaux à 0 ou 1 pic de H). Ils servent aux polynucléaires neutrophiles (banc PUMA, mélanome, 320 PNN, champs exclus) : objets ajoutés à taille, forme,
solidité, H et grain = +0,01 d'AUC contre lymphocytes, plasmocytes et histiocytes. La dimension la plus forte pour eux reste la
solidité (noyau échancré). Trois dimensions de plus, tout le reste inchangé.
Structurants construits par distance (symétriques par rotation de 90°) : invariance D4 attendue, test_noyaux.py.

Dimensions (préfixe noy_) ; échelle de validité :
  - toutes échelles : noy_dens (noyaux par mm² de tissu) ;
  - µm/px ≤ 1 (x10 et plus fin) : part de surface, tailles, formes, types morphologiques, orientation, contacts, N/C ;
  - µm/px ≤ 0,5 (x20, x40) : chromatine (hétérogénéité, grain intérieur, vésiculation), nucléole, halo, cytoplasme, pâles ;
  - µm/px ≤ 0,3 (x40) : mottes de chromatine et mottage. NaN sinon.
Types morphologiques (identification sans réseau, à valider) : lymphocytaire (petit, rond, plein, sombre ; prend
aussi une partie des plasmocytes),
fusiforme (rapport d'axes ≥ 2,5), grand (Ø ≥ 9 µm), vésiculeux (H du cœur < 0,85 × H de la couronne), nucléolé.
Les rapports (hyperchromasie, halo, cytoplasme E) sont relatifs au tissu du patch, pas absolus ; noy_hyperchrom_lame_p50
est relatif au niveau nucléaire de la lame (ref_lame).
Vitesse (v0.4) : LoG multi-échelle par FFT (noyaux 1D de scipy, bord en miroir : mêmes valeurs à 1e-15), seuils des
germes et médianes vectorisés, mesures par agrégats d'étiquettes : 112 → 64 ms par patch 224² sur un cœur (détection
identique ; couronnes et nucléole légèrement approchés, voir mesures). Reste : reconstruction des cœurs (≈ 10 ms),
solidité (convex_hull_image, exacte), partage des eaux.
Provenance du détecteur (v0.3) : part des noyaux repêchés par le second étage (pâles), formés de plusieurs
germes fusionnés (fusiformes), segmentés sur la carte soudée (gros, mottés) ; densité des amas reconnus ; échelle et
contraste des germes ; mottes de chromatine par 10 µm² et gain de la soudure dans le noyau (mottage).
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

import dims_determ as DD
from tampon import garder

RAYONS_UM = (2.0, 2.8, 4.0, 5.6, 8.0)
LISSE_UM, LISSE_PX, SUPPR, MI_HAUTEUR = 0.5, 0.7, 0.9, 0.5
# v0.1 : 0,25 / 0,2, réglés contre le détecteur HAPPY, qui rate les noyaux pâles : réglage trop précis (P 0,84-0,91,
# R 0,54-0,65 sur vérité terrain). v0.4 : κ × 0,7, plancher inchangé (il protège les patchs sans noyaux : × 0,7 donnait
# 5 faux noyaux sur fond texturé au lieu de 2, et ×2 de comptes à x10). Choisi sur PanNuke (F1 0,674 → 0,704), vérifié sans
# retouche sur NuInsSeg (0,678 → 0,695) et MoNuSeg (0,758 → 0,781), PQ inchangé (banc_externe.py regler)
KAPPA, PLANCHER = 0.175, 0.2
# plancher relatif au niveau nucléaire de la LAME (ref_lame = médiane, sur ses patchs, du p99 de H dans le tissu) :
# 0,2 × ref_lame / H_REF, H_REF = niveau GTEx médian À LA MÊME ÉCHELLE (le p99 baisse avec le flou : 240 lames du banc,
# x10 1,20, x20 1,34 ; x40 sans GTEx : valeur x20) ; une lame TCGA pâle (prostate : 0,39) garde ses noyaux pâles
H_REF, REF_BORNES = {1.0: 1.20, 0.5: 1.34}, (0.2, 1.5)
X10_PALE = 0.5   # x10 : plancher relatif à la lame seulement si ref_lame < X10_PALE × H_REF[1.0] (v0.6, cf. seuil_germes)
CUVETTE_UM, FUSION, TROU_MAX_UM2 = (1.5, 6.0), 0.9, 4.0
# v0.2 (allongés du muscle tronqués, pâles et très gros noyaux mottés manqués)
ALLONGE_UM = 10.0                 # contour jusqu'à max(2 r, 10 µm) du germe : noyaux de léiomyocyte de 15-25 µm
DOG_UM, DOG_FRAC, DOG_MARGE = 0.7, 0.7, 1.0   # contour ∪ (LoG > 0 à σ 0,7 µm, > fond + 0,7 (mi-hauteur − fond), ≤ 1 µm), v0.5
GRAND_R_UM, SOUDURE_UM = 4.0, 1.0  # aux rayons ≥ 4 µm, LoG et contour sur H fermée à 1 µm (mottes soudées)
PALE_FRAC, PALE_AIRE, PALE_SOL, PALE_CONTRASTE = 0.5, (15.0, 200.0), 0.85, 1.25   # germes faibles : forme de noyau
AIRE_UM2 = (6.0, 400.0)
# lymphocyte (v0.7) : petit noyau rond ET H moyen ≥ LYMPHO_H, calé sur un jeu interne de placenta HES. « hyper » (H / fond du
# patch) seul ne filtre rien sur une lame pâle (fond ≈ 0) ; H / ref_lame monte avec la cellularité de la lame.
# Sur l'échelle commune (echelle.Echelle), ce H reste celui de la lame, sans gain : m["Hbrut"] (h_brut).
LYMPHO_DIAM, LYMPHO_AR, LYMPHO_SOL, LYMPHO_HYPER, LYMPHO_H = (3.0, 4.8), 1.6, 0.88, 2.0, 0.3
FUSI_AR, GRAND_DIAM, VESIC, NUCLEOLE_Z = 2.5, 9.0, 0.85, 2.5

TOUTES = ("noy_dens",)
X10 = ("noy_part_surface", "noy_diam_p50", "noy_diam_p90", "noy_aire_cv", "noy_ar_p50", "noy_solidite_p10",
       "noy_hyperchrom_p50", "noy_anisochromie", "noy_lympho_dens", "noy_fusiforme_part", "noy_grand_part",
       "noy_orient_ordre", "noy_contact_part", "noy_nc_p50",
       # provenance du détecteur (ce que le détecteur calcule pour décider est déjà une mesure)
       "noy_fusion_part", "noy_soude_part", "noy_amas_dens", "noy_echelle_p50", "noy_reponse_rel_p50")
X20 = ("noy_chromatine_cv_p50", "noy_vesic_p50", "noy_vesic_part", "noy_nucleole_part", "noy_halo_p50", "noy_cyto_E_p50",
       "noy_pale_part", "noy_hyperchrom_lame_p50", "noy_grain_p50", "noy_objets_p50",
       "noy_motte_unique_part")
# x40 seulement (µm/px ≤ 0,3) : à x20 une motte de 1 µm fait 2 px, le classement des tissus y est du bruit (utérus, nerf
# en tête) ; à x40 : foie, prostate, testicule, ovaire en tête (banc, 20/12)
X40 = ("noy_mottes_dens_p50", "noy_mottage_p50")
# motte : maximum du LoG fin (σ 0,5 µm) de H à ≥ 1 µm du bord, ≥ 30 % du H moyen du noyau (synthétique : mottes 0,40-0,49,
# bruit d'un noyau uni ≤ 0,20)
MOTTE_UM, MOTTE_REL = 0.5, 0.3
# grain : écart-type du DoG de H (σ 0,5 et 1,2 µm) à ≥ 0,75 µm du bord (ou 45 % de la profondeur, petits noyaux), / H moyen
GRAIN_UM, GRAIN_BORD, GRAIN_PROF = (0.5, 1.2), 0.75, 0.45
# objets : composantes (≥ 0,2 µm², au moins 2 px) de H au-dessus de chaque quantile du même intérieur ; pics : maxima de H qui
# dépassent leur col de 20 % du H moyen du noyau
OBJET_Q, OBJET_UM2, PIC_REL = np.arange(0.30, 0.96, 0.05), 0.2, 0.2


def noms():
    return list(TOUTES + X10 + X20 + X40)


def _disque(r_px):
    r = max(0.5, float(r_px))
    k = int(np.ceil(r))
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    return yy ** 2 + xx ** 2 <= r * r


def lisser(H, mpp):
    """H lissée puis « trous » remplis en niveaux de gris (reconstruction par érosion depuis le bord) : le cœur pâle
    d'un noyau vésiculeux, fermé par sa membrane, monte à son niveau de débordement ; un espace ouvert sur le fond ne
    bouge pas. Sans cela, l'anneau de chromatine marginée donne 8 petits germes et le noyau est découpé (test_noyaux)."""
    from skimage.morphology import reconstruction
    Hs = ndi.gaussian_filter(H.astype(np.float64), max(LISSE_UM / mpp, LISSE_PX))
    graine = Hs.copy()
    graine[1:-1, 1:-1] = Hs.max()
    Hf = reconstruction(graine, Hs, method="erosion")
    # seules les cuvettes de la taille d'un cœur de noyau (rayon inscrit CUVETTE_UM) sont remplies : pas les
    # interstices entre noyaux jointifs (~0,8 µm), pas les lumières (> 6 µm)
    rempli = Hf - Hs > 0.05
    comp, n = ndi.label(rempli)
    if n:
        r_ins = np.asarray(ndi.maximum(ndi.distance_transform_edt(rempli), comp, np.arange(1, n + 1))) * mpp
        ok = np.r_[False, (r_ins >= CUVETTE_UM[0]) & (r_ins <= CUVETTE_UM[1])]
        Hf = np.where(ok[comp], Hf, Hs)
    else:
        Hf = Hs
    return Hf


def niveau_patch(H, tissu):
    """p99 de H dans le tissu : contribution d'un patch au niveau nucléaire de sa lame (ref_lame = médiane des patchs)."""
    return float(np.percentile(H[tissu], 99)) if tissu.sum() >= 100 else np.nan


def seuil_germes(H, tissu, ref_lame=None, mpp=0.5):
    """Seuil des germes, relatif au niveau nucléaire du patch ; le plancher (relatif à la lame si ref_lame est donné)
    garde les patchs sans noyaux du bruit."""
    if tissu.sum() < 100:
        return np.inf
    p50, p99 = np.percentile(H[tissu], [50, 99])
    pl = PLANCHER
    if ref_lame is not None and np.isfinite(ref_lame):
        if mpp <= 0.5:                                      # x20 / x40 : relatif à la lame dans les deux sens
            pl *= np.clip(ref_lame / H_REF[0.5], *REF_BORNES)
        elif mpp <= 1.0 and ref_lame < X10_PALE * H_REF[1.0]:
            # x10, lame bien plus pâle que GTEx seulement (v0.6). Sur un placenta HES pâle, le plancher absolu ne gardait que
            # les noyaux sombres. Abaissé pour toute lame sous H_REF, il créait des germes sur le muscle GTEx (cytoplasme).
            # ponytail : marche à X10_PALE, une lame vers 0,6 bascule ; une garde « éosine dense » la remplacerait.
            pl *= max(ref_lame / H_REF[1.0], REF_BORNES[0])
    return max(pl, KAPPA * (p99 - p50))


from functools import lru_cache


@lru_cache(maxsize=64)
def _tf_log(s, hp, wp):
    """Transformée 2D du noyau LoG séparable de scipy (σ px) pour une image bordée de taille (hp, wp), en cache."""
    from scipy import fft as sfft
    from scipy.ndimage._filters import _gaussian_kernel1d
    r = int(4.0 * s + 0.5)
    k0, k2 = _gaussian_kernel1d(s, 0, r)[::-1], _gaussian_kernel1d(s, 2, r)[::-1]

    def tf1(k, n, reel):
        v = np.zeros(n); v[np.arange(-r, r + 1) % n] = k
        return sfft.rfft(v) if reel else sfft.fft(v)
    return np.conj(np.outer(tf1(k2, hp, False), tf1(k0, wp, True)) + np.outer(tf1(k0, hp, False), tf1(k2, wp, True)))


def pile_log(cartes, sigmas):
    """−σ²∇²G_σ pour chaque σ (px) : liste de cartes (une par σ, chacune prise dans `cartes`). Par FFT avec les noyaux 1D
    de scipy (gaussian_laplace : rayon int(4σ + 0,5), ordre 2 sur un axe et 0 sur l'autre, somme des deux) et un bord en
    miroir de la largeur du plus grand noyau : mêmes valeurs que scipy.ndimage.gaussian_laplace à l'arrondi près
    (≈ 1e-15), 3 à 5 fois plus vite pour les grands σ (noyaux de 180 taps à x40)."""
    from scipy import fft as sfft
    R = max(int(4.0 * s + 0.5) for s in sigmas)
    h, w = cartes[0].shape
    hp, wp = sfft.next_fast_len(h + 2 * R, real=True), sfft.next_fast_len(w + 2 * R, real=True)
    F = {}
    out = []
    for C, s in zip(cartes, sigmas):
        if id(C) not in F:
            P = np.pad(np.asarray(C, np.float64), R, mode="symmetric")
            F[id(C)] = sfft.rfft2(np.pad(P, ((0, hp - P.shape[0]), (0, wp - P.shape[1]))))
        # noyau séparable : transformée 2D = produit extérieur des transformées 1D ; corrélation = noyau conjugué
        L = sfft.irfft2(F[id(C)] * _tf_log(float(s), hp, wp), s=(hp, wp))
        out.append(-s * s * L[R:R + h, R:R + w])
    return out


def centile_lignes(v, q):
    """Centile q (méthode linéaire de numpy) de chaque ligne de v en ignorant les NaN ; NaN si la ligne est vide.
    Remplace np.nanpercentile(axis=1), qui retombe sur une boucle Python ligne par ligne."""
    v = np.sort(v, axis=1)                                     # les NaN vont en fin de ligne
    n = np.isfinite(v).sum(1)
    pos = q / 100.0 * np.maximum(n - 1, 0)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, np.maximum(n - 1, 0))
    r = np.arange(len(v))
    out = v[r, lo] + (v[r, hi] - v[r, lo]) * (pos - lo)
    return np.where(n > 0, out, np.nan)


def mediane_par_etiquette(val, lab, ids):
    """Médiane (comme np.median : moyenne des deux valeurs centrales si l'effectif est pair) de val pour chaque
    étiquette de ids, sur les seuls pixels étiquetés (au lieu de ndi.median qui trie l'image entière)."""
    k = lab > 0
    v, l = val[k], lab[k]
    o = np.lexsort((v, l))
    v, l = v[o], l[o]
    debut = np.searchsorted(l, ids, "left"); fin = np.searchsorted(l, ids, "right")
    nn = fin - debut
    a = v[np.clip(debut + (nn - 1) // 2, 0, len(v) - 1)]
    b = v[np.clip(debut + nn // 2, 0, len(v) - 1)]
    return np.where(nn > 0, (a + b) / 2, np.nan)


def souder(Hs, mpp):
    """Fermeture en niveaux de gris à SOUDURE_UM : soude les mottes de chromatine d'un gros noyau (espaces < 2 µm)."""
    return ndi.grey_closing(Hs, footprint=_disque(SOUDURE_UM / mpp))


def germes(Hs, ok, mpp, seuil, Hc=None, seuil_fort=None, infos=None):
    """-> (centres (n, 2) int, rayon µm, réponse) des maxima du LoG normalisé multi-échelle de Hs, dans ok.
    Hc : carte soudée pour les rayons ≥ GRAND_R_UM. seuil_fort : un grand germe qui contient au moins 2 petits germes
    au-dessus de seuil_fort est un AMAS (lymphocytes), pas un gros noyau motté : il est retiré avant la suppression."""
    from skimage.feature import peak_local_max
    rs = [r for r in RAYONS_UM if r / np.sqrt(2) / mpp >= 0.8]
    if not rs:
        return np.zeros((0, 2), int), np.zeros(0), np.zeros(0)
    L = np.stack(pile_log([Hc if Hc is not None and r >= GRAND_R_UM else Hs for r in rs], [r / np.sqrt(2) / mpp for r in rs]))
    # maxima locaux dans l'espace-échelle (par échelle, et ≥ aux échelles voisines au même pixel), v0.5 : sur un amas
    # (nœud syncytial, noyaux vésiculeux jointifs du trophoblaste) la réponse à grande échelle couvre tout l'amas, et le
    # maximum projeté sur les échelles effaçait les maxima des petits noyaux, que la règle d'amas ne voyait donc pas
    md, P = max(1, int(round(1.5 / mpp))), []
    for s in range(len(rs)):
        p = peak_local_max(np.where(ok, L[s], 0), min_distance=md, threshold_abs=seuil, exclude_border=False)
        v, g = L[s, p[:, 0], p[:, 1]], np.ones(len(p), bool)
        if s > 0:
            g &= v >= L[s - 1, p[:, 0], p[:, 1]]
        if s < len(rs) - 1:
            g &= v >= L[s + 1, p[:, 0], p[:, 1]]
        P.append(np.c_[p[g], np.full(g.sum(), s)])
    P = np.concatenate(P)
    if len(P) == 0:
        return np.zeros((0, 2), int), np.zeros(0), np.zeros(0)
    pk, rep, ray = P[:, :2], L[P[:, 2], P[:, 0], P[:, 1]], np.array(rs)[P[:, 2]]
    o = np.lexsort((pk[:, 1], pk[:, 0], -rep))         # ordre total (ex-aequo départagés par la position)
    pk, rep, ray = pk[o], rep[o], ray[o]
    tr, garde = cKDTree(pk * mpp), np.ones(len(pk), bool)
    if seuil_fort is not None:
        petit_fort = (ray < GRAND_R_UM) & (rep >= seuil_fort)
        for i in np.flatnonzero(ray >= GRAND_R_UM):
            if sum(petit_fort[j] for j in tr.query_ball_point(pk[i] * mpp, SUPPR * ray[i])) >= 2:
                garde[i] = False
        if infos is not None:
            infos["n_amas"] = int(((ray >= GRAND_R_UM) & ~garde).sum())
    for i in range(len(pk)):
        if garde[i]:
            for j in tr.query_ball_point(pk[i] * mpp, SUPPR * ray[i]):
                if j > i and garde[j]:
                    garde[j] = False
    return pk[garde], ray[garde], rep[garde]


def segmenter(H, tissu, rouge, mpp, ref_lame=None, infos=None):
    """-> (étiquettes des noyaux (0 = fond), centres (n, 2) des germes gardés, rayons µm, bassins du partage des eaux).
    L'étiquette i + 1 correspond au germe i."""
    from skimage.measure import label
    from skimage.segmentation import watershed
    Hs = lisser(H, mpp)
    Hc = souder(Hs, mpp)
    sg = seuil_germes(H, tissu, ref_lame, mpp)
    # second étage (pâles) à x20 / x40 seulement : à 1 µm/px un noyau pâle fait 5 px, le banc x10 perd 0,03 de F1
    if infos is not None:
        infos.update(Hs=Hs, Hc=Hc, sg=sg, n_amas=0)
    c, ray, rep = germes(Hs, tissu & ~rouge, mpp, (PALE_FRAC if mpp <= 0.5 else 1.0) * sg, Hc=Hc, seuil_fort=sg,
                         infos=infos)
    n = len(c)
    if n == 0:
        z = np.zeros(H.shape, np.int32)
        if infos is not None:
            infos.update({k: np.zeros(0) for k in ("faible", "n_germes", "grand", "rep", "ray")})
        return z, c, ray, z
    mk = np.zeros(H.shape, np.int32)
    mk[c[:, 0], c[:, 1]] = np.arange(1, n + 1)
    ws = watershed(-Hs, mk)
    grand = ray >= GRAND_R_UM
    seuil, fond = np.empty(n), np.zeros(n)
    # fond = 25e centile de la couronne 1,5-2,5 r ; pic = 90e centile dans 0,5 r (pas la valeur au germe : le germe d'un
    # gros noyau motté peut tomber entre deux mottes, et la mi-hauteur passe alors sous le cytoplasme, test_gros_motte).
    # Vectorisé par rayon (5 valeurs) : décalages précalculés, pixels hors image écartés (comme la fenêtre rognée d'avant)
    for r in np.unique(ray):
        R = int(np.ceil(2.5 * r / mpp))
        dy, dx = np.mgrid[-R:R + 1, -R:R + 1]
        d = np.hypot(dy, dx).ravel() * mpp
        dy, dx = dy.ravel(), dx.ravel()
        for nom, sel, q in (("fond", (d >= 1.5 * r) & (d <= 2.5 * r), 25), ("pic", d <= max(0.5 * r, mpp), 90)):
            for g_ in (False, True):
                ii = np.flatnonzero((ray == r) & (grand == g_))
                if not len(ii):
                    continue
                C = Hc if g_ else Hs
                yy, xx = c[ii, 0, None] + dy[sel][None], c[ii, 1, None] + dx[sel][None]
                ok = (yy >= 0) & (yy < C.shape[0]) & (xx >= 0) & (xx < C.shape[1])
                v = np.where(ok, C[np.clip(yy, 0, C.shape[0] - 1), np.clip(xx, 0, C.shape[1] - 1)], np.nan)
                pv = centile_lignes(v, q)
                if nom == "fond":
                    fond_ii = np.where(np.isfinite(pv), pv, 0.0)
                    seuil[ii] = fond[ii] = fond_ii
                else:
                    seuil[ii] = seuil[ii] + MI_HAUTEUR * (pv - seuil[ii])
    yy, xx = np.indices(H.shape)
    w = ws - 1
    carte = np.where(grand[w], Hc, Hs)
    m = carte > seuil[w]
    if mpp <= 0.3:
        # v0.5 : ∪ zone où le LoG (≈ DoG) de Hs à σ 0,7 µm est positif, au-dessus de fond + 0,7 × (mi-hauteur − fond)
        # (0,3 et 0,5 : PQ plus bas). Le LoG change de signe au point d'inflexion du profil, quelle que soit la hauteur du pic : un noyau
        # sombre et motté (nœud syncytial, noyau dense) n'a pas de plateau et la mi-hauteur de sa motte la plus sombre
        # le réduisait au cœur. Ajout borné à 1 µm du contour à mi-hauteur : sinon il suit les fibres fines du stroma
        # (le LoG est positif sur toute crête). Banc externe (0,25 et 0,14 µm/px), avec les germes en espace-échelle :
        # PQ 0,415 → 0,452 / 0,337 → 0,361 / 0,387 → 0,435 (MoNuSeg, NuInsSeg, PanNuke), F1 +0,014 / +0,026 / +0,020.
        # x40 seulement : à x20 (σ = 1,4 px) des débris trop petits jusque-là passaient les 6 µm² (banc HAPPY x20 :
        # comptes ×1,43 → ×1,54, F1 0,73 → 0,71, sans la borne de 1 µm)
        D = pile_log([Hs], [DOG_UM / mpp])[0]
        proche = ndi.distance_transform_edt(~m) * mpp <= DOG_MARGE
        m |= (D > 0) & (carte > (fond + DOG_FRAC * (seuil - fond))[w]) & proche
    m &= (np.hypot(yy - c[w, 0], xx - c[w, 1]) * mpp <= np.maximum(2 * ray[w], ALLONGE_UM)) & ~rouge
    comp = label(np.where(m, ws, 0), connectivity=1)
    garde_c = comp[c[:, 0], c[:, 1]]
    lut = np.zeros(comp.max() + 1, np.int32)
    lut[garde_c[garde_c > 0]] = np.flatnonzero(garde_c > 0) + 1
    lab = lut[comp]
    lab = remplir_trous(lab.astype(np.int32), ws, mpp)
    lab, c, ray, ws, rep, n_g = fusionner(lab, Hs, c, ray, ws, rep)
    lab, c, ray, ws, idx = filtrer_pales(lab, Hs, c, ray, ws, rep < sg, mpp)
    if infos is not None:                                  # provenance, indexée par étiquette − 1
        infos.update(faible=(rep < sg)[idx], n_germes=n_g[idx], grand=ray >= GRAND_R_UM, rep=rep[idx], ray=ray)
    return lab, c, ray, ws


def filtrer_pales(lab, Hs, c, ray, ws, faible, mpp):
    """Germes faibles (entre PALE_FRAC × seuil et le seuil : noyaux pâles) gardés seulement si l'objet a une forme de
    noyau (aire, solidité) et se détache de sa couronne (H moyen dedans / médiane de H à 1-2,5 µm dehors)."""
    from skimage.measure import regionprops
    if not faible.any():
        return lab, c, ray, ws, np.arange(len(c))
    retire = np.zeros(len(c) + 1, bool)
    for r in regionprops(lab):
        if not faible[r.label - 1]:
            continue
        a = r.area * mpp * mpp
        ok = PALE_AIRE[0] <= a <= PALE_AIRE[1] and r.solidity >= PALE_SOL
        if ok:
            pad = int(np.ceil(2.5 / mpp)) + 1
            sl = tuple(slice(max(0, s.start - pad), s.stop + pad) for s in r.slice)
            o = lab[sl] == r.label
            de = ndi.distance_transform_edt(~o) * mpp
            cour = (de >= 1) & (de <= 2.5) & (lab[sl] == 0)
            ok = cour.sum() > 3 and Hs[sl][o].mean() >= PALE_CONTRASTE * np.median(Hs[sl][cour])
        retire[r.label] = not ok
    garde = np.flatnonzero(~retire[1:]) + 1
    neuf = np.zeros(len(c) + 1, np.int32)
    neuf[garde] = np.arange(1, len(garde) + 1)
    return neuf[lab], c[garde - 1], ray[garde - 1], neuf[ws], garde - 1


def remplir_trous(lab, ws, mpp):
    """Trous des masques : bordé par UNE seule étiquette (cœur pâle, nucléole d'un noyau) → rempli par cette étiquette ;
    petit (≤ TROU_MAX_UM2, interstice entre noyaux jointifs) → réparti par les bassins du partage des eaux, comme avant ;
    grand ET bordé par plusieurs noyaux (lumière entourée d'un anneau fermé de noyaux jointifs) → laissé vide. Remplie,
    une telle lumière gonflait chaque noyau de l'anneau d'un secteur (~80 µm², sous la borne de 400 : gardés) ; signalé par
    la session dimdet, 1 noyau sur 62 740 sur 900 patchs réels (test_noyaux.test_anneau_ferme)."""
    trous = ndi.binary_fill_holes(lab > 0) & (lab == 0)
    if not trous.any():
        return lab
    ct, nt = ndi.label(trous)
    petit = np.bincount(ct.ravel(), minlength=nt + 1) * mpp * mpp <= TROU_MAX_UM2
    paires = []
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):         # voisins (4-connexité) étiquetés de chaque pixel de trou
        v = np.zeros_like(lab)
        ys, yd = (slice(dy, None), slice(None, -dy)) if dy > 0 else (slice(None, dy or None), slice(-dy, None))
        xs, xd = (slice(dx, None), slice(None, -dx)) if dx > 0 else (slice(None, dx or None), slice(-dx, None))
        v[yd, xd] = lab[ys, xs]
        k = (ct > 0) & (v > 0)
        paires.append(np.stack([ct[k], v[k]], 1))
    pr = np.unique(np.concatenate(paires), axis=0)
    n_vois = np.bincount(pr[:, 0], minlength=nt + 1)
    seule = np.zeros(nt + 1, lab.dtype)
    un = n_vois[pr[:, 0]] == 1
    seule[pr[un, 0]] = pr[un, 1]
    return np.where(trous, np.where(petit[ct] & (n_vois[ct] != 1), ws, seule[ct]), lab)


def fusionner(lab, Hs, c, ray, ws, rep):
    """Noyaux jointifs sans col entre eux (col ≥ FUSION × le plus faible des deux pics) = un seul noyau : un noyau
    fusiforme donne plusieurs maxima du LoG isotrope le long de sa crête, deux lymphocytes jointifs gardent un col.
    Le germe gardé est le plus fort ; étiquettes et bassins renumérotés sur les germes gardés."""
    pic = Hs[c[:, 0], c[:, 1]]
    col = {}
    for a_, b_, h_ in ((lab[:, :-1], lab[:, 1:], np.minimum(Hs[:, :-1], Hs[:, 1:])),
                       (lab[:-1], lab[1:], np.minimum(Hs[:-1], Hs[1:]))):
        k = (a_ > 0) & (b_ > 0) & (a_ != b_)
        for i, j, h in zip(np.minimum(a_[k], b_[k]), np.maximum(a_[k], b_[k]), h_[k]):
            if h > col.get((i, j), -np.inf):
                col[(i, j)] = h
    par = np.arange(len(c) + 1)

    def racine(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for (i, j), h in sorted(col.items()):
        if h >= FUSION * min(pic[i - 1], pic[j - 1]):
            ri, rj = racine(i), racine(j)
            if ri != rj:                                   # la racine est le germe au plus haut pic
                fort, faible = (ri, rj) if (pic[ri - 1], -ri) > (pic[rj - 1], -rj) else (rj, ri)
                par[faible] = fort
    rac = np.array([racine(i) for i in range(len(c) + 1)])
    garde = np.flatnonzero(rac[1:] == np.arange(1, len(c) + 1)) + 1
    neuf = np.zeros(len(c) + 1, np.int32)
    neuf[garde] = np.arange(1, len(garde) + 1)
    m = neuf[rac]
    n_germes = np.bincount(m[1:], minlength=len(garde) + 1)[1:]   # germes fusionnés dans chaque noyau
    return m[lab], c[garde - 1], ray[garde - 1], m[ws], rep[garde - 1], n_germes


def mesures(lab, H, E, T, tissu, mpp, ws=None, infos=None):
    """Mesures par noyau (dict de tableaux, un élément par étiquette gardée, 6 ≤ aire ≤ 400 µm², ordre des étiquettes).
    Vectorisé (v0.4) : agrégats par étiquette (bincount) au lieu d'une boucle par noyau.
      - exacts (comme regionprops) : aire, axes et orientation (moments centrés, formules de scikit-image), solidité
        (convex_hull_image, seule boucle restante), H moyen, contacts, territoire ;
      - approchés : cœur / couronne / intérieur sur UNE distance au bord pour tous les noyaux (l'interface entre deux
        noyaux jointifs compte comme bord, un pixel plus tôt qu'avec le masque propre) ; halo et cytoplasme sur la distance
        au noyau le plus proche (un pixel de couronne n'est compté que pour le noyau le plus proche) ; LoG du nucléole
        calculé sur l'image entière (et non sur le cadre du noyau)."""
    from skimage.morphology import convex_hull_image, reconstruction
    a2 = mpp * mpp
    cles = ("id", "aire", "diam", "ar", "sol", "orient", "Hm", "Hcv", "vesic", "nucleole", "halo", "cytoE", "contact",
            "terr", "mottes", "mottage", "grain", "objets", "pics")
    n = int(lab.max())
    fond_H = float(np.median(H[tissu & (lab == 0)])) if (tissu & (lab == 0)).any() else np.nan
    if n == 0:
        m = {k: np.zeros(0) for k in cles}
        m["hyper"] = np.zeros(0)
        return m
    lf = lab.ravel()
    bc = lambda w=None: np.bincount(lf, weights=None if w is None else np.asarray(w, np.float64).ravel(), minlength=n + 1)
    cnt = bc().astype(np.float64)
    ids = np.flatnonzero((cnt * a2 >= AIRE_UM2[0]) & (cnt * a2 <= AIRE_UM2[1]))
    ids = ids[ids > 0]
    c_ = np.maximum(cnt, 1)
    out = {"id": ids.astype(float), "aire": cnt[ids] * a2}
    out["diam"] = 2 * np.sqrt(out["aire"] / np.pi)
    # moments centrés d'ordre 2 (lignes r, colonnes c) ; tenseur d'inertie de scikit-image [[var_c, -cov], [-cov, var_r]]
    # numérateurs ENTIERS (exacts en float64) : n·Σx² − (Σx)², etc. Orientation par la formule continue de regionprops ;
    # son cas particulier « variances égales » (±π/4 selon le signe de la covariance, l'inverse de la limite de la
    # formule) dépend chez scikit-image de l'arrondi de ses moments flottants : non reproduit (écarts de π/2 sur
    # quelques noyaux à variances égales ; ordre nématique r 0,997 sur 200 patchs)
    yy, xx = np.indices(lab.shape)
    Sr, Sc = bc(yy)[ids], bc(xx)[ids]
    Nr = cnt[ids] * bc(yy * yy.astype(np.float64))[ids] - Sr * Sr
    Nc = cnt[ids] * bc(xx * xx.astype(np.float64))[ids] - Sc * Sc
    Ncv = cnt[ids] * bc(yy * xx.astype(np.float64))[ids] - Sr * Sc
    n2 = cnt[ids] ** 2
    a_, b_, cc_ = Nc / n2, -Ncv / n2, Nr / n2
    rac = np.sqrt(((a_ - cc_) / 2) ** 2 + b_ ** 2)
    l1, l2 = np.maximum((a_ + cc_) / 2 + rac, 0), np.maximum((a_ + cc_) / 2 - rac, 0)
    out["ar"] = 4 * np.sqrt(l1) / np.maximum(4 * np.sqrt(l2), 1.0)
    out["orient"] = 0.5 * np.arctan2(-2 * b_, cc_ - a_)
    bo = ndi.find_objects(lab)
    out["sol"] = np.array([cnt[i] / convex_hull_image(lab[bo[i - 1]] == i).sum() for i in ids])
    Hm_all = bc(H) / c_
    out["Hm"] = Hm_all[ids]
    big = n + 1
    mxl = ndi.grey_dilation(lab, size=3)
    mnl = ndi.grey_erosion(np.where(lab > 0, lab, big), size=3)
    iface = (lab > 0) & ((mxl != lab) | ((mnl != lab) & (mnl != big)))   # pixel au contact d'un autre noyau
    out["contact"] = (np.bincount(lab[iface], minlength=big) > 0)[ids].astype(float)
    out["terr"] = (np.bincount(ws[tissu], minlength=big) * a2)[ids] if ws is not None else np.zeros(0)
    for k in ("Hcv", "vesic", "nucleole", "halo", "cytoE", "mottes", "mottage", "grain", "objets", "pics"):
        out[k] = np.zeros(0)
    if mpp <= 0.5:
        out["Hcv"] = np.sqrt(np.maximum(bc(H * H.astype(np.float64)) / c_ - Hm_all ** 2, 0))[ids] / (out["Hm"] + 1e-6)
        # distance au bord du noyau (bord de l'image compris : pad), interfaces entre noyaux comptées comme bord
        dist = ndi.distance_transform_edt(np.pad((lab > 0) & ~iface, 1))[1:-1, 1:-1] * mpp
        req = np.sqrt(cnt * a2 / np.pi)
        rq = req[lab]
        coeur = (lab > 0) & (dist >= 0.5 * rq)
        bord = (lab > 0) & (dist >= 0.15 * rq) & (dist <= 0.4 * rq)
        n_co, n_bo = np.bincount(lab[coeur], minlength=big), np.bincount(lab[bord], minlength=big)
        s_co = np.bincount(lab[coeur], H[coeur], minlength=big)
        s_bo = np.bincount(lab[bord], H[bord], minlength=big)
        with np.errstate(all="ignore"):
            out["vesic"] = np.where((n_co >= 3) & (n_bo > 0), (s_co / np.maximum(n_co, 1)) / (s_bo / np.maximum(n_bo, 1) + 1e-6), np.nan)[ids]
        # grain intérieur : sans le dégradé du bord, qui domine Hcv sur un petit noyau
        dans = lab > 0
        prof = np.zeros(big); np.maximum.at(prof, lab[dans], dist[dans])
        dans &= dist >= np.minimum(GRAIN_BORD, GRAIN_PROF * prof)[lab]
        g = (ndi.gaussian_filter(H.astype(np.float64), GRAIN_UM[0] / mpp) - ndi.gaussian_filter(H.astype(np.float64), GRAIN_UM[1] / mpp))[dans]
        n_g, s_g, s_g2 = (np.bincount(lab[dans], w, minlength=big) for w in (None, g, g * g))
        with np.errstate(all="ignore"):
            out["grain"] = np.where(n_g >= 5, np.sqrt(np.maximum(s_g2 / n_g - (s_g / n_g) ** 2, 0)), np.nan)[ids] / (out["Hm"] + 1e-6)
        # objets et pics de H dans le même intérieur (il exclut les interfaces : deux noyaux jointifs ne se soudent pas)
        G = np.round(ndi.gaussian_filter(H.astype(np.float64), 0.25 / mpp) if mpp < 0.4 else H.astype(np.float64), 6)
        ld, k_, amin = lab[dans], n_g > 0, max(2, int(round(OBJET_UM2 / a2)))
        tri, deb = G[dans][np.lexsort((G[dans], ld))], np.cumsum(n_g) - n_g

        def compte(Z, amin):                               # composantes de Z (8-voisins) d'au moins amin px, par noyau
            l_, nl = ndi.label(Z, np.ones((3, 3)))
            noyau = np.zeros(nl + 1, int); noyau[l_[Z]] = lab[Z]
            return np.bincount(noyau[np.bincount(l_[Z], minlength=nl + 1) >= amin], minlength=big)
        obj, seuil = np.zeros(big), np.zeros(big)
        for q_ in OBJET_Q:
            seuil[k_] = tri[(deb[k_] + q_ * (n_g[k_] - 1)).astype(int)]
            obj += compte(dans & (G > seuil[lab]), amin)
        out["objets"] = np.where(n_g >= 5, obj / len(OBJET_Q), np.nan)[ids]
        rel = np.where((lab > 0) & ~iface, G / (Hm_all[lab] + 1e-6), 0.0)
        pic = dans & (rel - reconstruction(rel - PIC_REL, rel) >= PIC_REL - 1e-6)
        out["pics"] = np.where(n_g >= 5, compte(pic, 1), np.nan)[ids]
        # nucléole : LoG fin de T, z max dans le cœur contre médiane / MAD du noyau
        loc = -ndi.gaussian_laplace(T.astype(np.float64), 0.5 / mpp)
        med = np.zeros(big); med[ids] = mediane_par_etiquette(loc, lab, ids)
        mad = np.zeros(big); mad[ids] = mediane_par_etiquette(np.abs(loc - med[lab]), lab, ids)
        z = (loc - med[lab]) / (1.4826 * mad[lab] + 1e-6)
        zmax = np.full(big, -np.inf)
        if coeur.any():
            np.maximum.at(zmax, lab[coeur], z[coeur])
        out["nucleole"] = ((n_co >= 5) & (zmax >= NUCLEOLE_Z))[ids].astype(float)
        # halo et cytoplasme : distance au noyau le plus proche, pixel attribué à ce noyau
        de, (iy, ix) = ndi.distance_transform_edt(lab == 0, return_indices=True)
        de = de * mpp
        proche = lab[iy, ix]
        fond = lab == 0
        def moy(sel, V, seuil_n=3):
            k_ = np.bincount(proche[sel], minlength=big)
            s_ = np.bincount(proche[sel], V[sel], minlength=big)
            return np.where(k_ > seuil_n, s_ / np.maximum(k_, 1), np.nan)
        pres, loin = fond & (de <= 1.5), fond & (de >= 2) & (de <= 4)
        with np.errstate(all="ignore"):
            out["halo"] = (moy(pres, T) / (moy(loin, T) + 1e-6))[ids]
        out["cytoE"] = moy(fond & (de >= 1) & (de <= 4), E)[ids]
        if mpp <= 0.3:                                     # mottes : maxima du LoG fin à ≥ 1 µm du bord
            fl = -(MOTTE_UM / mpp) ** 2 * ndi.gaussian_laplace(H.astype(np.float64), MOTTE_UM / mpp)
            dedans = (lab > 0) & (dist >= 1.0)
            mx = (fl == ndi.maximum_filter(fl, footprint=_disque(max(1.0, 0.75 / mpp)))) & dedans & (fl >= MOTTE_REL * Hm_all[lab])
            n_de = np.bincount(lab[dedans], minlength=big) * a2
            with np.errstate(all="ignore"):
                out["mottes"] = np.where(n_de >= 4, 10.0 * np.bincount(lab[mx], minlength=big) / np.maximum(n_de, 1e-9), np.nan)[ids]
            if infos is not None and "Hc" in infos:
                out["mottage"] = (bc(infos["Hc"] - infos["Hs"]) / c_ / (bc(infos["Hs"]) / c_ + 1e-6))[ids]
            else:
                out["mottage"] = np.full(len(ids), np.nan)
        else:
            out["mottes"] = out["mottage"] = np.full(len(ids), np.nan)
    m = {k: np.asarray(v, float) for k, v in out.items()}
    m["hyper"] = m["Hm"] / fond_H if np.isfinite(fond_H) and fond_H > 1e-3 else np.full(len(m["Hm"]), np.nan)
    return m


def h_brut(m, d):
    """Ajoute à m le H moyen des noyaux en unités brutes de la lame (celles de LYMPHO_H) : H / gain de echelle.Echelle."""
    m["Hbrut"] = m["Hm"] / float(d.get("_gains", (1.0,))[0])
    return m


def types(m):
    """Types morphologiques par noyau (booléens ; vésiculeux et nucléolé seulement à µm/px ≤ 0,5)."""
    n = len(m["id"])
    ves = m["vesic"] if len(m["vesic"]) == n else np.full(n, np.nan)
    nuc = m["nucleole"] if len(m["nucleole"]) == n else np.zeros(n)
    return {"lympho": (m["diam"] >= LYMPHO_DIAM[0]) & (m["diam"] <= LYMPHO_DIAM[1]) & (m["ar"] < LYMPHO_AR)
                      & (m["sol"] >= LYMPHO_SOL) & (m.get("Hbrut", m["Hm"]) >= LYMPHO_H)
                      & ~(m["hyper"] < LYMPHO_HYPER),          # fond sans H : hyper NaN, le noyau reste candidat
            "fusiforme": m["ar"] >= FUSI_AR, "grand": m["diam"] >= GRAND_DIAM,
            "vesiculeux": np.nan_to_num(ves, nan=9) < VESIC, "nucleole": nuc > 0}


def segmentation(img, mpp, d, ref_lame=None):
    """-> (lab, c, ray, ws, infos) de segmenter sur la tuile décomposée d, gardé dans d (demandé aussi par semis)."""
    def f():
        inf = {}
        return (*segmenter(d["H"], d["T"] > 0.05, DD.masque_eosine_dense(img), mpp, ref_lame, infos=inf), inf)
    return garder(d, ("_segmentation", mpp, ref_lame), f)


def noyaux(norm, img, mpp, I0=None, d=None, ref_lame=None):
    """-> dict des dimensions noy_* du patch (NaN hors de leur échelle de validité, ou faute de noyaux).
    ref_lame : niveau nucléaire de la lame (médiane des niveau_patch de ses patchs) ; sans lui, plancher absolu (calé sur
    GTEx). H_REF est mesuré à l'échelle des tuiles ; un ref_lame mesuré à x20 convient aussi aux tuiles x10 :
    rapport x10 / x20 médian 0,94 (50 reins GTEx), 0 à 2 noyaux d'écart par
    tuile en médiane, aucune lame ne change de côté de X10_PALE."""
    d = norm.decompose(img, I0) if d is None else d
    H, E, T = d["H"], d["E"], d["T"]
    f = {k: np.nan for k in noms()}
    tissu = T > 0.05
    aire_mm2 = tissu.sum() * mpp * mpp / 1e6
    if tissu.sum() < 100:
        return f
    rouge = DD.masque_eosine_dense(img)
    if mpp > 1.0:                                          # x5 : densité des germes seulement
        f["noy_dens"] = len(germes(lisser(H, mpp), tissu & ~rouge, mpp, seuil_germes(H, tissu, ref_lame, mpp))[0]) / aire_mm2
        return f
    lab, c, ray, ws, inf = segmentation(img, mpp, d, ref_lame)
    m = h_brut(mesures(lab, H, E, T, tissu, mpp, ws=ws, infos=inf), d)
    n = len(m["id"])
    f["noy_dens"] = n / aire_mm2
    f["noy_part_surface"] = float(np.isin(lab, m["id"].astype(int)).sum() * mpp * mpp / 1e6 / aire_mm2) if n else 0.0
    if n == 0:
        return f
    f["noy_diam_p50"], f["noy_diam_p90"] = np.percentile(m["diam"], [50, 90])
    f["noy_aire_cv"] = m["aire"].std() / m["aire"].mean() if n > 2 else np.nan
    f["noy_ar_p50"] = np.median(m["ar"])
    f["noy_solidite_p10"] = np.percentile(m["sol"], 10)
    f["noy_hyperchrom_p50"] = np.nanmedian(m["hyper"]) if np.isfinite(m["hyper"]).any() else np.nan
    f["noy_anisochromie"] = m["Hm"].std() / m["Hm"].mean() if n > 2 else np.nan
    ty = types(m)
    f["noy_lympho_dens"] = ty["lympho"].sum() / aire_mm2
    f["noy_fusiforme_part"] = float(ty["fusiforme"].mean())
    f["noy_grand_part"] = float(ty["grand"].mean())
    al = m["ar"] >= 1.5                                    # ordre nématique des axes des noyaux allongés
    f["noy_orient_ordre"] = float(np.abs(np.exp(2j * m["orient"][al]).mean())) if al.sum() >= 5 else np.nan
    f["noy_contact_part"] = float(m["contact"].mean())
    f["noy_nc_p50"] = float(np.median(m["aire"] / np.maximum(m["terr"], m["aire"])))
    k = m["id"].astype(int) - 1                            # provenance des noyaux gardés
    f["noy_fusion_part"] = float((inf["n_germes"][k] >= 2).mean())
    f["noy_soude_part"] = float(inf["grand"][k].mean())
    f["noy_amas_dens"] = inf["n_amas"] / aire_mm2
    f["noy_echelle_p50"] = float(np.median(inf["ray"][k]))
    f["noy_reponse_rel_p50"] = float(np.median(inf["rep"][k] / inf["sg"]))
    if mpp <= 0.5:
        f["noy_chromatine_cv_p50"] = np.median(m["Hcv"])
        f["noy_grain_p50"] = np.nanmedian(m["grain"]) if np.isfinite(m["grain"]).any() else np.nan
        f["noy_objets_p50"] = np.nanmedian(m["objets"]) if np.isfinite(m["objets"]).any() else np.nan
        f["noy_motte_unique_part"] = float((m["pics"][np.isfinite(m["pics"])] <= 1).mean()) if np.isfinite(m["pics"]).any() else np.nan
        f["noy_vesic_p50"] = np.nanmedian(m["vesic"]) if np.isfinite(m["vesic"]).any() else np.nan
        f["noy_vesic_part"] = float(ty["vesiculeux"][np.isfinite(m["vesic"])].mean()) if np.isfinite(m["vesic"]).any() else np.nan
        f["noy_nucleole_part"] = float(m["nucleole"].mean())
        f["noy_halo_p50"] = np.nanmedian(m["halo"]) if np.isfinite(m["halo"]).any() else np.nan
        ce = m["cytoE"][np.isfinite(m["cytoE"])]
        fe = np.median(E[tissu])
        f["noy_cyto_E_p50"] = float(np.median(ce) / fe) if ce.size and fe > 1e-3 else np.nan
        f["noy_pale_part"] = float(inf["faible"][k].mean())
        if mpp <= 0.3:
            f["noy_mottes_dens_p50"] = float(np.nanmedian(m["mottes"])) if np.isfinite(m["mottes"]).any() else np.nan
            f["noy_mottage_p50"] = float(np.nanmedian(m["mottage"])) if np.isfinite(m["mottage"]).any() else np.nan
        f["noy_hyperchrom_lame_p50"] = (float(np.median(m["Hm"]) / ref_lame)
                                        if ref_lame is not None and np.isfinite(ref_lame) and ref_lame > 1e-3 else np.nan)
    return {k: float(v) for k, v in f.items()}
