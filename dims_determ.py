#!/usr/bin/env python3
"""Dimensions déterministes d'une région (villosité, superpixel, tuile) : couleur, noyaux, vaisseaux, voisinage.

CHROMA n'est ici qu'un décomposeur (rang 3, calib de la lame) : chroma.py reste l'outil de
normalisation, copie exacte du dépôt public ChromaV2 — rien de ce module n'y va.

    python dims_determ.py     # self-check
"""
import json
import os
import time
from pathlib import Path

import numpy as np

import chroma

GLCM_UM = (4.0,)              # texture à 4 µm : 1 et 2 µm redondants
GLCM_LEVELS, C_MAX = 16, 2.0  # quantification des concentrations sur [0, C_MAX]


def _glcm(q, m, d):
    """Contraste et homogénéité de la co-occurrence à d px (horizontal + vertical), sur les
    seules paires dont les deux pixels sont dans le masque. ponytail: 2 directions, pas 4."""
    a = np.concatenate([q[:, :-d][m[:, :-d] & m[:, d:]], q[:-d][m[:-d] & m[d:]]])
    b = np.concatenate([q[:, d:][m[:, :-d] & m[:, d:]], q[d:][m[:-d] & m[d:]]])
    if a.size == 0:
        return np.nan, np.nan
    diff2 = (a - b).astype(float) ** 2
    return diff2.mean(), (1.0 / (1.0 + diff2)).mean()


def couleur(norm: chroma.CHROMA, img, mask=None, I0=None, mpp=0.5, d=None, rouge=None, ref_lame=None):
    """23 dimensions colorimétriques. img RGB uint8, mask booléen (None = toute l'image),
    norm = CHROMA(calib_source de SA lame), mpp = µm/px de img. Renvoie {nom: float} :
      H/E/S/K/T_p10/p50/p90       sauf H_p10, K_p10, K_p50 (toujours 0 : peu de pixels ont de l'H,
                                  presque aucun n'a de résidu hors-cône)
                                  S_* HORS HÉMATIES : le S de CHROMA s'allume sur les hématies orangées,
                                  qui faisaient de S_p90 une mesure de congestion (ρ 0,75 avec la part
                                  d'hématies ; hors hématies VTF 0,51 → 0,65, nécrose 0,76 → 0,86 —
                                  a572c2b2813c, 10/12/2026). 0 si la région n'est que du sang.
      Kdir_r/g/b                  direction moyenne du résidu hors-cône (pigment brun ≠ noir)
      HsurE, SsurHE               ratios des médianes, invariants à l'épaisseur (S hors hématies)
      entropie_HES                entropie (bits) de l'histogramme joint H/E/S 8×8×8, hors hématies
      H_/E_glcm_contraste|homog_4um   texture du canal déconvolué à 4 µm
      part_saturee                OD max > FADE_OD[1] (pli, pigment noir) : covariable qualité
    Les seuils relatifs à la lame (H_p90 région / H_p90 lame…) se font chez l'appelant, en
    divisant par couleur() de la lame entière : rien ici ne dépend d'un seuil absolu.
    d = norm.decompose(img) déjà calculé (découpé à img) : évite de le refaire, decompose est par pixel."""
    d = norm.decompose(img, I0) if d is None else d
    m = np.ones(img.shape[:2], bool) if mask is None else np.asarray(mask, bool)
    if not m.any():
        raise ValueError("masque vide")
    rouge = masque_hematies(img, ref_lame) if rouge is None else np.asarray(rouge, bool)
    ms = m & ~rouge                                   # pixels du safran : hors hématies
    sang = ms.sum() < 20
    f = {}
    for c in ("H", "E", "S", "K", "T"):
        if c == "S" and sang:
            vals = (0.0, 0.0, 0.0)
        else:
            vals = np.percentile(d[c][ms if c == "S" else m], (10, 50, 90))
        for p, v in zip((10, 50, 90), vals):
            if (c, p) not in (("H", 10), ("K", 10), ("K", 50)):
                f[f"{c}_p{p}"] = float(v)
    kv = d["K_vector"][m].mean(0)
    for c, v in zip("rgb", kv / (np.linalg.norm(kv) + 1e-9)):
        f[f"Kdir_{c}"] = float(v)
    f["HsurE"] = f["H_p50"] / (f["E_p50"] + 1e-2)
    f["SsurHE"] = f["S_p50"] / (f["H_p50"] + f["E_p50"] + 1e-2)
    c3 = np.stack([d[c][m if sang else ms] for c in "HES"], 1)
    h, _ = np.histogramdd(np.clip(c3, 0, C_MAX - 1e-9), bins=8, range=[(0, C_MAX)] * 3)
    p = h.ravel()[h.ravel() > 0] / h.sum()
    f["entropie_HES"] = float(-(p * np.log2(p)).sum())
    for c in "HE":
        q = np.clip(d[c] / C_MAX * GLCM_LEVELS, 0, GLCM_LEVELS - 1).astype(np.int16)
        for um in GLCM_UM:
            con, hom = _glcm(q, m, max(1, round(um / mpp)))
            f[f"{c}_glcm_contraste_{um:g}um"], f[f"{c}_glcm_homog_{um:g}um"] = con, hom
    f["part_saturee"] = float((d["od"][m].max(1) > chroma.FADE_OD[1]).mean())
    return f


# Classes de pixels, toutes RELATIVES à la villosité ou à la règle mesurée (fiche §1.4) :
BLANC_REL = 0.25                 # blanc = T < 0,25 × médiane de T dans la villosité
GR_MAX, BR_MAX, R_MIN = 0.65, 0.75, 150   # hématie : peu de vert ET peu de bleu face au rouge
#   (mesuré : hématie G/R 0,52 B/R 0,62 ; stroma B/R 0,86 ; trophoblaste G/R
#   0,79) — c'est la séparation « b* » de la fiche : l'hématie orangée n'a pas de bleu, l'éosine si
# Seuils ABSOLUS en RGB, calés sur un jeu interne de placenta HES. Avec ref_lame, ils sont rééchelonnés par le stroma
# de la LAME (G/R, B/R, R médians du cœur) rapporté à celui de ce jeu (G/R 0,76, B/R 0,86, R 250)
STROMA_REF = {"GR": 0.76, "BR": 0.86, "R": 250.0}


def masque_eosine_dense(img, ref_lame=None):
    """Règle couleur G/R, B/R, R ci-dessus, telle quelle. Sur le placenta HES elle trouve les hématies ; sur l'H&E de GTEx
    elle couvre 30 à 56 % des pixels (muscle, myocarde, collagène, cytoplasme éosinophile, hématies). noyaux.py s'en sert
    comme garde « trop rouge pour être un noyau » : sans elle, le cytoplasme dense des myocytes donne de faux noyaux
    Relative à la lame si ref_lame porte GR/BR/R."""
    x = img.astype(np.float32)
    gr, br, rr = x[..., 1] / (x[..., 0] + 1e-6), x[..., 2] / (x[..., 0] + 1e-6), x[..., 0]
    rp_ = ref_lame if ref_lame is not None and "GR" in ref_lame else STROMA_REF
    return ((gr < GR_MAX * rp_["GR"] / STROMA_REF["GR"]) & (br < BR_MAX * rp_["BR"] / STROMA_REF["BR"])
            & (rr > R_MIN * rp_["R"] / STROMA_REF["R"]))


def masque_hematies(img, ref_lame=None):
    """Pixels d'hématie. Pour l'instant = masque_eosine_dense (à remplacer : sur GTEx elle prend l'éosine dense pour des
    hématies ; détecteur par DoG de l'éosine en cours de réglage)."""
    return masque_eosine_dense(img, ref_lame)


NOY, AMAS = (15.0, 100.0), 100.0  # µm² : noyau isolé, amas (nœud syncytial, chevauchement)
FRAG_UM2 = (0.8, 7.0)             # fragment nucléaire 1–3 µm, plus sombre que le noyau médian (caryorrhexie)
# noyau géant (cytomégalie, CMV) : aire ≥ 4 × médiane de la tuile (diamètre ≥ 2 ×), plein (solidité ≥ 0,9 :
# pas un amas de chevauchement), ≤ 800 µm² (Ø ~32 µm). Seuil non validé sur une vraie infection à CMV.
GEANT_REL, GEANT_MAX_UM2, GEANT_SOL = 4.0, 800.0, 0.9
# pigment BRUN (hémosidérine, méconium) en Lab OpenCV (b* et a* centrés sur 0) : jaune-brun (b* ≥ BRUN_B, teinte
# atan2(b*, a*) ≥ BRUN_TEINTE : écarte l'éosine rose et les hématies rouges) ET plus sombre que la médiane L* du
# tissu du bloc de BRUN_DL (écarte le safran, jaune mais clair). Calés sur très peu
# d'exemples d'un jeu interne : à valider, surtout sur le méconium.
BRUN_B, BRUN_TEINTE, BRUN_DL = 12.0, 38.0, 4.0
BRUN_PERI_UM, BRUN_TACHE_UM2 = 6.0, 2.0   # pigment « péri-nucléaire » (macrophage chargé) ; plus petit grain compté
COEUR_UM, EXT_UM, FERME_UM = 6.0, 10.0, 2.0
# le contour U-Net brut est en dedans du vrai bord : la part de tissu chute entre +2 et +5 µm
# (mesuré sur des villosités normales). Le trophoblaste va donc jusqu'à +3 µm, l'extérieur commence là.
BORD_UM = 3.0
LISERE_NOYAU = 0.10              # lumière vide : ≥ 10 % du liseré de 1,5 µm en noyau (endothélium)
VX_MIN_UM2, MVS_UM, PERIPH = 20.0, 3.0, 0.8
VX_FERME_UM, VX_PIC_UM = 1.0, 6.0   # capillaires pleins : fermeture courte, un pic de distance par capillaire
# fibrine : périvillositaire ET intervilleuse, en plages qui débordent l'anneau de 10 µm ;
# cherchée jusqu'à 25 µm. Au-delà : échelle macro.
FIB_UM = 25.0


def _disque(um, mpp):
    import cv2
    k = max(1, int(round(um / mpp)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1,) * 2)


def _feret(contour, mpp):
    import cv2
    h = cv2.convexHull(contour)[:, 0].astype(float)
    a = np.linspace(0, np.pi, 180, endpoint=False)
    w = np.ptp(h @ np.stack([np.cos(a), np.sin(a)]), axis=0) * mpp
    return float(w.min()), float(w.max())


def _props_noyaux(lab, H):
    """regionprops (aire, centroïde, moyenne de H, excentricité) de TOUTES les étiquettes d'un coup, par
    bincount : regionprops recalculait les moments label par label (~1/3 du temps des dimensions).
    Centroïdes identiques (sommes entières exactes) ; excentricité = sqrt(1 - l2/l1) des valeurs propres
    des moments centrés d'ordre 2 (forme close, comme skimage) ; écarts flottants ~1e-15. None si vide."""
    n_lab = int(lab.max())
    if n_lab == 0:
        return None
    lf = lab.ravel()
    yy, xx = np.indices(lab.shape)
    yy, xx = yy.ravel().astype(np.float64), xx.ravel().astype(np.float64)
    n = np.bincount(lf, minlength=n_lab + 1)[1:].astype(np.float64)
    my = np.bincount(lf, yy, n_lab + 1)[1:] / n
    mx = np.bincount(lf, xx, n_lab + 1)[1:] / n
    hm = np.bincount(lf, np.asarray(H, np.float64).ravel(), n_lab + 1)[1:] / n
    k = lf > 0
    dy, dx = yy[k] - my[lf[k] - 1], xx[k] - mx[lf[k] - 1]
    syy = np.bincount(lf[k], dy * dy, n_lab + 1)[1:] / n
    sxx = np.bincount(lf[k], dx * dx, n_lab + 1)[1:] / n
    sxy = np.bincount(lf[k], dx * dy, n_lab + 1)[1:] / n
    tr, rac = syy + sxx, np.sqrt((syy - sxx) ** 2 + 4 * sxy ** 2)
    l1, l2 = np.maximum((tr + rac) / 2, 0), np.maximum((tr - rac) / 2, 0)
    ecc = np.where(l1 > 0, np.sqrt(np.clip(1 - np.divide(l2, l1, out=np.zeros_like(l1), where=l1 > 0), 0, 1)), 0.0)
    return {"aire": n, "ecc": ecc, "hm": hm, "cy": np.round(my).astype(int), "cx": np.round(mx).astype(int)}


def _solidite(lab, ids):
    """Solidité regionprops (aire / aire de convex_hull_image sur la boîte) des étiquettes ids."""
    from scipy import ndimage as ndi
    from skimage.morphology import convex_hull_image
    bo = ndi.find_objects(lab)
    out = []
    for i in ids:
        m = lab[bo[i - 1]] == i
        out.append(m.sum() / convex_hull_image(m).sum())
    return np.array(out)


REFS_VERSION = "r3"   # passe 1 des seuils de lame : changer à toute modification (invalide les caches JSON)
# échelles de mesure proposées ; x10 par défaut
MESURES = {"x10": (1.0, ()), "x20": (0.5, ()), "x20+x10": (0.5, (2,))}   # étiquette -> (µm/px lu, facteurs dérivés)


def echelle_mesure():
    """(µm/px de lecture, facteurs de réduction dérivés) d'après DIMDET_MESURE (défaut x10)."""
    e = os.environ.get("DIMDET_MESURE", "x10")
    if e not in MESURES:
        raise ValueError(f"DIMDET_MESURE={e!r} : attendu {', '.join(MESURES)}")
    return MESURES[e]


def suffixe(um):
    """Suffixe de colonne d'une échelle : x20 (0,5 µm/px) sans suffixe (historique), sinon « @x10 », « @x5 »…"""
    return "" if abs(um - 0.5) < 1e-9 else f"@x{round(10 / um)}"


def cache_partage(cache: Path, calcul, perime_s=1800, essais=3):
    """Valeur JSON calculée UNE fois et partagée par les processus d'une même lame (parts de la nuit) :
    verrou O_EXCL libéré dans un finally, repris s'il a plus de perime_s (part morte : kill, OOM), écriture
    atomique (tmp propre au processus + replace), lectures / écritures réessayées (antivirus, partage réseau
    sous Windows)."""
    cache = Path(cache)
    verrou = cache.with_name(cache.name + ".lock")

    def lire():
        for k in range(essais):
            try:
                return json.loads(cache.read_text())
            except (PermissionError, json.JSONDecodeError):
                if k == essais - 1:
                    raise
                time.sleep(1)

    while not cache.exists():
        try:
            os.close(os.open(verrou, os.O_CREAT | os.O_EXCL))
            break                                    # ce processus calcule
        except FileExistsError:
            try:
                if time.time() - verrou.stat().st_mtime > perime_s:
                    verrou.unlink(missing_ok=True)   # verrou d'une part morte
                    continue
            except FileNotFoundError:
                continue
            time.sleep(5)
    else:
        return lire()
    try:
        if cache.exists():                           # calculé entre-temps par une autre part
            return lire()
        v = calcul()
        tmp = cache.with_name(f"{cache.name}.{os.getpid()}.tmp")
        for k in range(essais):
            try:
                tmp.write_text(json.dumps(v))
                os.replace(tmp, cache)
                break
            except PermissionError:
                if k == essais - 1:
                    raise
                time.sleep(1)
        return v
    finally:
        verrou.unlink(missing_ok=True)


def _ref_stroma(E, H, m, coeur, tis, mpp):
    """Références du stroma d'une villosité / d'un bloc (E p75, écart-type local médian, H médian du cœur)
    et la carte d'écart-type local sd (5 µm), réutilisée par la fibrine."""
    import cv2
    k5 = max(1, int(round(5 / mpp)))
    m1, m2 = cv2.blur(E, (k5, k5)), cv2.blur(E * E, (k5, k5))
    sd = np.sqrt(np.maximum(m2 - m1 ** 2, 0))
    ct = coeur & tis
    ref_e = np.percentile(E[ct], 75) if ct.any() else np.percentile(E[m], 75)
    ref_sd = np.median(sd[ct]) if ct.any() else np.median(sd[m])
    h_ref = np.percentile(H[ct], 50) if ct.any() else np.percentile(H[m], 50)
    return ref_e, ref_sd, h_ref, sd


def morpho(norm: chroma.CHROMA, img, mask, I0=None, mpp=0.5, masques=None, ref_lame=None, d=None, masques_seuls=False,
           refs_seules=False):
    """Dimensions morphologiques P1 de la fiche villosités (§2.1–2.7), sur le masque NON dilaté
    (le contour U-Net brut : §1.5, le halo de +3 µm mettait l'intervilleux dans la villosité).
    img RGB uint8 avec une marge ≥ EXT_UM autour du masque ; norm = CHROMA(calib de la lame).

    Compartiments : anneau (de −6 à +3 µm du contour, trophoblaste), cœur (au-delà de −6 µm), ext
    (de +3 à +13 µm). Objets détectés sur toute l'imagette, rangés par centroïde (§1.1).
    Vaisseau (§1.5) = îlot d'hématies jusqu'au vrai bord, séparé des voisins par partage des eaux,
    ≥ 20 µm², centre dans la villosité. Une lumière vide
    n'est PAS comptée comme vaisseau (plus probablement un lymphatique ; « hématies = vaisseau
    sûr, vide on ne sait pas ») : elle a sa propre dimension, n_lumieres_vides, sans interprétation.
    Compartiments : le trophoblaste va jusqu'à +BORD_UM (contour U-Net en dedans du vrai bord).
    Pas de voisinage (§2.9) ni de ratios à la lame : ils demandent toutes les villosités de la
    lame, c'est à l'appelant (division par la médiane de lame).
    ponytail: noyaux = seuil d'Otsu sur H + composantes, sans watershed ; un amas compte pour
    masques (dict) : si fourni, reçoit vx / noyaux / fibrine / rouge (planche) et ref = références
    du stroma de CETTE villosité {E, sd, H}. ref_lame : les mêmes, médianes sur les villosités de la
    lame — référence de la fibrine, du seuil noyau et de la règle hématie. Sans elle, repli sur le cœur de la villosité, aveugle quand ce cœur
    est lui-même fibrinoïde.
    aire / aire médiane noyaux. Taches H intenses = H > 2 × H moyen médian des noyaux, > 5 µm² (pas spécifique des calcifications).
    masques_seuls : ne calcule que les masques noyaux / vaisseaux / rouge / blanc (regions() n'utilise rien
    d'autre) et renvoie {} — ni forme, ni propriétés des noyaux, ni fibrine.
    refs_seules : ne calcule que masques["ref"] (références du stroma, passe 1 des seuils de lame) et renvoie
    {} — ni forme, ni noyaux, ni vaisseaux (profil 2026-10-15 : la passe 1 calculait tout pour 6 nombres)."""
    import cv2
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    from skimage.filters import threshold_otsu
    from skimage.measure import label, regionprops
    from skimage.morphology import skeletonize

    d = norm.decompose(img, I0) if d is None else d
    H, E, T = d["H"], d["E"], d["T"]
    m = np.asarray(mask, bool)
    if not m.any():
        raise ValueError("masque vide")
    m8 = m.astype(np.uint8)
    a2 = mpp ** 2
    f = {}

    # bord d'image = contour (sinon un masque plein n'a aucun fond et la distance vaut FLT_MAX)
    dt = cv2.distanceTransform(np.pad(m8, 1), cv2.DIST_L2, 5)[1:-1, 1:-1] * mpp

    # --- forme (§2.1) — sautée en masques_seuls / refs_seules : aucune de ces mesures n'en sort, et sur un
    # bloc de 2048 px l'ouverture + la coque convexe coûtaient 19 % des superpixels (profil 2026-10-15)
    if not (masques_seuls or refs_seules):
        c = max(cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
        aire, per = m.sum() * a2, cv2.arcLength(c, True) * mpp
        f["aire"] = aire          # périmètre retiré : r 0,96–0,97 avec feret_max et squelette_long
        f["feret_min"], f["feret_max"] = _feret(c, mpp)
        lisse = cv2.morphologyEx(m8, cv2.MORPH_OPEN, _disque(FERME_UM, mpp))
        sk = skeletonize(lisse > 0 if lisse.any() else m)
        ep = 2 * dt[sk]
        f["epaisseur_moy"], f["epaisseur_ec"] = (float(ep.mean()), float(ep.std())) if ep.size else (0.0, 0.0)
        f["squelette_long"] = float(sk.sum() * mpp)
        vois = ndi.convolve(sk.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - 1
        f["n_branchements"] = int(label((vois >= 3) & sk).max())
        prof = np.zeros(0)
        try:
            dfx = cv2.convexityDefects(c, cv2.convexHull(c, returnPoints=False))
            if dfx is not None:
                prof = dfx.reshape(-1, 4)[:, 3] / 256.0 * mpp          # (N,1,4) en OpenCV 4, (N,4) en OpenCV 5
        except cv2.error:            # coque non monotone sur contours dégénérés
            pass
        f["n_concavites"] = int((prof > 3.0).sum())
        f["prof_concav_max"] = float(prof.max()) if prof.size else 0.0

    # --- classes de pixels (seuils hématie et noyau relatifs à la lame si ref_lame est fourni)
    x = img.astype(np.float32)
    gr, br, rr = x[..., 1] / (x[..., 0] + 1e-6), x[..., 2] / (x[..., 0] + 1e-6), x[..., 0]
    blanc = T < BLANC_REL * max(float(np.median(T[m])), 0.0)
    coeur = cv2.erode(m8, _disque(COEUR_UM, mpp)) > 0
    st_ = coeur & ~blanc if (coeur & ~blanc).sum() > 50 else (m & ~blanc if (m & ~blanc).any() else m)
    ref_pix = {"GR": float(np.median(gr[st_])), "BR": float(np.median(br[st_])), "R": float(np.median(rr[st_]))}
    rouge = masque_hematies(img, ref_lame)
    bord = cv2.dilate(m8, _disque(BORD_UM, mpp)) > 0
    anneau = bord & ~coeur
    zone = cv2.dilate(m8, _disque(BORD_UM + EXT_UM, mpp)) > 0
    ext = zone & ~bord
    tis = zone & ~blanc & ~rouge
    seuil_h = float(threshold_otsu(H[tis])) if tis.sum() > 50 else np.inf
    ref_pix["seuil_h"] = seuil_h if np.isfinite(seuil_h) else np.nan
    if ref_lame is not None and np.isfinite(ref_lame.get("seuil_h", np.nan)):
        seuil_h = ref_lame["seuil_h"]          # seuil noyau de la LAME (médiane des Otsu de ses villosités)
    # noyaux du STROMA : pâles et vésiculeux, sous le seuil de la zone (calé par les noyaux sombres du
    # trophoblaste : 29 % des normales sans aucun noyau stromal). Second seuil d'Otsu sur le cœur seul,
    # fermeture 1 µm + trous remplis (chromatine claire au centre) ; relatif à la lame comme l'autre.
    tc = coeur & ~blanc & ~rouge
    seuil_hc = float(threshold_otsu(H[tc])) if tc.sum() > 50 else np.inf
    ref_pix["seuil_hc"] = seuil_hc if np.isfinite(seuil_hc) else np.nan
    if ref_lame is not None and np.isfinite(ref_lame.get("seuil_hc", np.nan)):
        seuil_hc = ref_lame["seuil_hc"]
    if refs_seules:                            # passe 1 des seuils de lame : les références, rien d'autre
        ref_e, ref_sd, h_ref, _ = _ref_stroma(E, H, m, coeur, tis, mpp)
        masques.update(ref={"E": float(ref_e), "sd": float(ref_sd), "H": float(h_ref), **ref_pix})
        return {}
    nm_c = cv2.morphologyEx(((H > seuil_hc) & ~rouge).astype(np.uint8), cv2.MORPH_CLOSE, _disque(1.0, mpp)) > 0
    nm = ((H > seuil_h) & ~rouge) | (ndi.binary_fill_holes(nm_c) & coeur)

    # --- noyaux, rangés par centroïde
    lab = label(nm, connectivity=2)
    rp = _props_noyaux(lab, H) if not masques_seuls else None
    if rp is not None:
        na, ecc, hm, cy, cx = rp["aire"] * a2, rp["ecc"], rp["hm"], rp["cy"], rp["cx"]
    else:
        na = ecc = hm = np.zeros(0); cy = cx = np.zeros(0, int)
    noy = (na >= NOY[0]) & (na <= NOY[1])
    amas = na > AMAS
    med_noy = float(np.median(na[noy])) if noy.any() else 40.0
    poids = np.where(amas, na / med_noy, noy.astype(float))     # un amas = plusieurs noyaux

    # --- vaisseaux (§2.5) : les capillaires sont surtout PLEINS. Rouge seul jusqu'au vrai bord, fermeture 1 µm (3 µm
    # soudait les capillaires congestifs voisins), blocs coupés par partage des eaux sur la distance (un pic par
    # capillaire, ≥ 6 µm d'écart), centre dans la villosité.
    # Vides : PAS des vaisseaux (lymphatiques probables) ; comptés à part, même règle qu'avant.
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed
    bord8 = bord.astype(np.uint8)
    r8 = cv2.morphologyEx((rouge & bord).astype(np.uint8), cv2.MORPH_CLOSE, _disque(VX_FERME_UM, mpp)) & bord8
    dist = cv2.distanceTransform(r8, cv2.DIST_L2, 5)
    pk = peak_local_max(dist, min_distance=max(1, int(round(VX_PIC_UM / mpp))), threshold_abs=1.5 / mpp,
                        labels=label(r8))
    mk_ = np.zeros(m.shape, np.int32)
    mk_[tuple(pk.T)] = np.arange(1, len(pk) + 1)
    lp = watershed(-dist, mk_, mask=r8 > 0) if len(pk) else np.zeros(m.shape, np.int32)
    vx = np.zeros_like(m)
    vx_a, vx_pos = [], []
    for r in regionprops(lp):
        yy, xx = np.round(r.centroid).astype(int)
        if r.area * a2 >= VX_MIN_UM2 and m[yy, xx]:
            vx |= lp == r.label
            vx_a.append(r.area * a2)
            vx_pos.append(1.0 - dt[yy, xx] / dt.max())
    if masques_seuls:
        masques.update(vx=vx, noyaux=nm, rouge=rouge, blanc=blanc)
        return {}
    n_vides = 0
    lv = label(cv2.morphologyEx((blanc & m & ~vx).astype(np.uint8), cv2.MORPH_CLOSE, _disque(FERME_UM, mpp)) & m8,
               connectivity=2)
    for r in regionprops(lv):
        sl = r.slice
        o = lv[sl] == r.label
        if r.area * a2 < VX_MIN_UM2 or (dt[sl][o] <= 1.5 * mpp).any():   # ouvert sur le dehors = fente
            continue
        circ = 4 * np.pi * r.area / max(r.perimeter, 1) ** 2
        o_pad = np.zeros(m.shape, np.uint8); o_pad[sl][o] = 1
        liser = (cv2.dilate(o_pad, _disque(1.5, mpp)) > 0) & ~(o_pad > 0) & m
        if circ <= 0.4 or not liser.any() or nm[liser].mean() < LISERE_NOYAU:
            continue
        n_vides += 1
    vx_a, vx_pos = np.array(vx_a), np.array(vx_pos)
    f["n_vx"] = len(vx_a)
    f["dens_vx"] = 1000 * len(vx_a) / aire
    f["n_lumieres_vides"] = n_vides
    f["vx_pos_radiale_moy"] = float(vx_pos.mean()) if vx_pos.size else 0.0
    f["part_vx_periph"] = float((vx_pos > PERIPH).mean()) if vx_pos.size else 0.0
    f["ratio_vasc_stroma"] = float(vx.sum() / max((m & ~vx).sum(), 1))
    f["vx_aire_max"] = float(vx_a.max()) if vx_a.size else 0.0
    f["vx_aire_ec"] = float(vx_a.std()) if vx_a.size else 0.0
    pts = c[:, 0]
    d_vx = cv2.distanceTransform((~vx).astype(np.uint8), cv2.DIST_L2, 5) * mpp
    f["part_mvs"] = float((d_vx[pts[:, 1], pts[:, 0]] < MVS_UM).mean()) if vx.any() else 0.0

    # --- trophoblaste (§2.2)
    dans_ann = anneau[cy, cx] if rp else np.zeros(0, bool)
    f["troph_dens_noyaux"] = float(100 * poids[dans_ann].sum() / per)
    nn = int((amas & dans_ann).sum())
    f["n_noeuds"], f["dens_noeuds_100um"] = nn, 100 * nn / per

    # --- stroma : noyaux et matrice (§2.3, §2.4)
    stroma = coeur & ~vx
    s_aire = max(stroma.sum() * a2, 1.0)
    ds = stroma[cy, cx] & (noy | amas) if rp else np.zeros(0, bool)
    f["stroma_dens_noyaux"] = float(1000 * poids[ds].sum() / s_aire)
    hm_med = float(np.median(hm[noy])) if noy.any() else 0.0
    f["dens_petits_ronds_sombres"] = float(1000 * (ds & (na >= 20) & (na <= 45) & (ecc < 0.6) & (hm > hm_med)).sum() / s_aire)
    f["dens_allonges"] = float(1000 * (ds & noy & (ecc > 0.85)).sum() / s_aire)
    f["noyau_aire_p50"] = float(np.median(na[ds & noy])) if (ds & noy).any() else 0.0
    f["noyau_aire_ec"] = float(na[ds & noy].std()) if (ds & noy).any() else 0.0
    p = np.stack([cy[ds], cx[ds]], 1) * mpp
    if len(p) >= 4:
        r_obs = cKDTree(p).query(p, 2)[0][:, 1].mean()
        f["clark_evans"] = float(r_obs / (0.5 / np.sqrt(len(p) / s_aire)))
    else:
        f["clark_evans"] = 1.0
    cnt = np.zeros(m.shape, np.float32)
    np.add.at(cnt, (cy[ds], cx[ds]), poids[ds])
    k = max(1, int(round(20 / mpp)))
    f["hotspot_max"] = float(cv2.boxFilter(cnt, -1, (k, k), normalize=False)[stroma].max()) if stroma.any() else 0.0
    f["part_pale"] = float((T < 0.5 * np.median(T[m]))[stroma].mean()) if stroma.any() else 0.0
    f["E_ec_stroma"] = float(E[stroma & ~blanc].std()) if (stroma & ~blanc).any() else 0.0
    f["rouge_extravasc"] = float((rouge & ~vx)[stroma].mean()) if stroma.any() else 0.0
    f["villo_avasc"] = float(len(vx_a) == 0)

    # --- surface et anneau externe (§2.6) ; fibrine = E dense HOMOGÈNE sans noyau ni hématie
    e_ext = ext & ~blanc
    zf = cv2.dilate(m8, _disque(FIB_UM, mpp)) > 0
    e_fib = zf & ~m & ~blanc           # fibrine : dès le contour brut (plaquée) jusqu'à FIB_UM (plages)
    ref_e, ref_sd, h_ref, sd = _ref_stroma(E, H, m, coeur, tis, mpp)
    ref_villo = {"E": float(ref_e), "sd": float(ref_sd), "H": float(h_ref), **ref_pix}
    if ref_lame is not None:                   # référence de LAME si elle est finie, sinon celle de la villosité
        ref_e, ref_sd, h_ref = (ref_lame[k] if np.isfinite(ref_lame.get(k, np.nan)) else v
                                for k, v in (("E", ref_e), ("sd", ref_sd), ("H", h_ref)))
    fib = e_fib & ~rouge & ~nm & (E > ref_e) & (sd < ref_sd) & (H <= h_ref)   # pauvre en H : pas du syncytium
    d_fib = cv2.distanceTransform((~fib).astype(np.uint8), cv2.DIST_L2, 5) * mpp
    f["fibrine_peri_part"] = float((d_fib[pts[:, 1], pts[:, 0]] < 3.0).mean()) if fib.any() else 0.0
    f["fibrine_peri_ep"] = float(fib.sum() * a2 / per)
    f["fibrine_etendue"] = float(fib.sum() / max(e_fib.sum(), 1))   # part du tissu alentour (0–25 µm) en fibrine
    f["ext_rouge_part"] = float(rouge[ext].mean()) if ext.any() else 0.0
    f["ext_vide_part"] = float(blanc[ext].mean()) if ext.any() else 0.0
    de = ext[cy, cx] & noy if rp else np.zeros(0, bool)
    f["ext_dens_noyaux"] = float(1000 * de.sum() / max(e_ext.sum() * a2, 1.0))

    # --- noyau (dim2 §1), noyaux dont le centre est dans la villosité jusqu'au vrai bord
    dv = bord[cy, cx] if rp else np.zeros(0, bool)
    nv = dv & noy
    frag = dv & (na >= FRAG_UM2[0]) & (na <= FRAG_UM2[1]) & (hm > (np.median(hm[nv]) if nv.any() else np.inf))
    f["nx_aire_cv"] = float(na[nv].std() / na[nv].mean()) if nv.sum() > 2 else 0.0     # anisocaryose
    # solidité (aire / enveloppe convexe, comme regionprops) des seuls noyaux qui s'en servent : nv
    # (médiane) et les gros noyaux du bord (part_chevauchement) — c'était ~150 enveloppes par villosité
    sol = np.full(len(na), np.nan)
    besoin = nv | ((na > 2 * med_noy) & dv)
    if besoin.any():
        sol[besoin] = _solidite(lab, np.flatnonzero(besoin) + 1)
    f["nx_solidite_med"] = float(np.median(sol[nv])) if nv.any() else 1.0               # contours irréguliers
    f["nx_excentricite_med"] = float(np.median(ecc[nv])) if nv.any() else 0.0
    f["nx_H_moy"] = float(np.median(hm[nv])) if nv.any() else 0.0    # hyperchromasie : en relatif lame
    f["dens_fragments"] = float(1000 * frag.sum() / (bord.sum() * a2))               # caryorrhexie
    f["part_fragments"] = float(frag.sum() / max(frag.sum() + nv.sum(), 1))
    # ponytail: pas de caryolyse — les noyaux sont seuillés sur H, un noyau pâle n'est jamais détecté
    # (part_noyaux_pales valait 0 partout) ; la perte de basophilie se lit dans nx_H_moy et H_p90 relatifs
    f["part_chevauchement"] = float(((na > 2 * med_noy) & (sol < 0.8) & dv).sum() / max((dv & (noy | amas)).sum(), 1))

    # --- lésions (§2.7) et qualité (§2.10)
    lc_ = label((H > 2.0 * hm_med) & m) if hm_med > 0 else np.zeros(m.shape, int)
    # ce n'est PAS « calcification » : en pratique surtout des amas de noyaux inflammatoires très
    # denses ; calcifications, caryorrhexie dense et pigment noir y tombent aussi
    ca = np.array([r.area * a2 for r in regionprops(lc_)])
    f["n_taches_H_intenses"] = int((ca > 5).sum()) if ca.size else 0
    f["taches_H_part"] = float(ca[ca > 5].sum() / aire) if ca.size else 0.0
    gris = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    f["flou"] = float(cv2.Laplacian(gris, cv2.CV_64F)[m].var())
    if masques is not None:
        masques.update(vx=vx, noyaux=nm, fibrine=fib, rouge=rouge, blanc=blanc, ref=ref_villo)
    return f


# dimensions qui supposent un OBJET détouré (villosité, glomérule…) : absentes en mode région
DEPEND_DU_CONTOUR = ("aire", "feret_min", "feret_max", "epaisseur_moy", "epaisseur_ec", "squelette_long",
                     "n_branchements", "n_concavites", "prof_concav_max", "troph_dens_noyaux", "n_noeuds",
                     "dens_noeuds_100um", "vx_pos_radiale_moy", "part_vx_periph", "part_mvs", "villo_avasc",
                     "fibrine_peri_part", "fibrine_peri_ep", "fibrine_etendue", "ext_rouge_part", "ext_vide_part",
                     "ext_dens_noyaux")


def regions(norm: chroma.CHROMA, img, labels, mpp=0.5, ref_lame=None, I0=None, d=None, noyaux=None):
    """Dimensions déterministes de TOUTES les régions d'une tuile HES (superpixels, grille…), sans
    contour d'objet : couleur, texture, noyaux, hématies, matrice. Détection UNE fois sur la tuile,
    objets rangés dans leur région par leur centre (fiche §1.1) — 0,57 s par région en appelant
    morpho() région par région, une passe par tuile ici. labels (H, W) int, 0 = ignoré.
    Renvoie {label: dict}. Mêmes noms qu'en mode objet là où le sens est le même ; « dens_noyaux »
    compte tous les noyaux de la région (pas de cœur / anneau sans contour).
    d : décomposition déjà faite. noyaux : étiquettes des noyaux (semis.etiquettes_noyaux, détecteur noyaux.py ; 22/12/2026) à la
    place du double seuil d'Otsu sur H (rappel 0,41 à x20 contre 0,70-0,78, amas fusionnés).
    HES seulement : sur une IHC, H/E/S n'ont pas de sens (bloc chromogène d'anapath_determ.py)."""
    import cv2
    from scipy.spatial import cKDTree
    from skimage.measure import label as lab_, regionprops
    d = norm.decompose(img, I0) if d is None else d
    H, E, T = d["H"], d["E"], d["T"]
    tissu = T > 0.05
    if tissu.sum() < 100:
        return {}
    mk = {}
    morpho(norm, img, tissu, I0=I0, mpp=mpp, masques=mk, ref_lame=ref_lame, d=d, masques_seuls=True)
    nm, vx, rouge, blanc = mk["noyaux"], mk["vx"], mk["rouge"], mk["blanc"]
    if noyaux is None:
        # second seuil, PAR RÉGION (équivalent du seuil cœur du mode objet) : sur une tuile, le seuil de
        # morpho est calé par les noyaux les plus sombres et rate les fibroblastes pâles d'un conjonctif
        # (plaque choriale : densité nucléaire médiane 0). Otsu de H dans chaque région, plancher = ½ seuil
        # cœur de la lame (sinon ½ médiane des seuils des régions) : une région sans noyau ne seuille pas
        # son propre bruit. Fermeture 1 µm + trous remplis, comme au cœur.
        from scipy import ndimage as ndi
        from skimage.filters import threshold_otsu
        seuils = {}
        for r in regionprops(labels):
            t_ = (labels[r.slice] == r.label) & ~blanc[r.slice] & ~rouge[r.slice]
            # H quasi constant (écart < 1e-3, ex. superpixel tout blanc au bord d'une zone non numérisée) :
            # Otsu ne peut pas faire 256 classes -> région sans seuil, comme une région sans noyau
            # (« Too many bins for data range »)
            if t_.sum() > 50 and np.ptp(H[r.slice][t_]) > 1e-3:
                seuils[r.label] = float(threshold_otsu(H[r.slice][t_]))
        if seuils:
            plancher = 0.5 * (ref_lame["seuil_hc"] if ref_lame is not None and np.isfinite(ref_lame.get("seuil_hc", np.nan))
                              else float(np.median(list(seuils.values()))))
            lut = np.full(labels.max() + 1, np.inf)
            for k_, v_ in seuils.items():
                lut[k_] = max(v_, plancher)
            nm_r = cv2.morphologyEx(((H > lut[labels]) & ~rouge & (labels > 0)).astype(np.uint8),
                                    cv2.MORPH_CLOSE, _disque(1.0, mpp)) > 0
            nm = nm | (ndi.binary_fill_holes(nm_r) & (labels > 0))
    a2 = mpp ** 2
    lab_n = lab_(nm, connectivity=2) if noyaux is None else np.unique(noyaux, return_inverse=True)[1].reshape(H.shape)  # 1 à n sans trou
    nm = lab_n > 0
    rp = _props_noyaux(lab_n, H)                  # même calcul que morpho (bincount), ~1/3 du temps
    if rp is not None:
        na, hm, ecc = rp["aire"] * a2, rp["hm"], rp["ecc"]
        cen = np.stack([rp["cy"], rp["cx"]], 1)
    else:
        na = hm = ecc = np.zeros(0); cen = np.zeros((0, 2), int)
    lab_noy = labels[cen[:, 0], cen[:, 1]] if len(cen) else np.zeros(0, int)
    noy = (na >= NOY[0]) & (na <= NOY[1])
    amas = na > AMAS
    med = float(np.median(na[noy])) if noy.any() else 40.0
    # solidité seulement pour les noyaux qui la lisent (nv d'un superpixel, gros noyaux du chevauchement)
    sol = np.full(len(na), np.nan)
    besoin = (lab_noy > 0) & (noy | (na > 2 * med))
    if besoin.any():
        sol[besoin] = _solidite(lab_n, np.flatnonzero(besoin) + 1)
    poids = np.where(amas, na / med, noy.astype(float))
    hm_med = float(np.median(hm[noy])) if noy.any() else np.inf
    frag = (na >= FRAG_UM2[0]) & (na <= FRAG_UM2[1]) & (hm > hm_med)
    # pigment brun (méconium, hémosidérine) : masque, part péri-nucléaire, cellules bordées de brun, grains
    lab_c = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    L_, a_, b_ = lab_c[..., 0] * (100 / 255), lab_c[..., 1] - 128, lab_c[..., 2] - 128
    brun = ((b_ >= BRUN_B) & (np.degrees(np.arctan2(b_, a_)) >= BRUN_TEINTE)
            & (L_ <= np.median(L_[tissu]) - BRUN_DL) & tissu & ~rouge)
    pres = (cv2.distanceTransform((~nm).astype(np.uint8), cv2.DIST_L2, 5) * mpp <= BRUN_PERI_UM) if nm.any() else np.zeros(nm.shape, bool)
    r_px = max(1, int(round(BRUN_PERI_UM / mpp)))
    brun_pres = cv2.dilate(brun.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1,) * 2)) > 0
    n_brun = np.zeros(lab_n.max() + 1, bool)
    n_brun[np.unique(lab_n[brun_pres & (lab_n > 0)])] = True
    cell_brune = n_brun[1:len(na) + 1] & noy if len(na) else np.zeros(0, bool)     # noyau isolé bordé de brun
    # noyau « géant » couvert de pigment (grain de méconium / formol plein et rond) : pas un noyau
    n_pig = (np.bincount(lab_n[brun & (lab_n > 0)], minlength=lab_n.max() + 1)[1:len(na) + 1]
             / np.maximum(rp["aire"], 1)) > 0.1 if rp is not None else np.zeros(0, bool)
    rb = regionprops(lab_(brun, connectivity=2))
    tb_a = np.array([r.area for r in rb]) * a2
    tb_lab = np.array([labels[int(r.centroid[0]), int(r.centroid[1])] for r in rb], int)
    tb_ok = tb_a >= BRUN_TACHE_UM2
    rv = regionprops(lab_(vx, connectivity=2))
    va = np.array([r.area for r in rv]) * a2
    lab_vx = np.array([labels[int(r.centroid[0]), int(r.centroid[1])] for r in rv], int)
    t_med = float(np.median(T[tissu]))
    cnt = np.zeros(H.shape, np.float32)
    np.add.at(cnt, (cen[noy | amas, 0], cen[noy | amas, 1]), poids[noy | amas])
    k = max(1, int(round(20 / mpp)))
    hot = cv2.boxFilter(cnt, -1, (k, k), normalize=False)
    out = {}
    for r in regionprops(labels):
        sl, o = r.slice, labels[r.slice] == r.label
        if o.sum() < 50:
            continue
        f = couleur(norm, img[sl], o, mpp=mpp, d={k_: v_[sl] for k_, v_ in d.items() if getattr(v_, "shape", ())[:2] == H.shape},   # une décomposition par tuile
                    rouge=rouge[sl])                                                       # hématies : règle de la lame
        aire = o.sum() * a2
        t = lab_noy == r.label
        nv = t & noy
        f["dens_noyaux"] = float(1000 * poids[t & (noy | amas)].sum() / aire)
        f["noyau_aire_p50"] = float(np.median(na[nv])) if nv.any() else 0.0
        f["noyau_aire_ec"] = float(na[nv].std()) if nv.any() else 0.0
        f["nx_aire_cv"] = float(na[nv].std() / na[nv].mean()) if nv.sum() > 2 else 0.0
        # queue nucléaire : une médiane ne voit pas quelques noyaux géants épars dans 90 µm
        gt = t & (na >= GEANT_REL * med) & (na <= GEANT_MAX_UM2) & (sol >= GEANT_SOL) & ~n_pig
        f["noyau_aire_p95"] = float(np.percentile(na[nv | gt], 95)) if (nv | gt).any() else 0.0
        f["dens_noyaux_geants"] = float(1000 * gt.sum() / aire)
        f["nx_solidite_med"] = float(np.median(sol[nv])) if nv.any() else 1.0
        f["nx_excentricite_med"] = float(np.median(ecc[nv])) if nv.any() else 0.0
        f["nx_H_moy"] = float(np.median(hm[nv])) if nv.any() else 0.0
        f["dens_petits_ronds_sombres"] = float(1000 * (nv & (na >= 20) & (na <= 45) & (ecc < 0.6) & (hm > hm_med)).sum() / aire)
        f["dens_allonges"] = float(1000 * (nv & (ecc > 0.85)).sum() / aire)
        f["dens_fragments"] = float(1000 * (t & frag).sum() / aire)
        f["part_fragments"] = float((t & frag).sum() / max((t & frag).sum() + nv.sum(), 1))
        f["part_chevauchement"] = float((t & (na > 2 * med) & (sol < 0.8)).sum() / max((t & (noy | amas)).sum(), 1))
        f["n_taches_H_intenses"] = int((t & (hm > 2 * hm_med) & (na > 5)).sum()) if np.isfinite(hm_med) else 0
        pts = cen[t & (noy | amas)] * mpp
        if len(pts) >= 4:
            f["clark_evans"] = float(cKDTree(pts).query(pts, 2)[0][:, 1].mean() / (0.5 / np.sqrt(len(pts) / aire)))
        else:
            f["clark_evans"] = 1.0
        f["hotspot_max"] = float(hot[sl][o].max())
        tv = lab_vx == r.label
        f["n_vx"] = int(tv.sum())
        f["dens_vx"] = float(1000 * tv.sum() / aire)
        f["ratio_vasc_stroma"] = float(vx[sl][o].sum() / max((o & ~vx[sl]).sum(), 1))
        f["vx_aire_max"] = float(va[tv].max()) if tv.any() else 0.0
        f["vx_aire_ec"] = float(va[tv].std()) if tv.any() else 0.0
        f["rouge_extravasc"] = float((rouge[sl] & ~vx[sl])[o].mean())
        f["part_blanc"] = float(blanc[sl][o].mean())
        f["part_pale"] = float((T[sl] < 0.5 * t_med)[o].mean())
        f["E_ec"] = float(E[sl][o & ~blanc[sl]].std()) if (o & ~blanc[sl]).any() else 0.0
        bo = brun[sl] & o
        f["part_brun"] = float(bo.mean() / max(o.mean(), 1e-9)) if o.any() else 0.0
        f["part_brun_peri"] = float((bo & pres[sl]).sum() / bo.sum()) if bo.any() else 0.0
        f["dens_cellules_brunes"] = float(1000 * (t & cell_brune).sum() / aire)
        tt = (tb_lab == r.label) & tb_ok
        f["n_taches_brunes"] = int(tt.sum())
        f["tache_brune_aire_p50"] = float(np.median(tb_a[tt])) if tt.any() else 0.0
        out[r.label] = f
    return out


VOISIN_UM, CONTACT_UM, DENS_R_UM = 20.0, 2.0, 100.0   # voisin = écart ≤ 20 µm ; contact ≤ 2 µm ; disque de densité


def _densifier(c, pas):
    """Contour fermé (k, 2) en µm rééchantillonné à ≤ `pas` µm (les contours U-Net sont à ~3–20 µm)."""
    c = np.vstack([c, c[:1]])
    out = []
    for a, b in zip(c[:-1], c[1:]):
        n = max(1, int(np.ceil(np.hypot(*(b - a)) / pas)))
        out.append(a + (b - a) * np.arange(n)[:, None] / n)
    return np.vstack(out)


def voisinage(contours_um, champs=None, cibles=None):
    """Voisinage (fiche §2.9) de toutes les villosités ENTIÈRES d'une lame, géométrie seule.
    contours_um : liste de contours (k, 2) en µm (même repère) ; champs : id de champ par villosité
    (voisins cherchés dans le même champ ; None = un seul) ; cibles : indices à décrire (None = toutes ;
    les autres servent seulement de voisines). Renvoie une liste de dicts (None hors cibles) :
      voisins_n            villosités à ≤ 20 µm (contour à contour)
      dist_ppv             distance au plus proche voisin, contour à contour (µm)
      part_contact_villo   part du contour à ≤ 2 µm d'une autre villosité (agglutination)
      cv_aire_voisinage    CV des aires de la villosité et de ses voisins (maturation hétérogène)
      densite_locale       part d'un disque de 100 µm autour du centre couverte de villosités
      dist_bord_champ      distance du centre au bord du champ observé : COVARIABLE (près du bord,
                           les voisins coupés n'ont pas été extraits → sous-comptés)
    ponytail: densité par échantillonnage d'une grille de 2 µm dans le disque, bornée au cadre du champ."""
    from matplotlib.path import Path as MPath
    from scipy.spatial import cKDTree
    n = len(contours_um)
    champs = np.zeros(n, int) if champs is None else np.asarray(champs)
    cibles = set(range(n)) if cibles is None else set(cibles)
    # seulement les villosités des champs qui portent une cible : une part de lame entière (nuit) n'a pas
    # à densifier les 37 000 contours de la lame (134 s par part, profil 2026-10-13)
    utiles = set(np.flatnonzero(np.isin(champs, champs[sorted(cibles)])).tolist()) if cibles else set()
    C = [_densifier(np.asarray(c, float), 1.0) if i in utiles else None for i, c in enumerate(contours_um)]
    aires = np.array([0.5 * abs(np.dot(c[:, 0], np.roll(c[:, 1], 1)) - np.dot(c[:, 1], np.roll(c[:, 0], 1)))
                      if i in utiles else 0.0 for i, c in enumerate(map(lambda c: np.asarray(c, float), contours_um))])
    centres = np.array([c.mean(0) if c is not None else (np.nan, np.nan) for c in C])
    out = [None] * n
    for ch in np.unique(champs):
        idx = np.flatnonzero(champs == ch)
        if not cibles & set(idx.tolist()):
            continue
        lo = np.min([C[i].min(0) for i in idx], 0); hi = np.max([C[i].max(0) for i in idx], 0)
        arbres = {i: cKDTree(C[i]) for i in idx}
        chemins = {i: MPath(C[i]) for i in idx}   # ponytail: construits pour tout le champ
        for i in (k for k in idx if k in cibles):
            d_min, vois, contact = np.inf, [], np.zeros(len(C[i]), bool)
            for j in idx:
                if j == i or np.any(C[j].min(0) - C[i].max(0) > VOISIN_UM) or np.any(C[i].min(0) - C[j].max(0) > VOISIN_UM):
                    continue
                dd_, _ = arbres[j].query(C[i])
                d_min = min(d_min, dd_.min())
                contact |= dd_ <= CONTACT_UM
                if dd_.min() <= VOISIN_UM:
                    vois.append(j)
            g = np.arange(-DENS_R_UM, DENS_R_UM + 1e-9, 2.0)
            gx, gy = np.meshgrid(g, g)
            q = np.stack([gx.ravel(), gy.ravel()], 1) + centres[i]
            q = q[(np.hypot(*(q - centres[i]).T) <= DENS_R_UM) & np.all(q >= lo, 1) & np.all(q <= hi, 1)]
            proches = [j for j in idx if np.hypot(*(centres[j] - centres[i])) < DENS_R_UM + np.sqrt(aires[j])]
            dedans = np.zeros(len(q), bool)
            for j in proches:                      # seuls les points de la boîte de j peuvent être dedans
                b = np.all(q >= C[j].min(0), 1) & np.all(q <= C[j].max(0), 1)
                if b.any():
                    dedans[b] |= chemins[j].contains_points(q[b])
            a = aires[[i] + vois]
            out[i] = {"voisins_n": len(vois), "dist_ppv": float(d_min) if np.isfinite(d_min) else 2 * DENS_R_UM,
                      "part_contact_villo": float(contact.mean()),
                      "cv_aire_voisinage": float(a.std() / a.mean()) if len(a) > 1 else 0.0,
                      "densite_locale": float(dedans.mean()) if len(q) else 0.0,
                      "dist_bord_champ": float(min((centres[i] - lo).min(), (hi - centres[i]).min()))}
    return out


# dimensions à concaténer aux vecteurs d'un encodeur (celles qu'un ViT prédit mal). Covariables techniques exclues.
GREFFE = ("ratio_vasc_stroma", "rouge_extravasc", "stroma_dens_noyaux", "dens_petits_ronds_sombres",
          "dens_fragments", "part_fragments", "taches_H_part", "HsurE", "K_p90", "Kdir_r", "Kdir_b",
          "part_contact_villo", "dist_ppv", "ext_dens_noyaux", "cv_aire_voisinage")
# sous-ensemble reproductible entre deux scanners (ICC ≥ 0,5) + géométrie (non testée)
GREFFE_ROBUSTE = ("ratio_vasc_stroma", "stroma_dens_noyaux", "dens_fragments", "part_fragments", "taches_H_part",
                  "HsurE", "part_contact_villo", "dist_ppv", "ext_dens_noyaux", "cv_aire_voisinage")


def d4v21(V, D, mu, sd, part=0.25):
    """Vecteur greffé = [encodeur normalisé L2 | dimensions greffées centrées-réduites × β]. V (n, 384)
    de l'encodeur, D (n, k) dans l'ordre de GREFFE(_ROBUSTE), mu / sd de centrage-réduction (apprentissage).
    β donne au bloc greffé la part `part` de la variance totale. ponytail: log1p non appliqué — les
    dimensions à queue lourde (densités) pèsent par leurs extrêmes ; à faire si une sonde le demande."""
    Vn = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    Z = np.clip((D - mu) / np.where(sd > 0, sd, 1.0), -5, 5)
    var_v = Vn.var(0).sum()
    beta = np.sqrt(part / (1 - part) * var_v / max(Z.shape[1], 1))
    return np.hstack([Vn, beta * Z])


# dimensions rapportées à la médiane de la lame (fantôme H / noyaux, hyperchromasie, macération)
REL_LAME = ("H_p50", "H_p90", "E_p50", "T_p50", "nx_H_moy", "stroma_dens_noyaux", "troph_dens_noyaux", "dens_vx")


def rel_lame(X, lames, noms, cols=REL_LAME):
    """Rapports à la lame (fiche §2.7, dim2 §6) : chaque dimension de `cols` divisée par sa médiane sur
    toutes les villosités de SA lame (aucune étiquette). X (n, d) dans l'ordre `noms`, lames (n,).
    Renvoie (X_rel, noms_rel) : fantôme = rapport bas, hyperchromasie = rapport haut.
    N'apporte rien DANS une lame (même ordre que la dimension brute) : sert à comparer ENTRE lames."""
    lames = np.asarray(lames)
    j = [noms.index(c) for c in cols if c in noms]
    R = np.zeros((len(X), len(j)))
    for l in np.unique(lames):
        t = lames == l
        med = np.median(X[t][:, j], 0)
        R[t] = X[t][:, j] / np.where(np.abs(med) > 1e-9, med, 1.0)
    return R, [f"{noms[k]}_rel_lame" for k in j]


def _demo():
    S = np.column_stack([[0.65, 0.70, 0.29], [0.09, 0.99, 0.11], [0.10, 0.21, 0.97]])
    S /= np.linalg.norm(S, axis=0)
    I0 = np.array([240., 240., 240.])
    norm = chroma.CHROMA({"I0": I0.tolist(), "stats": {"mu": [0.] * 3, "sigma": [1.] * 3},
                          "stain_vectors": dict(zip("HES", S.T.tolist()))})

    def patch(od_vec, n=16):
        return np.clip(I0 * 10.0 ** (-np.tile(od_vec, (n, n, 1))), 0, 255).astype(np.uint8)

    # H pur → H_p50 ≈ 0,8, E nul ; damier H (cases de 4 px, mpp 1 : décalage 4 µm = case opposée)
    # plus contrasté qu'un aplat ; masque respecté
    f = couleur(norm, patch(0.8 * S[:, 0]), I0=I0)
    assert len(f) == 23
    assert abs(f["H_p50"] - 0.8) < 0.05 and f["E_p90"] < 0.02, f"H pur : {f['H_p50']:.3f}"
    dam = np.where(((np.indices((16, 16)) // 4).sum(0) % 2)[..., None], patch(0.9 * S[:, 0]), patch(0.1 * S[:, 0]))
    assert couleur(norm, dam, I0=I0, mpp=1.0)["H_glcm_contraste_4um"] > 10 * (f["H_glcm_contraste_4um"] + 0.1)
    moitie = np.concatenate([patch(0.8 * S[:, 0])[:, :8], patch(0.8 * S[:, 2])[:, 8:]], 1)
    mk = np.zeros((16, 16), bool); mk[:, :8] = True
    assert couleur(norm, moitie, mk, I0=I0)["S_p90"] < 0.02, "masque ignoré"
    # safran hors hématies : moitié collagène (S 0,3), moitié hématies -> S_p90 = celui du collagène ;
    # région toute en hématies -> S à 0 (a572c2b2813c)
    col = patch(0.3 * S[:, 2]); hem = np.full((16, 16, 3), (200, 60, 50), np.uint8)
    mixte = np.concatenate([col[:, :8], hem[:, 8:]], 1)
    f_m, f_c = couleur(norm, mixte, I0=I0), couleur(norm, col, I0=I0)
    assert abs(f_m["S_p90"] - f_c["S_p90"]) < 0.02, f"hématies dans S : {f_m['S_p90']:.3f} contre {f_c['S_p90']:.3f}"
    assert couleur(norm, hem, I0=I0)["S_p50"] == 0.0, "région de sang : S doit valoir 0"
    # morpho : disque de stroma E (r 40 px) dans un fond blanc, 2 lumières rouges fermées (vaisseaux)
    #   et 6 noyaux H ; une encoche → concavité ; du rouge à cheval sur le bord (< 20 µm² dedans) n'en est pas un
    n = 120
    yy, xx = np.indices((n, n))
    od = np.zeros((n, n, 3))
    disq = (yy - 60) ** 2 + (xx - 60) ** 2 < 40 ** 2
    disq &= ~((yy > 55) & (yy < 65) & (xx > 88))                # encoche de 10 px ≈ 5 µm
    od[disq] = 0.3 * S[:, 1]
    img = np.clip(I0 * 10.0 ** -od, 0, 255).astype(np.uint8)
    for cy_, cx_ in ((45, 45), (75, 70)):
        img[(yy - cy_) ** 2 + (xx - cx_) ** 2 < 6 ** 2] = (200, 60, 50)   # hématies
    for cy_, cx_ in ((35, 70), (50, 80), (65, 40), (80, 50), (40, 55), (70, 85)):
        img[(yy - cy_) ** 2 + (xx - cx_) ** 2 < 5 ** 2] = np.clip(I0 * 10.0 ** -(0.9 * S[:, 0]), 0, 255).astype(np.uint8)
    img[(yy - 60) ** 2 + (xx - 22) ** 2 < 5 ** 2] = (200, 60, 50)   # à cheval sur le bord
    mo = morpho(norm, img, disq, I0=I0, mpp=0.5)
    assert mo["n_vx"] == 2, f"vaisseaux : {mo['n_vx']} au lieu de 2"
    assert mo["n_concavites"] >= 1, "encoche non vue"
    assert 25 < mo["feret_max"] < 45 and mo["stroma_dens_noyaux"] > 0, mo
    # voisinage : 3 carrés de 20 µm en ligne, écarts 1 µm puis 30 µm → le milieu touche le 1er seulement
    sq = lambda x0: np.array([[x0, 0], [x0 + 20, 0], [x0 + 20, 20], [x0, 20]], float)
    vo = voisinage([sq(0), sq(21), sq(71)])
    assert vo[1]["voisins_n"] == 1 and abs(vo[1]["dist_ppv"] - 1) < 0.2 and vo[2]["voisins_n"] == 0, vo
    assert vo[0]["part_contact_villo"] > 0.15 and vo[2]["part_contact_villo"] == 0, vo
    Vg = d4v21(np.random.default_rng(1).normal(size=(50, 384)), np.random.default_rng(2).normal(size=(50, 4)),
               np.zeros(4), np.ones(4), part=0.25)
    pv = Vg[:, 384:].var(0).sum() / Vg.var(0).sum()
    assert Vg.shape == (50, 388) and abs(pv - 0.25) < 0.08, f"part du bloc greffé {pv:.2f}"
    # regions : deux moitiés d'une tuile, noyaux à gauche seulement
    tu = np.clip(I0 * 10.0 ** -np.tile(0.3 * S[:, 1], (64, 64, 1)), 0, 255).astype(np.uint8)
    yy, xx = np.indices((64, 64))
    for cy_, cx_ in ((15, 10), (40, 12), (25, 20), (50, 22)):
        tu[(yy - cy_) ** 2 + (xx - cx_) ** 2 < 5 ** 2] = np.clip(I0 * 10.0 ** -(0.9 * S[:, 0]), 0, 255).astype(np.uint8)
    lb = np.where(xx < 32, 1, 2)
    rg = regions(norm, tu, lb, mpp=0.5, I0=I0)
    assert rg[1]["dens_noyaux"] > 0 and rg[2]["dens_noyaux"] == 0, (rg[1]["dens_noyaux"], rg[2]["dens_noyaux"])
    assert rg[1]["dens_noyaux_geants"] == 0, "noyaux normaux comptés géants"
    # un noyau géant (Ø 12 µm, ~5 × l'aire des autres) parmi 6 normaux : vu par la queue, pas par la médiane
    tg = np.clip(I0 * 10.0 ** -np.tile(0.3 * S[:, 1], (96, 96, 1)), 0, 255).astype(np.uint8)
    yy, xx = np.indices((96, 96))
    for cy_, cx_, r_ in ((15, 15, 5), (15, 45, 5), (15, 80, 5), (80, 15, 5), (80, 45, 5), (80, 80, 5), (48, 48, 12)):
        tg[(yy - cy_) ** 2 + (xx - cx_) ** 2 < r_ ** 2] = np.clip(I0 * 10.0 ** -(0.9 * S[:, 0]), 0, 255).astype(np.uint8)
    g1 = regions(norm, tg, np.ones((96, 96), int), mpp=0.5, I0=I0)[1]
    assert g1["dens_noyaux_geants"] > 0 and g1["noyau_aire_p95"] > 3 * g1["noyau_aire_p50"], g1
    R, nr = rel_lame(np.array([[1.0], [3.0], [5.0], [10.0]]), ["a", "a", "a", "b"], ["H_p50"])
    assert np.allclose(R.ravel(), [1 / 3, 1, 5 / 3, 1]) and nr == ["H_p50_rel_lame"], "rel_lame"
    print("dims_determ _demo OK — 23 dims couleur, texture, masque ; morpho (vaisseaux, encoche, noyaux) ; voisinage ; rel_lame ; d4v21 ; regions")


if __name__ == "__main__":
    _demo()
