"""DimDet, zones du placenta (v0.1, 22/12/2026) : les mesures par compartiment, sur les compartiments de l'organe et non sur ceux de
compartiments.carte (vide / cellulaire / fibreux / amorphe, réglés sur GTEx, qui ne connaissent pas la villosité).

Entrée : carte des villosités (étiquettes ; 0 = dehors ; < 0 = villosité voisine à ignorer, ni mesurée ni intervilleux ; à fournir par une segmentation).
Zones : intervilleux (hors villosités) ; et dans chaque villosité :
  vaisseau (capillaire plein : hématies fermées à 1 µm, ≥ 20 µm², règle de dims_determ.morpho ; un vide sans hématies n'en est
    pas un) ; trophoblaste (liseré de LISERE_UM sous le bord) ; stroma (le reste).
Contours supposés ~3 µm en dedans du vrai bord (dims_determ.BORD_UM) : chaque villosité est élargie d'autant.
ref_rouge : couleur du stroma de la LAME (reference_rouge) ; sans elle, la règle des hématies, absolue, prend le stroma des lames
très éosinophiles pour des vaisseaux.
Dimensions (NaN si la zone couvre moins de MIN_PART de l'image) :
  pla_<zone>_part (intervilleux : part de l'image ; les autres : part des villosités) ;
  <zone>__<dim> : les 54 DimDet de dims_determ.regions ; ctxk_<zone>_<mesure> : noyaux de noyaux.py par zone ;
  pla_<zone>_pigment_mm2 : cellules pigmentées par mm² (pigment.py, x20 et x40) ;
  pla_arc_p50, pla_arc_p10 : part du contour qui a un noyau à ≤ ARC_UM, par villosité : syncytium continu, ou nu ;
  pla_noyaux_tangents_cos2 : axe des noyaux allongés du liseré contre le contour, +1 couchés le long du bord (syncytium).
Une image d'une seule villosité donne les dims par villosité ; une tuile, celles de ses villosités ensemble.
Hors de dims_tuile.FAMILLES : il faut la carte des villosités. µm/px ≤ 1. Contrôle : python test_placenta.py (zones, sens, D4).
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import expand_labels

import dims_determ as DD
import noyaux as NX
import pigment as PG
from compartiments import noms_regions
from noyaux_contexte import ALLONGE, MESURES_K, MESURES_K20, _axe2, par_zone
from semis import etiquettes_noyaux, mesures_noyaux

ZONES = {1: "intervilleux", 2: "vaisseau", 3: "trophoblaste", 4: "stroma"}
LISERE_UM, ARC_UM, MIN_PART = 8.0, 8.0, 0.01


def noms():
    return ([f"pla_{z}_part" for z in ZONES.values()] + [f"pla_{z}_pigment_mm2" for z in ZONES.values()]
            + ["pla_arc_p50", "pla_arc_p10", "pla_noyaux_tangents_cos2"]
            + [f"ctxk_{z}_{m}" for z in ZONES.values() for m in MESURES_K + MESURES_K20]
            + [f"{z}__{n}" for z in ZONES.values() for n in noms_regions()])


def reference_rouge(images, villosites, mpp):
    """-> {"GR", "BR", "R"} médians du cœur (≥ 6 µm du contour) des villosités d'une lame, hors blanc et hors hématies évidentes."""
    px = []
    for im, V in zip(images, villosites):
        x = im[(ndi.distance_transform_edt(np.asarray(V) > 0) * mpp >= DD.COEUR_UM) & (im.min(-1) < 235)].astype(float)[::7]
        px.append(x)
    x = np.concatenate(px) if px else np.zeros((0, 3))
    if len(x) < 200:
        return None
    gr, br = x[:, 1] / (x[:, 0] + 1e-6), x[:, 2] / (x[:, 0] + 1e-6)
    k = br >= np.percentile(br, 30)                           # hématies et safran : peu de bleu ; le stroma est au-dessus
    return {"GR": float(np.median(gr[k])), "BR": float(np.median(br[k])), "R": float(np.median(x[k, 0]))}


def carte(img, mpp, villosites, ref_rouge=None):
    """-> (zones (h, w), distance au bord en µm dans les villosités, villosités élargies au vrai bord). Deux villosités jointives
    ont chacune leur bord."""
    V = np.asarray(villosites)
    V = expand_labels(np.where(V < 0, V.max() + 1, V), DD.BORD_UM / mpp) if (V != 0).any() else V
    voisine = (V == np.asarray(villosites).max() + 1) if (np.asarray(villosites) < 0).any() else np.zeros(V.shape, bool)
    V = np.where(voisine, -1, V)
    p = np.pad(V, 1, mode="edge")                             # le bord de l'image n'est pas un contour
    c = p[1:-1, 1:-1]
    dedans = (V > 0) & (p[:-2, 1:-1] == c) & (p[2:, 1:-1] == c) & (p[1:-1, :-2] == c) & (p[1:-1, 2:] == c)
    dist = ndi.distance_transform_edt(dedans) * mpp if not dedans.all() else np.full(V.shape, np.inf)
    Z = np.where(V > 0, np.where(dist <= LISERE_UM, 3, 4), 1).astype(np.int32)
    sang = DD.masque_hematies(img, ref_rouge) & (V > 0)
    lv, _ = ndi.label(ndi.binary_closing(sang, structure=DD._disque(DD.VX_FERME_UM, mpp) > 0) & (V > 0))
    gros = np.bincount(lv.ravel()) * mpp * mpp >= DD.VX_MIN_UM2
    gros[0] = False
    Z[gros[lv]] = 2
    Z[V < 0] = 0
    return Z, dist, V


def placenta(norm, img, mpp, villosites, I0=None, d=None, ref_lame=None, ref_rouge=None):
    f = {n: np.nan for n in noms()}
    if mpp > 1.0:
        return f
    d = norm.decompose(img, I0) if d is None else d
    Z, dist, V = carte(img, mpp, villosites, ref_rouge)
    n_v = max(int((V > 0).sum()), 1)
    part = {k: float((Z == k).sum()) / (Z.size if k == 1 else n_v) for k in ZONES}
    for k, z in ZONES.items():
        f[f"pla_{z}_part"] = part[k] if k == 1 or (V > 0).any() else np.nan
    aire = {k: (Z == k).sum() * mpp * mpp / 1e6 for k in ZONES}
    lu = [k for k in ZONES if (Z == k).mean() >= MIN_PART]
    if lu:
        for k, v in DD.regions(norm, img, np.where(np.isin(Z, lu), Z, 0), mpp=mpp, I0=I0, d=d,
                               noyaux=etiquettes_noyaux(norm, img, mpp, I0, d, ref_lame)[0]).items():
            f.update({f"{ZONES[k]}__{n}": float(x) for n, x in v.items()})
    lab, _ = etiquettes_noyaux(norm, img, mpp, I0, d, ref_lame)
    m = mesures_noyaux(norm, img, mpp, I0, d, ref_lame)
    if len(m["id"]):
        cen = np.array(ndi.center_of_mass(np.ones_like(lab), lab, m["id"].astype(int))).reshape(-1, 2)
        ci = np.clip(np.rint(cen).astype(int), 0, np.array(lab.shape) - 1)
        kn = Z[ci[:, 0], ci[:, 1]]
        f.update(par_zone(Z, ZONES, kn, m, NX.types(m), mpp, MIN_PART))
        if mpp <= PG.MPP_MAX:
            pg = PG.cellules(norm, img, mpp, I0, d, ref_lame)[0]
            f.update({f"pla_{ZONES[k]}_pigment_mm2": float((pg & (kn == k)).sum() / aire[k]) for k in lu})
        s = (kn == 3) & (m["ar"] >= ALLONGE) & (np.asarray(dist)[ci[:, 0], ci[:, 1]] > 0)
        if s.sum() >= 3:                                      # normale au contour = gradient de la distance ; tangents : +1
            g = np.stack(np.gradient(ndi.gaussian_filter(np.minimum(dist, 4 * LISERE_UM), max(1.0, 1 / mpp))), -1)[ci[s, 0], ci[s, 1]]
            ok = np.hypot(*g.T) > 1e-6
            if ok.sum() >= 3:
                n2 = np.exp(2j * np.arctan2(g[ok, 0], g[ok, 1]))
                f["pla_noyaux_tangents_cos2"] = float(-np.real(_axe2(m["orient"][s][ok]) * np.conj(n2)).mean())
    contour = (V > 0) & (dist <= 0)
    if contour.any():
        pres = ndi.distance_transform_edt(lab == 0) * mpp <= ARC_UM if lab.max() else np.zeros(V.shape, bool)
        n = np.bincount(V[contour])
        a = np.bincount(V[contour], pres[contour])[n * mpp >= 30] / n[n * mpp >= 30]
        if len(a):
            f["pla_arc_p50"], f["pla_arc_p10"] = float(np.median(a)), float(np.percentile(a, 10))
    return f
