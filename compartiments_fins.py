"""DimDet « compartiments fins » (v0.1, recherche ; 20/12/2026) : subdiviser la carte grossière (compartiments.carte)
à pleine résolution. Le « vide » grossier mêlait lumières, graisse,
vaisseaux, mucus, fentes et stroma pâle ; la polarité des noyaux (noyaux_contexte) en était négative partout.

Carte fine (une étiquette par pixel, FINS) :
  vide franc (T lissé à 1 µm < T_FRANC), par composante :
    3 vaisseau   : hématies dans la composante (≥ 5 % de sa surface remplie), hématies comprises ; et tout amas
                   d'hématies ≥ 15 µm² hors vide (capillaire plein, sang) ;
    2 cloisonne  : ≥ 300 µm², séparée d'autres vides par des cloisons minces (≥ 50 % de son anneau de 3 µm à ≤ 4 µm
                   d'un autre vide), peu de noyaux autour (graisse, alvéoles) ;
    1 lumiere    : bande de 10 µm autour couverte à ≥ 15 % par des noyaux, dont moins de la moitié lymphocytaires
                   (épithélium ou endothélium bordant ; les noyaux d'un épithélium cylindrique sont à 5-10 µm du bord) ;
    4 fond       : le reste (hors tissu, fentes, grands vides touchant le bord du champ : ≥ 25 % du champ) ;
  tissu pâle (T_FRANC ≤ T lissé < 0,15) :
    5 myxoide    : H ≥ 0,05 et H / (H + E) ≥ 0,55, ouvert à 1 µm et à > 1 µm du vide franc (le liseré bleuté du bord
                   des vides est un effet du flou) : mucus, substance fondamentale myxoïde ;
    6 lache      : le reste (stroma lâche, œdème, cytoplasme clair) ;
  tissu (carte grossière) : 7 epithelial / 8 lymphoide (compartiment cellulaire, part lymphocytaire des noyaux lissée à
    10 µm ≥ ½), 9 fibreux, 10 amorphe.
Noyaux : semis.etiquettes_noyaux (détecteur noyaux.py), types de noyaux.types. x10 et plus fin (NaN à x5).

Dimensions : fin_part_<classe> (10) ; fin_<lumiere|cloisonne|vaisseau>_densite (par mm²) et _aire_med_um2 ;
fin_lumiere_bord_moy (couverture nucléaire moyenne de la bande des lumières) ; contacts en mm par mm² (bande de 2 µm) :
fin_contact_epithelial_lumiere, fin_contact_fibreux_vaisseau, fin_contact_lymphoide_epithelial.

Regard (planches GTEx x10 / x20, 20 patchs) : bons cas = petits canaux salivaires et mammaires, petit vaisseau
artériel, adipocytes cloisonnés, mucus des cellules caliciformes. Limites connues : fentes d'un stroma inflammatoire
bordées de noyaux prises pour des lumières ; épithéliums à petits noyaux sombres (thyroïde, prostate) pris pour du
lymphoïde (type « lympho » de noyaux.types) ; les lumières des tubes rénaux sont pâles (« lache »), pas franches.
Invariance D4 vérifiée par test_compartiments_fins.py.
"""
import numpy as np
from scipy import ndimage as ndi

import dims_determ as DD
import noyaux as NX
from compartiments import carte
from semis import etiquettes_noyaux, mesures_noyaux
from tampon import flou, lisse, matiere

FINS = {1: "lumiere", 2: "cloisonne", 3: "vaisseau", 4: "fond", 5: "myxoide", 6: "lache",
        7: "epithelial", 8: "lymphoide", 9: "fibreux", 10: "amorphe"}
T_FRANC, T_PALE, H_MYXO, HF_MYXO = 0.08, 0.15, 0.05, 0.55
BANDE_UM, BORD_MIN, CLOISON_UM, MINCE_MIN, CLOIS_AIRE, HEM_MIN, A_MIN, FOND_PART = 10.0, 0.15, 4.0, 0.5, 300.0, 0.05, 10.0, 0.25
SANG_UM2, CONTACT_UM = 15.0, 2.0
CONTACTS = (("epithelial", "lumiere"), ("fibreux", "vaisseau"), ("lymphoide", "epithelial"))


def noms():
    return ([f"fin_part_{c}" for c in FINS.values()]
            + [f"fin_{c}_{m}" for c in ("lumiere", "cloisonne", "vaisseau") for m in ("densite", "aire_med_um2")]
            + ["fin_lumiere_bord_moy"] + [f"fin_contact_{a}_{b}" for a, b in CONTACTS])


def carte_fine(norm, img, mpp, I0=None, d=None, ref_lame=None, infos=None):
    """-> carte fine (int32, étiquettes de FINS). infos (dict) reçoit par composante du vide franc : classe, aire µm²,
    couverture nucléaire de la bande."""
    d = norm.decompose(img, I0) if d is None else d
    cle = ("_fins", mpp, ref_lame)
    if cle in d:                                            # ponytail: cache dans d, noyaux_contexte la redemande
        if infos is not None:
            infos["composantes"] = d[("_fins_comp",) + cle[1:]]
        return d[cle]
    T, H, E = (np.asarray(d[c], float) for c in "THE")
    K = carte(norm, img, mpp, I0, d, ref_lame)
    s1 = max(0.7, 1.0 / mpp)
    Ts, hs, es = (lisse(x, s1, d) for x in (T, H, E))
    franc = lisse(np.asarray(matiere(d, mpp), float), s1, d) < T_FRANC
    pale = ~franc & (Ts < T_PALE)
    lab, tissu = etiquettes_noyaux(norm, img, mpp, I0, d, ref_lame)
    nm, lympho = lab > 0, np.zeros(lab.shape, bool)
    if lab.max():
        m = mesures_noyaux(norm, img, mpp, I0, d, ref_lame)
        if len(m["id"]):
            lut = np.zeros(lab.max() + 1, bool)
            lut[m["id"].astype(int)[NX.types(m)["lympho"]]] = True
            lympho = lut[lab]
    F = np.zeros(T.shape, np.int32)
    F[K == 2], F[K == 3], F[K == 4] = 7, 9, 10
    s10 = max(1.0, 10.0 / mpp)
    F[(K == 2) & (flou(lympho, s10) >= 0.5 * flou(nm, s10))] = 8
    F[pale] = 6
    myx = pale & (hs >= H_MYXO) & (hs / np.maximum(hs + es, 1e-6) >= HF_MYXO)
    myx = ndi.binary_opening(myx, iterations=max(1, int(round(1.0 / mpp)))) & (ndi.distance_transform_edt(~franc) * mpp > 1.0)
    F[myx] = 5
    rouge = DD.masque_hematies(img)
    cl, _ = ndi.label(franc)
    r3, r10, mg = (max(1, int(round(u / mpp))) for u in (3.0, BANDE_UM, 6.0))
    h, w = T.shape
    comp = []
    for l, sl0 in enumerate(ndi.find_objects(cl), 1):
        sl = tuple(slice(max(a.start - r10 - mg, 0), a.stop + r10 + mg) for a in sl0)
        mm = cl[sl] == l
        aire = mm.sum() * mpp * mpp
        if aire < A_MIN:
            F[sl][mm] = 4
            continue
        plein = ndi.binary_fill_holes(mm | (rouge[sl] & ndi.binary_dilation(mm, iterations=2)))
        hem = (rouge[sl] & plein).sum() / max(plein.sum(), 1)
        b10 = ndi.binary_dilation(mm, iterations=r10) & ~franc[sl]
        nb = (nm[sl] & b10).sum()
        bord = nb / max(b10.sum(), 1)
        part_lympho = (lympho[sl] & b10).sum() / max(nb, 1)
        an = ndi.binary_dilation(mm, iterations=r3) & ~franc[sl]
        autre = franc[sl] & ~mm
        mince = float((ndi.distance_transform_edt(~autre)[an] * mpp <= CLOISON_UM).mean()) if autre.any() and an.any() else 0.0
        touche = sl0[0].start == 0 or sl0[1].start == 0 or sl0[0].stop == h or sl0[1].stop == w
        if hem >= HEM_MIN:
            c = 3
        elif touche and mm.sum() >= FOND_PART * h * w:
            c = 4
        elif mince >= MINCE_MIN and bord < BORD_MIN and aire >= CLOIS_AIRE:
            c = 2
        elif bord >= BORD_MIN and part_lympho < 0.5:
            c = 1
        else:
            c = 4
        F[sl][mm | ((rouge[sl] & plein) if c == 3 else False)] = c
        comp.append((c, aire, bord))
    # amas d'hématies sans vide franc (capillaire plein, hémorragie) : « vaisseau » aussi (sang)
    rl, nr = ndi.label(rouge & (F != 3))
    if nr:
        taille = np.bincount(rl.ravel()) * mpp * mpp
        gros = taille >= SANG_UM2
        gros[0] = False
        F[gros[rl]] = 3
    if infos is not None:
        infos["composantes"] = comp
    d[cle], d[("_fins_comp",) + cle[1:]] = F, comp
    return F


def compartiments_fins(norm, img, mpp, I0=None, d=None, ref_lame=None):
    f = {n: np.nan for n in noms()}
    if mpp > 1.0:
        return f
    d = norm.decompose(img, I0) if d is None else d
    inf = {}
    F = carte_fine(norm, img, mpp, I0, d, ref_lame, infos=inf)
    h, w = F.shape
    aire_mm2 = h * w * (mpp / 1000) ** 2
    for k, c in FINS.items():
        f[f"fin_part_{c}"] = float((F == k).mean())
    comp = inf["composantes"]
    for k, c in ((1, "lumiere"), (2, "cloisonne"), (3, "vaisseau")):
        a = [x[1] for x in comp if x[0] == k]
        f[f"fin_{c}_densite"] = len(a) / aire_mm2
        if a:
            f[f"fin_{c}_aire_med_um2"] = float(np.median(a))
    b = [x[2] for x in comp if x[0] == 1]
    if b:
        f["fin_lumiere_bord_moy"] = float(np.mean(b))
    inv = {c: k for k, c in FINS.items()}
    for a, b_ in CONTACTS:                   # à 2 µm près : un liseré pâle sépare souvent le vide franc du tissu
        ka, kb = inv[a], inv[b_]
        if (F == ka).any() and (F == kb).any():
            pres = ndi.distance_transform_edt(F != ka) * mpp <= CONTACT_UM
            f[f"fin_contact_{a}_{b_}"] = float((pres & (F == kb)).sum() * mpp * mpp / CONTACT_UM / 1000 / aire_mm2)
        else:
            f[f"fin_contact_{a}_{b_}"] = 0.0
    return f
