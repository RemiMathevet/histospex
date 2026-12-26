"""Pourquoi une DimDet vaut NaN (22/12/2026). Quatre sens étaient confondus, alors qu'ils ne se traitent pas pareil :
  1 échelle      : la mesure n'existe pas à ce µm/px ou sur ce côté de tuile -> colonne à retirer du lot ;
  2 canal        : safran demandé à une lame H&E, ou lamelles (H&E seule) à une lame HES -> colonne à retirer pour ces lames ;
  3 compartiment : le compartiment couvre trop peu de la tuile -> absence informative (déjà dite par comp_<k>_part) ;
  4 objet        : rien à mesurer (pas de loge, trop peu de noyaux) -> absence informative (déjà dite par la densité).
    raisons(X, noms, mpp, cote, safran) -> int8, même forme que X (0 = mesurée)
Règles tirées des constantes des familles, vérifiées par test_absences.py (synthétique) et sur 2 654 tuiles réelles x20 et x10.
"""
import re

import numpy as np

import anneaux as AN
import cercles as CE
import compartiments as CO
import courbure as CB
import energie as EN
import globules as GL
import lamelles as LA
import pigment as PG
import tourbillons as TB

RAISONS = {0: "mesurée", 1: "échelle", 2: "canal", 3: "compartiment", 4: "objet"}
SAFRAN = re.compile(r"^(safran_|couronne_safran|pavage_safran|couplage_(HS|ES)|(energie|entropie|coherence|tourbillon|vortex|polarite)_S_|spectre_energie_S)")
X20 = re.compile(r"^noy_(chromatine|grain|objets|motte_unique|vesic|nucleole|halo|cyto|pale|hyperchrom_lame)|^ctxk_.*(chromatine|nucleole)|^marque_chromatine")
X10 = re.compile(r"^(noy_(?!dens$)|ctx|fin_(?!(lumiere|loge)_(cellulaire|fibreux|amorphe)_)|marque_|debris_|semis_(ronds|fusiformes|lymphos|x)_)")


def a_l_echelle(nom, mpp, cote):
    """La dimension existe-t-elle à mpp µm/px sur une tuile de cote px de petit côté ?"""
    n = nom.removeprefix("safran_")
    dans = lambda u, bas, part: bas <= u / mpp <= cote / part
    um = [float(x) for x in re.findall(r"_(\d+)um", n)]
    if n != "entropie_HES" and n.startswith(("energie_", "entropie_", "coherence_", "courbure_", "part_bend_", "couplage_", "polarite_")):
        r = re.search(r"_r(\d+)$", n)
        return dans(4.0 if "decalage" in n else um[0], 0.7, 8) and (r is None or dans(float(r[1]), 1, 8))
    if n.startswith("spectre_energie_"):
        return sum(dans(s, 0.7, 8) for s in EN.SIGMAS_UM if s <= EN.SPECTRE_MAX_UM) >= 2
    if n in ("vide_vrai_part", "matrice_homogene_part", "lache_texture_part", "nettete_globale"):
        return any(dans(s, 0.7, 8) for s in EN.SIGMAS_UM) and any(dans(r, 0.7, 8) for r in EN.RAYONS_ENT_UM)
    if n.startswith(("tourbillon_", "vortex_")):
        return dans(um[0], 6, 4) and dans(TB.RHOS_UM[0], 0.7, 8)
    if n in ("spiralite_med", "concentrique_part", "radial_part"):
        return any(a_l_echelle(f"vortex_E_{w:g}um_densite", mpp, cote) for w in TB.RAYONS_TOURB_UM)
    if n.startswith("defauts_"):
        return dans(TB.RHOS_UM[0], 0.7, 8)
    if n.startswith("pavage_"):
        return dans(um[0], 6, 2)
    if n.startswith("cercle_"):
        return dans(um[0], 4, 4) if um else sum(dans(r, 4, 4) for r in CE.RAYONS_UM) > 2
    if n == "fibres_part":
        return any(dans(r, 0.7, 8) for r in CB.RHOS_UM)
    if n == "persistance_um" or n.startswith("ondulation_"):
        return any(dans(r, 0.7, 8) for r in CB.RHOS_UM) and sum(dans(d, 1, 3) for d in CB.D_UM) >= 5
    if n.startswith("lamelles_"):
        return mpp <= LA.MPP_MAX
    if n == "concentricite_couches" or n.startswith(("blobs_", "anneaux_", "couronne_")):
        return dans(um[0], AN.R_MIN_PX, 1 / AN.R_MAX_FRAC) if um else any(dans(r, AN.R_MIN_PX, 1 / AN.R_MAX_FRAC) for r in AN.RAYONS_UM)
    if n.startswith("pigment_"):
        return mpp <= PG.MPP_MAX
    if n.startswith("globules_"):
        return mpp <= GL.MPP_MAX
    if n.startswith(("noy_mott", "debris_")) and n not in ("noy_motte_unique_part", "debris_hematies_part"):
        return mpp <= 0.3
    return mpp <= (0.5 if X20.search(n) else 1.0 if X10.search(n) else np.inf)


def raisons(X, noms, mpp, cote, safran=True):
    X, noms = np.atleast_2d(np.asarray(X, float)), list(noms)
    R = np.where(np.isfinite(X), 0, 4).astype(np.int8)
    for k in ("cellulaire", "fibreux", "amorphe"):
        j = [i for i, n in enumerate(noms) if n.startswith((f"{k}__", f"ctxk_{k}_"))]
        if j and f"comp_{k}_part" in noms:
            R[np.ix_(~(X[:, noms.index(f"comp_{k}_part")] >= CO.MIN_PART), j)] = 3
    for i, n in enumerate(noms):
        if not a_l_echelle(n, mpp, cote):
            R[:, i] = 1
        elif SAFRAN.match(n):
            R[~np.broadcast_to(np.asarray(safran, bool), len(X)), i] = 2
        elif n.startswith("lamelles_"):
            R[np.broadcast_to(np.asarray(safran, bool), len(X)), i] = 2
    return np.where(np.isfinite(X), 0, R).astype(np.int8)
