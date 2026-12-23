#!/usr/bin/env python3
"""Exemple : toutes les DimDet d'une tuile publique (cortex rénal, GTEx, H&E, 448 × 448 px à 0,5 µm/px).
Écrit sorties/exemple.csv (une ligne par dimension : famille, nom, valeur, raison si absente) et sorties/exemple_noyaux.png.
    python exemple.py
"""
import csv, json, time
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.segmentation import find_boundaries

import absences, dims_tuile, echelle, noyaux, semis

ICI = Path(__file__).parent
COULEURS = {"lympho": (0, 200, 255), "fusiforme": (0, 170, 0), "grand": (255, 140, 0)}


def main():
    cal = json.loads((ICI / "exemple/gtex_rein.json").read_text())
    img = np.asarray(Image.open(ICI / "exemple/gtex_rein.png").convert("RGB"))
    N, I0 = echelle.de_calib(cal)                                # concentrations à l'échelle commune
    mpp, ref = cal["mpp"], cal["ref_lame"] * N.gains[0]          # niveau nucléaire de la LAME, à la même échelle
    t0 = time.time(); d = N.decompose(img, I0); L = []
    for fam in dims_tuile.FAMILLES:                              # d garde les calculs partagés : une seule détection de noyaux
        L += [(fam, k, v) for k, v in dims_tuile.famille(fam, N, img, mpp, I0, d, ref).items()]
    dt = time.time() - t0
    pourquoi = absences.raisons(np.array([[v for *_, v in L]]), [k for _, k, _ in L], mpp, img.shape[0], N.safran)[0]
    codes = ("", "échelle", "canal", "compartiment", "objet")
    out = ICI / "sorties"; out.mkdir(exist_ok=True)
    with open(out / "exemple.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(("famille", "dimension", "valeur", "absente"))
        w.writerows((fam, k, "" if np.isnan(v) else f"{v:.6g}", codes[r]) for (fam, k, v), r in zip(L, pourquoi))
    lab, _ = semis.etiquettes_noyaux(N, img, mpp, I0, d, ref); m = semis.mesures_noyaux(N, img, mpp, I0, d, ref); ty = noyaux.types(m)
    c = np.full((lab.max() + 1, 3), (255, 230, 0), np.uint8)     # jaune : aucun type
    for k, v in COULEURS.items():
        c[np.asarray(m["id"], int)[ty[k]]] = v
    grand = np.repeat(np.repeat(lab, 2, 0), 2, 1); vue = np.repeat(np.repeat(img, 2, 0), 2, 1).copy()
    b = find_boundaries(grand, mode="inner"); vue[b] = c[grand[b]]
    Image.fromarray(vue).save(out / "exemple_noyaux.png")
    X = {k: v for _, k, v in L}
    print(f"{len(L)} dimensions, dont {sum(np.isfinite(v) for v in X.values())} mesurées sur cette tuile, en {dt:.1f} s ; {lab.max()} noyaux")
    for k in ("noy_dens", "noy_diam_p50", "noy_fusiforme_part", "comp_cellulaire_part", "comp_fibreux_part", "vide_vrai_part"):
        print(f"  {k:24s}{X[k]:10.3g}")
    return X


if __name__ == "__main__":
    X = main()
    assert len(X) == len(set(X)) and 800 < X["noy_dens"] < 6000 and 4 < X["noy_diam_p50"] < 9, "exemple inattendu"
