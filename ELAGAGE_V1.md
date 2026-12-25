# Élagage de la V1 (24 décembre 2026)

DimDet calcule 855 dimensions. La V1 en retient **720** par défaut. Le code des familles n'a pas changé : la V1 est une liste
(`dims_v1.csv`, lue par `dims_v1.py`), donc tout reste mesurable et réversible.

| Statut | Dims | Sort |
|---|---|---|
| `defaut` | 720 | la V1 |
| `un_scanner` | 46 | en option, pour un centre à un seul scanner |
| `grande_surface` | 23 | mises de côté, à reprendre sur de grandes tuiles |
| `retiree` | 66 | 34 peu reproductibles, 31 doublons, 1 presque jamais mesurable |

## Comment le tri a été fait

Aucune étiquette de lésion ou de type n'a servi à choisir.

- **Accord entre scanners** : corrélation de rang entre deux scanners sur les mêmes champs (PLISM à x10 et x20, et un jeu canin en H&E), après l'échelle
  commune CHROMA. Le meilleur des grossissements compte. Sous 0,70, la dim change avec le scanner.
- **Accord sur un même scan** : même mesure entre deux cadrages décalés de 8 µm. À partir de 0,90, la dim est reproductible chez un centre à un seul scanner.
- **Doublon** : corrélation de rang d'au moins 0,95 avec une autre dim, à la fois sur un jeu interne de lames HES et sur un corpus public (GTEx, TCGA). La plus
  stable des deux reste ; à stabilité voisine, la plus générale.

## Limites

- 218 dims de la liste par défaut n'ont pas pu être mesurées entre scanners.
- Les dims en option pourraient servir à un centre qui n'a qu'un seul scanner : leur utilité n'est pas démontrée.
- Les dims pour x40 (nucléole, chromatine, noyaux pâles) n'ont pas été jugées à ce grossissement.
- `Kdir_b` et `amorphe__Kdir_b` lisent une teinte résiduelle que CHROMA ne corrige pas : à manier avec prudence.

## Retirées : peu reproductibles, même sur un seul scan

| Dim | Ce qu’elle mesure | Accord entre scanners | Accord sur un même scan |
|---|---|---|---|
| `amorphe__hotspot_max` | dans le tissu amorphe : densité locale maximale de noyaux | 0,48 | 0,77 |
| `cellulaire__dens_fragments` | dans le tissu cellulaire : fragments nucléaires | 0,66 | 0,87 |
| `cellulaire__part_fragments` | dans le tissu cellulaire : fragments nucléaires | 0,67 | 0,87 |
| `fibreux__dens_fragments` | dans le tissu fibreux : fragments nucléaires | 0,56 | 0,84 |
| `fibreux__dens_petits_ronds_sombres` | dans le tissu fibreux : petits noyaux ronds très sombres | 0,54 | 0,78 |
| `fibreux__hotspot_max` | dans le tissu fibreux : densité locale maximale de noyaux | 0,47 | 0,63 |
| `fibreux__part_chevauchement` | dans le tissu fibreux : noyaux en amas ou chevauchants | 0,29 | 0,89 |
| `fibreux__part_fragments` | dans le tissu fibreux : fragments nucléaires | 0,55 | 0,81 |
| `fin_lumiere_aire_med_um2` | petites lumières : aire médiane | 0,53 | 0,88 |
| `fin_lumiere_bord_moy` | couverture nucléaire moyenne du bord des petites lumières | 0,51 | 0,85 |
| `ondulation_angle` | ondulation quasi périodique de l'orientation le long des structures (fibres sinusoïdales, travées anastomosées) | 0,67 | 0,87 |
| `ctx_polarite_lumiere_cos2` | axe des noyaux contre la direction du vide voisin | 0,43 | 0,88 |
| `obj_amorphe_aire_med_um2` | plages (amorphe) : aire médiane | 0,45 | 0,85 |
| `obj_amorphe_solidite_med` | plages (amorphe) : régularité du contour | 0,47 | 0,89 |
| `obj_cellulaire_allongement_med` | plages (cellulaire) : allongement médian | 0,44 | 0,88 |
| `obj_cellulaire_solidite_med` | plages (cellulaire) : régularité du contour | 0,29 | 0,80 |
| `pavage_clair_25um_allongement_med` | loges claires de 25 µm : allongement médian | 0,46 | 0,81 |
| `pavage_clair_25um_solidite_med` | loges claires de 25 µm : régularité du contour | 0,49 | 0,87 |
| `pavage_clair_25um_taille_cv` | loges claires de 25 µm : variation de taille | 0,33 | 0,87 |
| `pavage_clair_70um_allongement_med` | loges claires de 70 µm : allongement médian | 0,35 | 0,64 |
| `pavage_clair_70um_cloison_contraste_med` | loges claires de 70 µm : netteté des cloisons | 0,63 | 0,70 |
| `pavage_clair_8um_taille_cv` | loges claires de 8 µm : variation de taille | 0,38 | 0,89 |
| `pavage_eosine_25um_allongement_med` | loges roses de 25 µm : allongement médian | 0,25 | 0,58 |
| `pavage_eosine_25um_taille_cv` | loges roses de 25 µm : variation de taille | 0,38 | 0,82 |
| `pavage_eosine_70um_allongement_med` | loges roses de 70 µm : allongement médian | 0,38 | 0,78 |
| `pavage_eosine_70um_cloison_contraste_med` | loges roses de 70 µm : netteté des cloisons | 0,51 | 0,67 |
| `pavage_eosine_8um_allongement_med` | loges roses de 8 µm : allongement médian | 0,34 | 0,80 |
| `pavage_eosine_8um_taille_cv` | loges roses de 8 µm : variation de taille | 0,30 | 0,87 |
| `pavage_sombre_25um_allongement_med` | loges sombres de 25 µm : allongement médian | 0,33 | 0,59 |
| `pavage_sombre_25um_cloison_contraste_med` | loges sombres de 25 µm : netteté des cloisons | 0,54 | 0,81 |
| `pavage_sombre_25um_contiguite_med` | loges sombres de 25 µm : part du bord en contact avec une voisine | 0,54 | 0,89 |
| `concentrique_part` | part de tourbillons en cible (pelures) | 0,63 | 0,81 |
| `radial_part` | part de tourbillons en étoile | 0,53 | 0,73 |
| `spiralite_med` | caractère spiralé des tourbillons | 0,67 | 0,80 |

## Retirées : doublons

| Dim | Ce qu’elle mesure | Dim gardée à sa place |
|---|---|---|
| `amorphe__E_ec` | dans le tissu amorphe : écart-type de l'éosine | `E_ec` |
| `amorphe__E_glcm_contraste_4um` | dans le tissu amorphe : texture de l'éosine à 4 µm : contraste, homogénéité | `E_glcm_contraste_4um` |
| `amorphe__Kdir_r` | dans le tissu amorphe : direction couleur du résidu | `Kdir_r` |
| `amorphe__part_blanc` | dans le tissu amorphe : part de blanc (vides, lumières, fond) | `amorphe__part_pale` |
| `amorphe__part_fragments` | dans le tissu amorphe : fragments nucléaires | `amorphe__dens_fragments` |
| `amorphe__ratio_vasc_stroma` | dans le tissu amorphe : rapport vasculo-stromal | `ratio_vasc_stroma` |
| `cellulaire__hotspot_max` | dans le tissu cellulaire : densité locale maximale de noyaux | `hotspot_max` |
| `cellulaire__nx_H_moy` | dans le tissu cellulaire : intensité d'hématoxyline des noyaux (chromatisme) | `cellulaire__H_p90` |
| `cellulaire__part_brun_peri` | dans le tissu cellulaire : pigment brun : part, en périphérie, cellules chargées, taches | `cellulaire__part_brun` |
| `cellulaire__tache_brune_aire_p50` | dans le tissu cellulaire : pigment brun : part, en périphérie, cellules chargées, taches | `cellulaire__n_taches_brunes` |
| `fibreux__tache_brune_aire_p50` | dans le tissu fibreux : pigment brun : part, en périphérie, cellules chargées, taches | `fibreux__n_taches_brunes` |
| `fin_part_cloisonne` | part de surface : tissu cloisonné | `fin_cloisonne_densite` |
| `fin_part_epithelial` | part de surface : épithélium | `comp_cellulaire_part` |
| `fin_part_lumiere` | part de surface : lumières | `fin_lumiere_densite` |
| `fin_part_lymphoide` | part de surface : tissu lymphoïde | `fin_contact_lymphoide_epithelial` |
| `fin_part_vaisseau` | part de surface : vaisseaux | `ratio_vasc_stroma` |
| `couplage_HE_4um_r3` | accord hématoxyline / éosine à 4 µm, décalé de 3 µm | `couplage_HE_4um` |
| `couplage_HE_4um_r6` | accord hématoxyline / éosine à 4 µm, décalé de 6 µm | `couplage_HE_4um` |
| `energie_E_1um_p90` | énergie de l'éosine à 1 µm, zones les plus texturées | `E_glcm_contraste_4um` |
| `energie_H_1um_p90` | énergie de l'hématoxyline à 1 µm, zones les plus texturées | `H_glcm_contraste_4um` |
| `entropie_E_4um_p50` | désordre de l'éosine à 4 µm, médiane | `E_glcm_homog_4um` |
| `entropie_E_4um_p90` | désordre de l'éosine à 4 µm, zones les plus désordonnées | `E_glcm_contraste_4um` |
| `ctxk_amorphe_hyper_p50` | intensité médiane des noyaux dans le tissu amorphe | `noy_hyperchrom_p50` |
| `entoure_cellulaire_vide_part` | part des vides entourés de tissu cellulaire (glandes) | `glandes_densite` |
| `pavage_clair_25um_part` | loges claires de 25 µm : part de surface | `pavage_clair_25um_densite` |
| `pavage_clair_8um_part` | loges claires de 8 µm : part de surface | `pavage_clair_8um_densite` |
| `pavage_eosine_8um_part` | loges roses de 8 µm : part de surface | `pavage_eosine_8um_densite` |
| `pavage_sombre_25um_densite` | loges sombres de 25 µm : nombre par mm² | `pavage_sombre_25um_part` |
| `pavage_sombre_70um_part` | loges sombres de 70 µm : part de surface | `pavage_sombre_70um_densite` |
| `part_blanc` | part de blanc (vides, lumières, fond) | `part_pale` |
| `defauts_plus_demi` | défauts ±1/2 du champ d'orientation (indice de Poincaré : boucles, deltas), par mm² | `defauts_moins_demi` |

## Retirée : presque jamais mesurable

| Dim | Ce qu’elle mesure | Raison |
|---|---|---|
| `fin_cloisonne_aire_med_um2` | aire médiane des vides cloisonnés (adipocytes) | définie sur moins de 5 % des tuiles à tous les grossissements |

## En option : un seul scanner

| Dim | Ce qu’elle mesure | Accord entre scanners | Accord sur un même scan |
|---|---|---|---|
| `anneaux_rose_10um` | centres roses de 10 µm au bord plus sombre, par mm² | 0,58 | 0,97 |
| `concentricite_couches` | couches successives du profil radial (pelure d'oignon) | 0,68 | 0,93 |
| `amorphe__Kdir_b` | dans le tissu amorphe : direction couleur du résidu | 0,51 | 0,99 |
| `amorphe__part_chevauchement` | dans le tissu amorphe : noyaux en amas ou chevauchants | 0,35 | 0,91 |
| `amorphe__part_saturee` | dans le tissu amorphe : part de pixels saturés | 0,50 | 0,97 |
| `cellulaire__dens_noyaux_geants` | dans le tissu cellulaire : très grands noyaux | 0,48 | 0,99 |
| `fibreux__Kdir_b` | dans le tissu fibreux : direction couleur du résidu | 0,55 | 0,99 |
| `fibreux__nx_aire_cv` | dans le tissu fibreux : taille des noyaux : médiane, 95e centile, dispersion | 0,62 | 0,95 |
| `fibreux__nx_solidite_med` | dans le tissu fibreux : solidité (convexité) médiane | 0,66 | 0,95 |
| `ctx_lumiere_dist_p50_um` | distance médiane des noyaux au vide le plus proche | 0,67 | 0,94 |
| `ctxk_fibreux_aire_cv` | variation de taille des noyaux dans le tissu fibreux | 0,65 | 0,95 |
| `ctxk_fibreux_lympho_part` | part de noyaux d'allure lymphocytaire dans le tissu fibreux | 0,57 | 0,92 |
| `entoure_fibreux_cellulaire_part` | part des nids cellulaires entourés de tissu fibreux | 0,61 | 0,96 |
| `fin_loge_cellulaire_aire_med_um2` | loges bordées de noyaux (cellulaire) : aire médiane | 0,49 | 0,92 |
| `fin_lumiere_amorphe_bordee_part` | petites lumières (amorphe) : part bordée de noyaux | 0,68 | 0,96 |
| `fin_lumiere_cellulaire_aire_med_um2` | petites lumières (cellulaire) : aire médiane | 0,62 | 0,95 |
| `fin_lumiere_cellulaire_bordee_part` | petites lumières (cellulaire) : part bordée de noyaux | 0,65 | 0,96 |
| `fin_lumiere_fibreux_aire_med_um2` | petites lumières (fibreux) : aire médiane | 0,61 | 0,92 |
| `fin_lumiere_fibreux_bordee_part` | petites lumières (fibreux) : part bordée de noyaux | 0,67 | 0,93 |
| `obj_amorphe_allongement_med` | plages (amorphe) : allongement médian | 0,34 | 0,90 |
| `obj_cellulaire_aire_med_um2` | plages (cellulaire) : aire médiane | 0,60 | 0,91 |
| `obj_fibreux_aire_med_um2` | plages (fibreux) : aire médiane | 0,52 | 0,91 |
| `obj_fibreux_allongement_med` | plages (fibreux) : allongement médian | 0,55 | 0,92 |
| `obj_fibreux_solidite_med` | plages (fibreux) : régularité du contour | 0,62 | 0,94 |
| `obj_vide_aire_med_um2` | plages (vide) : aire médiane | 0,63 | 0,98 |
| `obj_vide_allongement_med` | plages (vide) : allongement médian | 0,68 | 0,98 |
| `obj_vide_solidite_med` | plages (vide) : régularité du contour | 0,63 | 0,97 |
| `pavage_clair_25um_contiguite_med` | loges claires de 25 µm : part du bord en contact avec une voisine | 0,55 | 0,90 |
| `pavage_clair_25um_voisins_moy` | loges claires de 25 µm : nombre moyen de voisines | 0,60 | 0,95 |
| `pavage_clair_8um_allongement_med` | loges claires de 8 µm : allongement médian | 0,55 | 0,90 |
| `pavage_clair_8um_cloison_contraste_med` | loges claires de 8 µm : netteté des cloisons | 0,69 | 0,96 |
| `pavage_clair_8um_contiguite_med` | loges claires de 8 µm : part du bord en contact avec une voisine | 0,66 | 0,93 |
| `pavage_clair_8um_solidite_med` | loges claires de 8 µm : régularité du contour | 0,60 | 0,92 |
| `pavage_eosine_25um_contiguite_med` | loges roses de 25 µm : part du bord en contact avec une voisine | 0,57 | 0,91 |
| `pavage_eosine_25um_solidite_med` | loges roses de 25 µm : régularité du contour | 0,43 | 0,90 |
| `pavage_eosine_25um_voisins_moy` | loges roses de 25 µm : nombre moyen de voisines | 0,61 | 0,96 |
| `pavage_eosine_8um_contiguite_med` | loges roses de 8 µm : part du bord en contact avec une voisine | 0,59 | 0,94 |
| `pavage_eosine_8um_voisins_moy` | loges roses de 8 µm : nombre moyen de voisines | 0,62 | 0,96 |
| `pavage_sombre_25um_solidite_med` | loges sombres de 25 µm : régularité du contour | 0,60 | 0,91 |
| `pavage_sombre_25um_taille_cv` | loges sombres de 25 µm : variation de taille | 0,38 | 0,90 |
| `pavage_sombre_8um_allongement_med` | loges sombres de 8 µm : allongement médian | 0,62 | 0,93 |
| `pavage_sombre_8um_contiguite_med` | loges sombres de 8 µm : part du bord en contact avec une voisine | 0,61 | 0,97 |
| `pavage_sombre_8um_solidite_med` | loges sombres de 8 µm : régularité du contour | 0,68 | 0,95 |
| `pavage_sombre_8um_taille_cv` | loges sombres de 8 µm : variation de taille | 0,33 | 0,91 |
| `pavage_sombre_8um_voisins_moy` | loges sombres de 8 µm : nombre moyen de voisines | 0,61 | 0,94 |
| `Kdir_b` | direction couleur du résidu | 0,52 | 0,99 |

## Mises de côté : grandes tuiles

| Dim | Ce qu’elle mesure | Accord entre scanners |
|---|---|---|
| `marque_ar_g50` | ressemblance d'allongement entre noyaux distants de 25 à 50 µm | 0,69 |
| `semis_fusiformes_aire_cv` | agencement des noyaux (fusiformes) : variation de l'espacement | 0,19 |
| `semis_fusiformes_g_trou` | agencement des noyaux (fusiformes) : distance d'exclusion entre noyaux | 0,35 |
| `semis_fusiformes_maille_um` | agencement des noyaux (fusiformes) : taille de maille | 0,37 |
| `semis_fusiformes_ppv_cv` | agencement des noyaux (fusiformes) : régularité du plus proche voisin | 0,59 |
| `semis_fusiformes_psi6_med` | agencement des noyaux (fusiformes) : ordre hexagonal | 0,12 |
| `semis_fusiformes_voisins_6_part` | agencement des noyaux (fusiformes) : part de noyaux à 6 voisins | 0,29 |
| `semis_g_trou` | corrélation de paires g(r) corrigée par le masque : maille, pic, exclusion, ordre à distance | 0,60 |
| `semis_lymphos_aire_cv` | agencement des noyaux (lymphos) : variation de l'espacement | 0,12 |
| `semis_lymphos_g_trou` | agencement des noyaux (lymphos) : distance d'exclusion entre noyaux | 0,49 |
| `semis_lymphos_maille_um` | agencement des noyaux (lymphos) : taille de maille | 0,60 |
| `semis_lymphos_ppv_cv` | agencement des noyaux (lymphos) : régularité du plus proche voisin | 0,58 |
| `semis_lymphos_psi6_med` | agencement des noyaux (lymphos) : ordre hexagonal | 0,19 |
| `semis_lymphos_voisins_6_part` | agencement des noyaux (lymphos) : part de noyaux à 6 voisins | 0,30 |
| `semis_maille_um` | corrélation de paires g(r) corrigée par le masque : maille, pic, exclusion, ordre à distance | 0,58 |
| `semis_psi6_med` | ordre hexatique ψ6, part à 6 voisins de Delaunay, CV des aires duales | 0,63 |
| `semis_ronds_aire_cv` | agencement des noyaux (ronds) : variation de l'espacement | 0,59 |
| `semis_ronds_g_trou` | agencement des noyaux (ronds) : distance d'exclusion entre noyaux | 0,56 |
| `semis_ronds_maille_um` | agencement des noyaux (ronds) : taille de maille | 0,48 |
| `semis_ronds_psi6_med` | agencement des noyaux (ronds) : ordre hexagonal | 0,33 |
| `semis_ronds_voisins_6_part` | agencement des noyaux (ronds) : part de noyaux à 6 voisins | 0,68 |
| `semis_x_fusiformes_ronds_g10` | agencement des noyaux (fusiformes, ronds) : voisinage à 10 µm | 0,68 |
| `semis_x_lymphos_ronds_g10` | agencement des noyaux (lymphos, ronds) : voisinage à 10 µm | 0,54 |
