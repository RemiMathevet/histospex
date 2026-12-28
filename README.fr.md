*[English](README.md) | **Français***

# Histospex

**Des dimensions d'histologie déterministes.** À partir d'une tuile H&E ou HES, Histospex calcule 855 mesures nommées :
couleur, texture, vides, noyaux, fibres, disposition, compartiments, pigment. Pas de réseau de neurones, pas
d'apprentissage : chaque valeur est une formule qu'on peut lire, vérifier et expliquer à un pathologiste.

Le nom vient du latin *-spex*, celui qui regarde, comme dans *haruspex*. Dans le code, les mesures s'appellent des *DimDet*,
pour « dimensions déterministes ».

![Noyaux trouvés sur une tuile publique de rein GTEx](exemple/gtex_rein_noyaux.jpg)

*Cortex rénal, GTEx, H&E, 224 µm de large. Contours de `noyaux.py` : bleu = petit, rond et sombre (classe de forme
« lympho » : ici, beaucoup sont des noyaux de tubules), vert = fusiforme, orange = grand, jaune = aucun de ces types.*

**Statut : code de recherche.** Ce n'est pas un dispositif médical, et rien n'est validé pour le diagnostic.
`dims_catalogue.py` décrit chaque dimension en une ligne.

## Essayer

```bash
pip install -r requirements.txt
python exemple.py
```

L'exemple mesure la tuile publique de `exemple/` et écrit `sorties/exemple.csv` (famille, dimension, valeur, raison si
absente) et `sorties/exemple_noyaux.png`. Compter moins d'une minute sur un cœur. Testé avec Python 3.12.

## Mesurer sa propre tuile

```python
import numpy as np, chroma, echelle, dims_tuile, noyaux

cal = chroma.auto_calibrate([vignette])       # lame HES : vignette(s) RGB uint8 de la lame, en tableaux numpy
N, I0 = echelle.de_calib(cal)                 # concentrations des colorants, à une échelle commune à toutes les lames

def niveau(t):                                # niveau nucléaire d'une tuile
    d = N.decompose(t, I0)
    return noyaux.niveau_patch(d["H"], d["T"] > 0.05)
ref_lame = np.nanmedian([niveau(t) for t in tuiles])     # niveau nucléaire de la LAME : au moins 100 tuiles de tissu

f = dims_tuile.toutes(N, tuile, mpp, I0, ref_lame)       # dict : nom de la dimension -> valeur
```

- **Lames H&E :** calibrer avec `calibrate_he(vignette)` de [ChromaV2](https://github.com/RemiMathevet/ChromaV2), version
  2.4 ou plus. `echelle.de_calib` lit directement sa sortie.
- **Taille de tuile :** au moins 224 µm de large (448 px à 0,5 µm/px). En dessous, les comptes d'objets dépendent du
  cadrage.
- **Résolution :** de 0,25 à 2 µm/px. Certaines dimensions n'existent qu'en résolution fine.
- **Une valeur absente est une information.** `absences.raisons` dit pourquoi une dimension vaut NaN : résolution, safran
  absent d'une H&E, compartiment absent, objet absent.
- **Placenta :** `placenta.placenta` mesure par zone (espace intervilleux, vaisseau, trophoblaste, stroma). Il faut lui
  fournir la carte des villosités.

## Ce qui est mesuré

| Famille | Dimensions | Ce qu'elle décrit |
|---|---|---|
| `regions` (`dims_determ.py`) | 54 | couleur, texture, noyaux et vaisseaux simples |
| `noyaux` | 33 | les noyaux un par un : densité, taille, forme, chromatine |
| `noyaux_contexte` | 35 | les noyaux dans leur compartiment, polarité, couches, palissades |
| `marques` | 12 | des noyaux voisins se ressemblent-ils ? |
| `semis` | 43 | disposition des noyaux : espacement, ordre, mélange |
| `compartiments`, `compartiments_fins` | 192 | vide, cellulaire, fibreux, amorphe ; lumières, graisse, vaisseaux, tissu lâche |
| `objets` | 52 | formes de ces régions, contacts et emboîtements |
| `anneaux` | 45 | objets ronds à centre distinct : glandes, tubes, follicules |
| `pavage` | 96 | loges fermées par une paroi |
| `cercles` | 18 | parois couchées en rond autour d'un point, fermées ou non |
| `tourbillons`, `courbure` | 103 | orientation des fibres, tourbillons, flexion, ondulation |
| `energie`, `polarite`, `couplage` | 156 | détail par échelle et par colorant, points denses contre trous pâles, superposition des colorants |
| `lamelles` | 2 | lamelles élastiques (H&E, 0,5 µm/px ou plus fin) |
| `debris`, `pigment`, `globules` | 14 | débris nucléaires, pigment brun, globules rouges libres |

**Liste par défaut.** `dims_v1.filtrer(f)` garde 720 dimensions sur 855. Les autres sont des doublons, changent trop d'un scanner à
l'autre ou demandent une tuile plus grande. `dims_v1.csv` donne le statut, la raison et l'accord entre scanners de chacune ;
`ELAGAGE_V1.md` explique les règles. Dans un centre à un seul scanner, `un_scanner=True` ajoute 46 dimensions.

Symétriques par construction : tourner ou retourner la tuile ne doit pas changer les valeurs. Les tests le vérifient
famille par famille.

## Est-ce que ça marche ?

**Détecteur de noyaux**, sur des jeux publics annotés (centres appariés à moins de 4 µm, score F1 ; `banc_externe.py`) :

| Méthode | Apprise ? | NuInsSeg | MoNuSeg | PanNuke (pli 3) |
|---|---|---|---|---|
| **Histospex 1.0** | non | 0,72 | 0,80 | 0,72 |
| Détecteur précédent (v0.4) | non | 0,70 | 0,78 | 0,70 |
| QuPath (réglages par défaut) | non | 0,60 | 0,77 | 0,66 |
| HistomicsTK (réglages du tutoriel) | non | 0,49 | 0,55 | 0,56 |
| StarDist | oui | 0,59 | 0,87 | 0,74 |
| Cellpose-SAM | oui | **0,91** | **0,91** | **0,83** |

Pour détecter des noyaux et rien d'autre, prenez Cellpose : il en trouve plus et les dessine mieux. Le détecteur de
Histospex sert à mesurer les noyaux sans modèle appris. La ligne v0.4 est la comparaison équitable :
son seul seuil réglé a été choisi sur PanNuke, et les deux autres jeux n'ont servi qu'à vérifier. Les réglages suivants ont été
choisis en regardant les trois jeux : la ligne 1.0 est donc sans doute un peu optimiste. StarDist a été entraîné sur les images
de MoNuSeg, ce qui l'avantage sur ce jeu.

**Stabilité entre scanners**, sur PLISM (même tissu, 7 scanners) : l'échelle commune (`echelle.py`) fait passer le nombre de
dimensions stables (au moins 0,8 de la variance expliquée par le tissu) de 100 à 179 à 0,5 µm/px, et de 142 à 236 à 1 µm/px.
L'orientation, l'énergie et la couleur s'accordent le mieux ; la disposition des noyaux et les parois fermées, le moins. Beaucoup de
dimensions ne se jugent pas sur ce jeu : à vérifier sur vos propres scanners.

**Face aux transformers de vision**, sur 40 tissus GTEx (donneurs exclus, 1 µm/px) : exactitude équilibrée 0,53, contre 0,57 pour
DINOv2-S et 0,73 pour H-optimus-0. Un encodeur pour classer, Histospex pour dire ce qu'il y a sur l'image.

## Limites connues

- **Certains seuils ont été posés sur un jeu interne et non publié de placentas HES :** globules rouges, noyaux de type
  lymphocytaire, pigment. Sur un autre organe, ce sont des points de départ.
- **Sur H&E, un tissu riche en éosine** (muscle, tubules rénaux, colloïde) peut être pris pour des globules rouges. Les
  dimensions de vaisseaux de `regions` n'y sont pas fiables.
- **Une classe de forme n'est pas un type cellulaire.** « Lympho » veut dire petit, rond et sombre.
- **`debris` ne trouve pas les débris un par un.** L'en-tête du fichier documente cet échec.
- **Une matrice très pâle** (la gelée de Wharton, par exemple) se distingue du vide par son bord mou. Sur H&E, une plage pâle
  sans bord dans la tuile est lue comme du vide.

## Feuille de route

- **Taille de tuile en paramètre.** Aujourd'hui, on choisit la tuile qu'on donne, et les comptes d'objets dépendent de sa
  taille : ne jamais mélanger deux tailles dans une analyse. Ensuite : de grandes tuiles avec une marge de recouvrement, pour que
  les objets coupés par un bord soient mesurés entiers et que le résultat ne dépende plus du découpage.
- **Graphes d'objets.** Noyaux, lumières, glandes, vaisseaux et régions deviennent les nœuds d'un graphe par lame, reliés par ce
  qui contient, touche, entoure ou borde, et emboîtés d'un grossissement à l'autre. Un premier prototype a relié 452 000 noyaux
  sur une lame entière de rein GTEx en six minutes et demie. Il n'est pas encore dans ce dépôt : les mesures à tirer du graphe
  restent à définir et à tester.

Plus loin :

- **Comparer aux ViT d'histopathologie.** Une analyse canonique des corrélations (CCA) entre ces mesures et les vecteurs de ces
  modèles, dans les deux sens : ce que les modèles voient et que nous décrivons mal, donc les mesures qui manquent ; et ce que
  veulent dire leurs propres dimensions, avec des mots.
- **Distiller les mesures dans un ViT : essayé, trop approximatif.** Un ViT-S/14 parti de DINOv2-S a appris à rendre ces mesures
  sur des tuiles synthétiques et des tuiles GTEx, puis a été jugé sur des donneurs GTEx jamais vus (deux graines, 369 à 428 mesures
  selon le grossissement). R² médian : 0,65 à x5, 0,67 à x10, 0,54 à x20 ; 15 à 30 % des mesures seulement atteignent 0,8. Les parts
  de vide et de fibres passent bien, comme la densité des noyaux à x10 et x20 ; la texture à l'intérieur des zones fibreuses et la
  disposition des noyaux entre eux passent mal. Et quand on change la quantité d'éosine ou d'hématoxyline d'une tuile, le réseau ne
  rend qu'environ 20 % du changement mesuré. Les formules restent la référence.

Pas de date : chaque étape sort quand elle est mesurée sur des données publiques.

## Tests

```bash
for t in test_*.py dims_determ.py dims_tuile.py echelle.py chroma.py rapide.py; do python "$t" || echo "ÉCHEC $t"; done
```

## Licence et crédits

Code : Apache 2.0, copyright 2026 Rémi Mathevet. L'image d'exemple vient de GTEx, CC BY 4.0 : voir [NOTICE](NOTICE).
Développé avec l'assistance de Claude (Anthropic).
