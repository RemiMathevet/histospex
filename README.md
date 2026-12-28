***English** | [Français](README.fr.md)*

# Histospex

**Deterministic histology dimensions.** From one H&E or HES tile, Histospex computes 855 named measurements: color,
texture, empty spaces, nuclei, fibers, spatial layout, compartments, pigment. No neural network, no training: each value
is a formula you can read, check and explain to a pathologist.

The name comes from the Latin *-spex*, one who looks, as in *haruspex*. The code calls the measurements *DimDet*, from the French
*dimensions déterministes*.

![Nuclei found on a public GTEx kidney tile](exemple/gtex_rein_noyaux.jpg)

*Kidney cortex, GTEx, H&E, 224 µm wide. Contours come from `noyaux.py`: blue = small, round and dark ("lympho" shape
class: here many are tubular nuclei), green = spindle, orange = large, yellow = none of these.*

**Status: research code.** Not a medical device, not validated for diagnosis. The code, its comments and the dimension
names are in French; `dims_catalogue.py` describes every dimension in one line.

## Try it

```bash
pip install -r requirements.txt
python exemple.py
```

This measures the public tile in `exemple/` and writes `sorties/exemple.csv` (family, dimension, value, reason when
missing) and `sorties/exemple_noyaux.png`. It takes under a minute on one core. Tested with Python 3.12.

## Measure your own tile

```python
import numpy as np, chroma, echelle, dims_tuile, noyaux

cal = chroma.auto_calibrate([thumb])          # HES slide: RGB uint8 thumbnail(s) of the slide, as numpy arrays
N, I0 = echelle.de_calib(cal)                 # stain concentrations on a scale shared by all slides

def niveau(t):                                # nuclear level of one tile
    d = N.decompose(t, I0)
    return noyaux.niveau_patch(d["H"], d["T"] > 0.05)
ref_lame = np.nanmedian([niveau(t) for t in tiles])      # nuclear level of the SLIDE: use at least 100 tissue tiles

f = dims_tuile.toutes(N, tile, mpp, I0, ref_lame)        # dict: dimension name -> value
```

- **H&E slides:** calibrate with `calibrate_he(thumb)` from [ChromaV2](https://github.com/RemiMathevet/ChromaV2) 2.4 or
  later. `echelle.de_calib` reads its output directly.
- **Tile size:** at least 224 µm wide (448 px at 0.5 µm/px). Below that, object counts depend on the framing.
- **Resolution:** 0.25 to 2 µm/px. Some dimensions only exist at fine resolution.
- **Missing values are informative.** `absences.raisons` says why a dimension is NaN: wrong resolution, no saffron on an
  H&E, compartment absent, object absent.
- **Placenta:** `placenta.placenta` measures by zone (intervillous space, vessel, trophoblast, stroma). You must provide
  the villus map.

## What is measured

| Family | Dimensions | What it describes |
|---|---|---|
| `regions` (`dims_determ.py`) | 54 | color, texture, simple nuclei and vessels |
| `noyaux` | 33 | nuclei one by one: density, size, shape, chromatin |
| `noyaux_contexte` | 35 | nuclei within their compartment, polarity, layers, palisades |
| `marques` | 12 | do neighboring nuclei look alike? |
| `semis` | 43 | spatial layout of nuclei: spacing, order, mixing |
| `compartiments`, `compartiments_fins` | 192 | empty, cellular, fibrous, amorphous; lumens, fat, vessels, loose tissue |
| `objets` | 52 | shapes of these regions and how they touch or surround each other |
| `anneaux` | 45 | round objects with a distinct center: glands, tubules, follicles |
| `pavage` | 96 | cells or lobules closed by walls |
| `cercles` | 18 | walls lying in a circle around a point, closed or not |
| `tourbillons`, `courbure` | 103 | fiber orientation, whorls, bending, waviness |
| `energie`, `polarite`, `couplage` | 156 | detail per scale and stain, dense dots versus pale holes, how stains overlap |
| `lamelles` | 2 | elastic lamellae (H&E, 0.5 µm/px or finer) |
| `debris`, `pigment`, `globules` | 14 | nuclear debris, brown pigment, free red cells |

**Default list.** `dims_v1.filtrer(f)` keeps 720 of the 855. The others are duplicates, change too much between scanners, or need
a larger tile. `dims_v1.csv` gives the status, the reason and the agreement between scanners of every dimension;
`ELAGAGE_V1.md` explains the rules (in French). At a center with a single scanner, `un_scanner=True` adds 46 dimensions.

Symmetric by design: rotating or mirroring the tile should not change the values. The tests check this family by family.

## How good is it?

**Nucleus detector**, on public annotated sets (centers matched within 4 µm, F1 score; `banc_externe.py`):

| Method | Learned? | NuInsSeg | MoNuSeg | PanNuke (fold 3) |
|---|---|---|---|---|
| **Histospex 1.0** | no | 0.72 | 0.80 | 0.72 |
| Earlier detector (v0.4) | no | 0.70 | 0.78 | 0.70 |
| QuPath (default settings) | no | 0.60 | 0.77 | 0.66 |
| HistomicsTK (tutorial settings) | no | 0.49 | 0.55 | 0.56 |
| StarDist | yes | 0.59 | 0.87 | 0.74 |
| Cellpose-SAM | yes | **0.91** | **0.91** | **0.83** |

If you only need nuclei, use Cellpose: it finds more of them and draws better contours. Histospex's detector is there to
measure nuclei without a learned model. The v0.4 row is the fair comparison: its only
tuned threshold was chosen on PanNuke, and the other two sets were used only for checking. Later settings were chosen while looking at
all three sets, so the 1.0 row is probably a little optimistic. StarDist was trained on MoNuSeg images, which favors it there.

**Stability across scanners**, on PLISM (same tissue, 7 scanners): putting all slides on the common scale (`echelle.py`)
raised the number of stable dimensions (at least 0.8 of the variance explained by the tissue) from 100 to 179 at 0.5 µm/px and
from 142 to 236 at 1 µm/px. Orientation, energy and color agree best; nuclear layout and closed walls agree least. Many dimensions
cannot be judged on that set, so check stability on your own scanners.

**Compared with vision transformers**, on 40 GTEx tissues (held-out donors, 1 µm/px): balanced accuracy 0.53, against 0.57 for
DINOv2-S and 0.73 for H-optimus-0. Use an encoder to classify, and Histospex to say what is on the image.

## Known limits

- **Some thresholds were set on an internal, unpublished set of placenta HES slides:** red cells, lymphocyte-like nuclei,
  pigment. On other organs, treat these as starting points.
- **On H&E, eosin-rich tissue** (muscle, kidney tubules, colloid) can be mistaken for red cells. The vessel dimensions of
  `regions` are unreliable there.
- **Shape classes are not cell types.** "Lympho" means small, round and dark.
- **`debris` does not find debris one by one.** Its docstring documents that failure.
- **Very pale matrix** (such as Wharton's jelly) is told from empty space by its soft edge. On H&E, a pale area with no edge inside
  the tile is read as empty.

## Roadmap

- **Tile size as a parameter.** Today you choose the tile you pass in, and object counts depend on its size, so never mix two sizes in
  one analysis. Next: large tiles with an overlapping margin, so that objects cut by a tile edge are measured whole and results
  no longer depend on the tiling.
- **Object graphs.** Nuclei, lumens, glands, vessels and tissue regions as nodes of one graph per slide, linked by what
  contains, touches, surrounds or borders what, and nested across magnifications. A first prototype linked 452,000 nuclei on a
  whole GTEx kidney slide in six and a half minutes. It is not in this repository yet: the measurements to draw from the graph
  remain to be defined and tested.

Further away:

- **Compare with histopathology vision transformers.** Canonical correlation analysis (CCA) between these measurements and the
  embeddings of such models, in both directions: what the models see that we describe poorly, hence which measurements are
  missing; and what the models' own dimensions mean, in named terms.
- **Distill the measurements into a vision transformer: tried, too approximate.** A ViT-S/14 initialised from DINOv2-S learned to
  output these measurements from synthetic and GTEx tiles, and was then judged on unseen GTEx donors (two seeds, 369 to 428
  measurements depending on magnification). Median R²: 0.65 at x5, 0.67 at x10, 0.54 at x20; only 15 to 30% of the measurements reach
  0.8. Empty and fibrous area fractions come out well, as does nuclear density at x10 and x20; texture inside fibrous areas and
  the spatial arrangement of nuclei do not. And when the amount of eosin or hematoxylin in a tile is changed, the network returns
  only about 20% of the measured change. The formulas remain the reference.

No dates: each item ships once it is measured on public data.

## Tests

```bash
for t in test_*.py dims_determ.py dims_tuile.py echelle.py chroma.py rapide.py; do python "$t" || echo "FAILED $t"; done
```

## License and credits

Code: Apache 2.0, copyright 2026 Rémi Mathevet. The example image is from GTEx, CC BY 4.0: see [NOTICE](NOTICE).
Developed with the assistance of Claude (Anthropic).
