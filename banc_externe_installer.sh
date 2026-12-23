#!/bin/bash
# Banc externe du détecteur de noyaux : venv séparé et jeux annotés publics.
# Jeux (licences : mesure seulement, pas de redistribution) :
#   NuInsSeg  Zenodo 10518968, CC BY 4.0, 31 organes humains et souris (test à l'aveugle : hors entraînement de StarDist)
#   PanNuke   Warwick TIA, 3 plis, CC BY-NC-SA 4.0, types de noyaux
#   MoNuSeg   miroir Hugging Face RationAI/MoNuSeg (parquet), CC BY-NC-SA 4.0 (StarDist H&E entraîné dessus : biais signalé)
# Concurrents : StarDist (2D_versatile_he), Cellpose, HistomicsTK ; QuPath à part (Java, sans interface).
# Usage : BANC_NOYAUX=/chemin/des/jeux bash banc_externe_installer.sh
set -u
D=${BANC_NOYAUX:-$PWD/bancs_noyaux}
V=${BANC_VENV:-$PWD/venv_banc_noyaux}
mkdir -p $D/nuinsseg $D/pannuke $D/monuseg

telecharger() {  # url destination
    curl -L --fail --retry 5 --retry-delay 10 -C - -o "$2" "$1" && echo "OK $2" || echo "ÉCHEC $1"
}
(
    telecharger https://zenodo.org/api/records/10518968/files/NuInsSeg.zip/content $D/nuinsseg/NuInsSeg.zip
    echo "08f9a33e23e983d82ee93aa58e69d095  $D/nuinsseg/NuInsSeg.zip" | md5sum -c -
    for f in 1 2 3; do telecharger https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke/fold_$f.zip $D/pannuke/fold_$f.zip; done
    for s in train test; do
        telecharger https://huggingface.co/datasets/RationAI/MoNuSeg/resolve/main/data/$s-00000-of-00001.parquet $D/monuseg/$s.parquet
    done
    echo "TÉLÉCHARGEMENTS FINIS"
) &

python3 -m venv $V
P=$V/bin/pip
$P install -q --upgrade pip
$P install -q numpy scipy scikit-image opencv-python-headless pandas pyarrow tifffile numba && echo "OK base" || echo "ÉCHEC base"
$P install -q tensorflow stardist && echo "OK stardist" || echo "ÉCHEC stardist"
$P install -q cellpose && echo "OK cellpose" || echo "ÉCHEC cellpose"
$P install -q histomicstk --find-links https://girder.github.io/large_image_wheels && echo "OK histomicstk" || echo "ÉCHEC histomicstk"
$V/bin/python -c "
import importlib
for m in ('numpy', 'tensorflow', 'stardist', 'cellpose', 'histomicstk', 'skimage', 'cv2', 'torch'):
    try:
        x = importlib.import_module(m); print('VERSION', m, getattr(x, '__version__', '?'))
    except Exception as e:
        print('ABSENT', m, type(e).__name__, e)
"
wait
echo "INSTALLATION FINIE"
