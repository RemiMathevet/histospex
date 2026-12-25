"""La liste V1 doit couvrir exactement les dims calculées, et chaque dim écartée doit dire pourquoi. Usage : python test_dims_v1.py"""
from collections import Counter

import numpy as np

import chroma
import dims_tuile
import dims_v1 as V

S = np.column_stack([[0.65, 0.70, 0.29], [0.09, 0.99, 0.11], [0.10, 0.21, 0.97]])
S /= np.linalg.norm(S, axis=0)
I0 = np.array([240., 240., 240.])
N = chroma.CHROMA({"I0": I0.tolist(), "stats": {"mu": [0.] * 3, "sigma": [1.] * 3}, "stain_vectors": dict(zip("HES", S.T.tolist()))})
od = np.zeros((224, 224, 3)) + 0.35 * S[:, 1]
yy, xx = np.indices((224, 224))
for cy, cx in np.random.default_rng(0).integers(10, 214, (60, 2)):
    od[(yy - cy) ** 2 + (xx - cx) ** 2 < 16] = 0.9 * S[:, 0]
f = dims_tuile.toutes(N, np.clip(I0 * 10.0 ** -od, 0, 255).astype(np.uint8), 1.0, I0, 1.0)
assert set(f) == set(V.V1), sorted(set(f) ^ set(V.V1))[:10]
assert Counter(r["statut"] for r in V.V1.values()) == dict(defaut=720, un_scanner=46, grande_surface=23, retiree=66)
assert all(r["raison"] for r in V.V1.values() if r["statut"] != "defaut")
assert all(V.V1[r["double_de"]]["statut"] == "defaut" for r in V.V1.values() if r["double_de"])
assert len(V.filtrer(f)) == 720 and len(V.filtrer(f, un_scanner=True)) == 766
print("dims_v1 OK : 720 dims par défaut, 46 en option, 23 mises de côté, 66 retirées")
