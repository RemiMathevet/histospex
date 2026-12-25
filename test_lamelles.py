"""Tests de la famille « lamelles » : lignes neutres sur éosine (comptées), mêmes lignes roses (non comptées), sans ligne, HES et x10 (NaN), rotation d'un
quart de tour et miroir à 10 % près. Contraste des lignes ≈ 0,05, comme sur les lames : plus fort, une ligne neutre passe pour un noyau. Usage : python test_lamelles.py"""
import numpy as np

import chroma
import lamelles as LA

S = np.column_stack([[0.65, 0.70, 0.29], [0.09, 0.99, 0.11], [0.10, 0.21, 0.97]]); S /= np.linalg.norm(S, axis=0)
I0 = np.array([240., 240., 240.])
NORM = chroma.CHROMA({"I0": I0.tolist(), "stats": {"mu": [0.] * 3, "sigma": [1.] * 3}, "stain_vectors": dict(zip("HES", S.T.tolist()))})


def mesurer(img, mpp=0.5, he=True):
    return LA.lamelles(NORM, img, mpp, I0, {**NORM.decompose(img, I0), "_safran": not he})


def main():
    y, x = np.mgrid[:300, :300] * 0.5; g = np.random.default_rng(0)
    L = sum(np.exp(-((y - b - 3 * np.sin(2 * np.pi * x / 50)) / 0.8) ** 2) for b in range(12, 150, 12))     # 12 lamelles ondulées de 150 µm
    rendre = lambda c, k: np.clip(I0 * 10.0 ** -(0.3 * S[:, 1] + k * L[..., None] * np.asarray(c) + g.normal(0, 0.004, (300, 300, 3))), 0, 255).astype(np.uint8)
    neutre, rose, rien = rendre((1, 1, 1.4), 0.05), rendre(S[:, 1] * 2, 0.05), rendre((0, 0, 0), 0)
    a, b, c = mesurer(neutre), mesurer(rose), mesurer(rien)
    e, p = LA.noms()
    assert a[e] > 40 and b[e] < 0.1 * a[e] and c[e] < 0.4 * a[e], (a, b, c)                    # seuils relatifs : un champ sans ligne suit son bruit
    assert a[p] > 0.5 and b[p] < 0.2 * a[p], (a, b, c)
    for t in (lambda v: np.rot90(v), lambda v: v[:, ::-1]):
        q = mesurer(t(neutre).copy()); assert all(abs(q[n] - a[n]) < 0.1 * a[n] for n in a), (q, a)
    assert all(np.isnan(v) for v in [*mesurer(neutre, he=False).values(), *mesurer(neutre, 1.0).values()])
    print("lamelles OK : neutres", a, "| roses", b, "| sans ligne", c)


if __name__ == "__main__":
    main()
