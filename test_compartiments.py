"""Tests des compartiments : quatre quadrants synthétiques (vide, noyaux serrés, fibres, matrice unie), carte et
composition retrouvées, dimensions par compartiment présentes, invariance D4. Usage : python test_compartiments.py"""
import numpy as np

import chroma
import compartiments as CO

S = np.column_stack([[0.65, 0.70, 0.29], [0.09, 0.99, 0.11], [0.10, 0.21, 0.97]])
S /= np.linalg.norm(S, axis=0)
I0 = np.array([240., 240., 240.])
NORM = chroma.CHROMA({"I0": I0.tolist(), "stats": {"mu": [0.] * 3, "sigma": [1.] * 3}, "stain_vectors": dict(zip("HES", S.T.tolist()))})
g = np.random.default_rng(0)
N, MPP = 448, 0.5


def image():
    od = np.zeros((N, N, 3))
    yy, xx = np.indices((N, N))
    h = N // 2
    od[:h, h:] = 0.3 * S[:, 1]                                                 # haut droite : noyaux serrés
    for cy in range(8, h - 4, 14):
        for cx in range(h + 8, N - 4, 14):
            od[(yy - cy) ** 2 + (xx - cx) ** 2 < 25] = 0.9 * S[:, 0]
    bas = yy >= h
    od[bas & (xx < h)] = ((0.45 + 0.3 * np.cos(2 * np.pi * (xx + 0.3 * yy) / 8))[bas & (xx < h)][:, None] * S[:, 1])  # fibres
    od[bas & (xx >= h)] = 0.5 * S[:, 1]                                       # matrice unie
    return np.clip(I0 * 10.0 ** -(od + g.normal(0, 0.005, od.shape)), 0, 255).astype(np.uint8)


def main():
    img = image()
    k = CO.carte(NORM, img, MPP, I0=I0)
    q = N // 4
    centres = {"vide": k[q - 30:q + 30, q - 30:q + 30], "cellulaire": k[q - 30:q + 30, 3 * q - 30:3 * q + 30],
               "fibreux": k[3 * q - 30:3 * q + 30, q - 30:q + 30], "amorphe": k[3 * q - 30:3 * q + 30, 3 * q - 30:3 * q + 30]}
    attendu = {v: c for c, v in CO.NOMS_K.items()}
    for nom, bloc in centres.items():
        part = float((bloc == attendu[nom]).mean())
        assert part > 0.9, (nom, part, np.bincount(bloc.ravel(), minlength=5))
    f = CO.compartiments(NORM, img, MPP, I0=I0)
    assert set(f) == set(CO.noms())
    for nom in CO.NOMS_K.values():
        assert 0.15 < f[f"comp_{nom}_part"] < 0.35, (nom, f[f"comp_{nom}_part"])
    assert np.isfinite(f["cellulaire__dens_noyaux"]) and f["cellulaire__dens_noyaux"] > f["fibreux__dens_noyaux"], f
    # D4 : dimensions propres (composition, contacts) à 1e-6 (v0.2, détecteur noyaux.py) ; dimensions héritées de dims_determ.regions() : ≥ 95 %
    # à 2 % près (le détecteur de noyaux V2 n'est pas invariant : disques cv2 ; hotspot_max, dispersion des aires)
    instables = set()
    for r in range(4):
        for flip in (False, True):
            t = np.rot90(img, r)
            t = np.ascontiguousarray(t[:, ::-1] if flip else t)
            h = CO.compartiments(NORM, t, MPP, I0=I0)
            for n in f:
                a, b = f[n], h[n]
                ok = (np.isnan(a) and np.isnan(b)) or abs(a - b) <= 1e-9 + 1e-6 * abs(a)
                if n.startswith(("comp_", "contact_")):
                    assert ok, (r, flip, n, a, b)
                elif not ((np.isnan(a) and np.isnan(b)) or abs(a - b) <= 0.02 * (abs(a) + 1e-6)):
                    instables.add(n)
    herites = [n for n in f if "__" in n]
    assert len(instables) <= 0.05 * len(herites), sorted(instables)
    print(f"compartiments OK : quadrants retrouvés (> 90 %), composition " +
          ", ".join(f"{nom} {f[f'comp_{nom}_part']:.2f}" for nom in CO.NOMS_K.values()) +
          f" ; {len(f)} dimensions ; D4 : propres à 1e-6, héritées instables {len(instables)}/{len(herites)} ({', '.join(sorted(instables))})")


if __name__ == "__main__":
    main()
