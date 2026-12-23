"""Boucles compilées (numba) des familles les plus lentes ; mêmes valeurs que les versions numpy / scipy qu'elles remplacent (23/12/2026) :
h_maxima (skimage), le tri des loges de pavage.py et le profil d'alignement de courbure.py. Sans numba : mêmes résultats, bien plus lent.
Usage : python rapide.py (contrôle contre skimage et contre une écriture directe)."""
import numpy as np

try:
    from numba import njit
except ImportError:
    njit = lambda **k: (lambda f: f)


@njit(cache=True)
def _reconstruire(r, m):
    """Reconstruction par dilatation de r sous m (8 voisins), balayages aller et retour jusqu'à stabilité."""
    h, w = r.shape
    change = True
    while change:
        change = False
        for i in range(h):
            for j in range(w):
                v = r[i, j]
                if i > 0:
                    for q in range(max(j - 1, 0), min(j + 2, w)):
                        if r[i - 1, q] > v: v = r[i - 1, q]
                if j > 0 and r[i, j - 1] > v: v = r[i, j - 1]
                v = min(v, m[i, j])
                if v > r[i, j]: r[i, j] = v; change = True
        for i in range(h - 1, -1, -1):
            for j in range(w - 1, -1, -1):
                v = r[i, j]
                if i < h - 1:
                    for q in range(max(j - 1, 0), min(j + 2, w)):
                        if r[i + 1, q] > v: v = r[i + 1, q]
                if j < w - 1 and r[i, j + 1] > v: v = r[i, j + 1]
                v = min(v, m[i, j])
                if v > r[i, j]: r[i, j] = v; change = True
    return r


def h_maxima(a, h):
    """skimage.morphology.h_maxima, image flottante, 8 voisins."""
    if h > np.ptp(a):
        return np.zeros(a.shape, np.uint8)
    a = np.ascontiguousarray(a)
    return (a - _reconstruire(a - h - 2 * np.finfo(a.dtype).resolution * np.abs(a), a) >= h).astype(np.uint8)


@njit(cache=True)
def trier_loges(lab, n, paroi, proche, C, a_min, a_max, couv, inter, cmin, b):
    """Garde les loges fermées, propres et contrastées (règles : pavage.py). lab : 1..n. -> (garde, contraste ou nan, au bord de l'image)"""
    h, w = lab.shape
    i0, i1, j0, j1 = np.full(n + 1, h), np.full(n + 1, -1), np.full(n + 1, w), np.full(n + 1, -1)
    aire = np.zeros(n + 1, np.int64)
    for i in range(h):
        for j in range(w):
            k = lab[i, j]
            aire[k] += 1
            i0[k] = min(i0[k], i); i1[k] = max(i1[k], i); j0[k] = min(j0[k], j); j1[k] = max(j1[k], j)
    dedans = lab > 0                                                       # loge érodée b + 1 fois (4 voisins, 0 hors de l'image)
    for t in range(b + 1):
        e = np.zeros((h, w), np.bool_)
        for i in range(1, h - 1):
            for j in range(1, w - 1):
                k = lab[i, j]
                e[i, j] = (dedans[i, j] and dedans[i - 1, j] and dedans[i + 1, j] and dedans[i, j - 1] and dedans[i, j + 1]
                           and lab[i - 1, j] == k and lab[i + 1, j] == k and lab[i, j - 1] == k and lab[i, j + 1] == k)
        dedans = e
    garde, contraste, bord = np.zeros_like(lab), np.full(n + 1, np.nan), np.zeros(n + 1, np.bool_)
    marque = np.zeros((h, w), np.int64)
    for k in range(1, n + 1):
        if not (a_min <= aire[k] <= a_max) or aire[k] == 0:
            continue
        a, z, c, d = i0[k], i1[k], j0[k], j1[k]
        au_bord = a == 0 or c == 0 or z == h - 1 or d == w - 1
        np_, npr, ni, npa = 0, 0, 0, 0
        dans = np.empty(aire[k])
        for i in range(a, z + 1):
            for j in range(c, d + 1):
                if lab[i, j] != k:
                    continue
                if dedans[i, j]:
                    dans[ni] = C[i, j]; ni += 1; npa += paroi[i, j]
                # pourtour : un voisin d'une autre loge, dans le cadre de celle-ci ; pas de paroi à attendre sur le bord de l'image
                if not ((i > a and lab[i - 1, j] != k) or (i < z and lab[i + 1, j] != k) or (j > c and lab[i, j - 1] != k) or (j < d and lab[i, j + 1] != k)):
                    continue
                if au_bord and (i == 0 or j == 0 or i == h - 1 or j == w - 1):
                    continue
                np_ += 1; npr += proche[i, j]
                for u in range(max(a, i - b), min(z, i + b) + 1):
                    r = b - abs(u - i)
                    for v in range(max(c, j - r), min(d, j + r) + 1):
                        marque[u, v] = k
        if np_ < 8 or ni < 5 or not (npr / np_ >= couv and npa / ni <= inter):
            continue
        murs, nm = np.empty((z - a + 1) * (d - c + 1)), 0
        for i in range(a, z + 1):
            for j in range(c, d + 1):
                if marque[i, j] == k and paroi[i, j]:
                    murs[nm] = C[i, j]; nm += 1
        ct = np.median(dans[:ni]) - np.median(murs[:nm]) if nm else -np.inf
        if ct >= cmin:
            contraste[k], bord[k] = ct, au_bord
            for i in range(a, z + 1):
                for j in range(c, d + 1):
                    if lab[i, j] == k:
                        garde[i, j] = k
    return garde, contraste, bord


@njit(cache=True)
def aligner(ur, ui, f, yy, xx, ny, nx, d_px):
    """Σ cos 2(θ(x ± d·n) − θ(x)) et Σ poids le long des fibres, par distance (bilinéaire, 0 hors de l'image)."""
    h, w = f.shape
    num, den = np.zeros(len(d_px)), np.zeros(len(d_px))
    for a in range(len(d_px)):
        for sg in (1.0, -1.0):
            for t in range(len(yy)):
                py, px = yy[t] + sg * d_px[a] * ny[t], xx[t] + sg * d_px[a] * nx[t]
                if py < 0 or px < 0 or py > h - 1 or px > w - 1:
                    continue
                i, j = min(int(py), h - 2), min(int(px), w - 2)
                ty, tx, vr, vi = py - i, px - j, ur[yy[t], xx[t]], ui[yy[t], xx[t]]
                for di, dj, p in ((0, 0, (1 - ty) * (1 - tx)), (0, 1, (1 - ty) * tx), (1, 0, ty * (1 - tx)), (1, 1, ty * tx)):
                    num[a] += p * (ur[i + di, j + dj] * vr + ui[i + di, j + dj] * vi)
                    den[a] += p * f[i + di, j + dj]
    return num, den


if __name__ == "__main__":
    from scipy import ndimage as ndi
    from skimage.morphology import h_maxima as sk
    g = np.random.default_rng(0)
    for t in range(6):
        a = ndi.gaussian_filter(g.normal(size=(90, 110)), 1 + t) * 30
        a = np.maximum(a, 0) if t % 2 else ndi.distance_transform_edt(a > 0)
        for h in (0.3, 1.0, 4.0, 1e3):
            assert (h_maxima(a, h) == sk(a, h)).all(), (t, h)
        # loges : même tri que l'écriture directe, région par région
        lab = np.unique(ndi.zoom(g.integers(1, 40, (9, 11)), 10, order=0), return_inverse=True)[1].reshape(90, 110) + 1
        paroi = ndi.binary_dilation(ndi.morphological_gradient(lab, 3) > 0) & (g.random(lab.shape) > 0.1 * t); C = np.where(paroi, -2.0, 1.0) + g.normal(0, 0.3, lab.shape)
        proche = ndi.binary_dilation(paroi, structure=np.ones((5, 5))); G, ct, bo = trier_loges(lab, lab.max(), paroi, proche, C, 20.0, 2000.0, 0.6, 0.15, 1.0, 2); gardees = 0
        for k, sl in enumerate(ndi.find_objects(lab), start=1):
            m = lab[sl] == k; pb = sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == 90 or sl[1].stop == 110; po = m & ~ndi.binary_erosion(m, border_value=1)
            if pb:
                y, x = np.nonzero(po); s = (y + sl[0].start == 0) | (x + sl[1].start == 0) | (y + sl[0].start == 89) | (x + sl[1].start == 109); po[y[s], x[s]] = False
            it = ndi.binary_erosion(m, iterations=3); v = np.nan
            if 20 <= m.sum() <= 2000 and po.sum() >= 8 and it.sum() >= 5 and proche[sl][po].mean() >= 0.6 and paroi[sl][it].mean() <= 0.15:
                mu = paroi[sl] & ndi.binary_dilation(po, iterations=2); q = np.median(C[sl][it]) - np.median(C[sl][mu]) if mu.any() else -np.inf; v = q if q >= 1 else np.nan
            assert np.array_equal(ct[k], v, equal_nan=True) and ((G[sl] == k) == (m & np.isfinite(v))).all(), (t, k, ct[k], v); gardees += np.isfinite(v)
    assert gardees
    print("rapide OK")
