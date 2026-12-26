"""DimDet, famille « lamelles » (v0.1, recherche ; 24/12/2026 : l'élastine de l'aorte) : lamelles élastiques, x20 et plus, H&E.

L'élastine ne prend ni l'hématoxyline ni l'éosine mais réfracte : une ligne NEUTRE, grise à jaune, jamais rose. Son contraste dépend du
scanner, pas de la coloration : les seuils sont donc relatifs au champ (quantiles) et la couleur compte par un poids gradué. Densités
optiques brutes, sans l'échelle commune, pour la même raison. Tissu hors noyaux.
  crete()  : contraste de ligne par direction, filtre allongé 0,8 × 3 µm, 16 directions, moins la partie impaire (liseré de bord).
  lamelles_elast_mm_mm2  : crêtes présentes à la fois sur le jaune (normale au plan H-E de la lame) et sur le rouge ; suivies pas à pas (1 µm,
    virage <= 22,5°) depuis les 5 % les plus nettes du champ, tant qu'elles restent au-dessus du quantile 60 %, >= 25 µm ; longueur pondérée par la
    neutralité de la couleur (centre moins flancs : vert <= 1,5 × rouge, bleu >= vert), en mm par mm² de tissu.
  lamelles_neutres_part  : part de contraste neutre dans les 20 % de crêtes les plus nettes, toutes couleurs, sans suivi.
Bancs du 24/12 (GTEx, donneurs exclus ; 7 scanners PLISM) : aorte contre artères AUC 0,87 sur le corpus et 0,75 sur tuiles neuves (seconde mesure
0,77 et 0,67), contre tous les tissus 0,95 et 0,83 ; accord entre scanners 0,74 et 0,93. Les niveaux absolus gardent un écart entre scanners : comparer des
rangs. Jamais jugées sur HES, où le collagène au safran est lui aussi une ligne jaune : NaN. NaN aussi au-dessus de 0,6 µm/px.
Le suivi démarre des points les plus nets : invariance D4 approchée (test_lamelles.py).
"""
import cv2
import numpy as np
from scipy import ndimage as ndi

from rapide import njit
from tampon import safran

MPP_MAX, LONG_MIN_UM, KD = 0.6, 25.0, 16


def noms():
    return ["lamelles_elast_mm_mm2", "lamelles_neutres_part"]


def crete(C, mpp, su=0.8, sv=3.0):
    """Contraste de ligne de C par direction (KD, h, w) : ligne symétrique moins liseré de bord (partie impaire)."""
    n = int(np.ceil(3 * sv / mpp)); y, x = np.mgrid[-n:n + 1, -n:n + 1] * mpp; B = []; C = C.astype(np.float32)
    filtre = lambda k: cv2.filter2D(C, -1, k.astype(np.float32), borderType=cv2.BORDER_REFLECT)
    for t in np.arange(KD) * np.pi / KD:
        u, v = -x * np.sin(t) + y * np.cos(t), x * np.cos(t) + y * np.sin(t)
        g = np.exp(-(u / su) ** 2 / 2 - (v / sv) ** 2 / 2)
        p = (1 - (u / su) ** 2) * g; p -= g * p.sum() / g.sum(); p /= (p * np.exp(-(u / su) ** 2 / 2)).sum()
        i = u * g; i /= np.abs(i * np.sign(u)).sum() * 2
        B.append(filtre(p) - np.abs(filtre(i)))
    return np.array(B)


@njit(cache=True)
def suivre(B, G, ys, xs, ks, pas, bas, trou, rv):
    """Lignes suivies depuis les germes (ys, xs, ks), du plus net au moins net : pas de 1 µm, virage <= 22,5°, recentrage en travers ; arrêt
    après `trou` pas faibles, hors de G ou sur une ligne déjà suivie."""
    K, H, W = B.shape; vu = np.zeros((H, W), np.uint8); sortie = []; dt = np.pi / K

    def lu(k, y, x):
        i, j = int(y), int(x)
        if y < 0 or x < 0 or i >= H - 1 or j >= W - 1: return -1.
        a, b = y - i, x - j
        return (1 - a) * ((1 - b) * B[k, i, j] + b * B[k, i, j + 1]) + a * ((1 - b) * B[k, i + 1, j] + b * B[k, i + 1, j + 1])

    for s in range(len(ys)):
        if vu[ys[s], xs[s]]: continue
        bouts = []
        for sens in (0, K):
            y, x, h = float(ys[s]), float(xs[s]), ks[s] + sens; L = [(y, x, lu(ks[s], y, x))]; f = 0
            for _ in range(400):
                m, by, bx, bh = -9., y, x, h
                for dk in range(-2, 3):
                    k = h + dk; t = k * dt; ny, nx = y + pas * np.sin(t), x + pas * np.cos(t)
                    for o in (-.5, 0., .5):
                        cy, cx = ny + o * np.cos(t), nx - o * np.sin(t); v = lu(k % K, cy, cx) - .001 * abs(dk)
                        if v > m: m, by, bx, bh = v, cy, cx, k
                if by < 0 or bx < 0 or by >= H - 1 or bx >= W - 1 or not G[int(by), int(bx)] or vu[int(by), int(bx)]: break
                y, x, h = by, bx, bh; f = f + 1 if m < bas else 0; L.append((y, x, m))
                if f > trou: break
            bouts.append(L[:len(L) - f] if f else L)
        q = bouts[1][::-1] + bouts[0][1:]; sortie.append(np.array(q))
        for y, x, _ in q:
            for i in range(max(0, int(y - rv)), min(H, int(y + rv) + 2)):
                for j in range(max(0, int(x - rv)), min(W, int(x + rv) + 2)):
                    if (i - y) ** 2 + (j - x) ** 2 <= rv * rv: vu[i, j] = 1
    return sortie


def _sigmo(v, e):
    return 1 / (1 + np.exp(np.clip(-v / e, -500.0, 500.0)))


def _elast(B, G, od, mpp):
    """Longueur de lignes neutres suivies (mm/mm²). B : crêtes communes au jaune et au rouge ; od : densités optiques R, V, B."""
    R, A = B.max(0), B.argmax(0); v = R[G]
    haut, bas = max(np.quantile(v, 0.95), 1e-3), max(np.quantile(v, 0.6), 5e-4)
    y, x = np.nonzero((R > haut) & G); o = np.argsort(-R[y, x]); total = 0.0
    if not len(o):
        return 0.0
    od = [ndi.gaussian_filter(od[..., k], 0.35 / mpp) for k in range(3)]
    for q in suivre(B, G, y[o], x[o], A[y[o], x[o]], 1 / mpp, bas, 3, 1.5 / mpp):
        if len(q) - 1 < 0.9 * LONG_MIN_UM:
            continue
        e = ndi.gaussian_filter1d(q[:, :2], 0.75 / mpp, axis=0, mode="nearest")
        t = np.gradient(e, axis=0); t /= np.maximum(np.hypot(*t.T), 1e-6)[:, None]; n = np.c_[-t[:, 1], t[:, 0]]
        lu = lambda u: np.array([ndi.map_coordinates(c, (e + n * u / mpp).T, order=1, mode="nearest").mean() for c in od])
        r, g, b = lu(0) - (lu(-2.0) + lu(-3.0) + lu(2.0) + lu(3.0)) / 4
        s = max(abs(r) + abs(g) + abs(b), 1e-4)
        total += np.hypot(*np.diff(e, axis=0).T).sum() * mpp * _sigmo((1.5 * r - g) / s, 0.05) * _sigmo((b - g) / s, 0.05) * (r > 0)
    return float(total / (G.sum() * mpp ** 2 / 1e3))


def _part(C, G):
    """Part neutre du contraste des 20 % de crêtes les plus nettes. C : crêtes des trois densités (3, KD, h, w)."""
    S = C.sum(0); k = S.argmax(0)[None]; s = np.take_along_axis(S, k, 0)[0]; r, g, b = (np.take_along_axis(x, k, 0)[0] for x in C)
    s = np.where(G, s, -1)
    m = (s > max(np.quantile(s[G], 0.8), 1e-3)) & (s >= np.maximum(ndi.maximum_filter(s, 3) * 0.999, 0)); w = s[m]
    return float((_sigmo(r[m] / w - 0.24, 0.03) * _sigmo((b[m] - g[m]) / w, 0.04) * w).sum() / max(w.sum(), 1e-9))


def lamelles(norm, img, mpp, I0=None, d=None):
    f = dict.fromkeys(noms(), np.nan)
    if mpp > MPP_MAX:
        return f
    d = norm.decompose(img, I0) if d is None else d
    if safran(d):
        return f
    T, H = (np.nan_to_num(np.asarray(d[k], float)) for k in "TH")
    tis = ndi.uniform_filter((T >= 0.08).astype(float), int(8 / mpp) | 1) >= 0.5
    h = ndi.gaussian_filter(H, 1 / mpp); v = h[tis] if tis.any() else h.ravel(); med = np.median(v)
    noy = ndi.binary_dilation(h > med + 4 * 1.4826 * np.median(np.abs(v - med)) + 0.05, iterations=max(1, round(1.5 / mpp)))
    G = tis & ~noy
    if G.sum() * mpp ** 2 < 500:
        return f
    I0 = norm.I0_target if I0 is None else np.asarray(I0, float)
    od = -np.log10(np.maximum(np.asarray(img, float), 1) / I0)
    n = np.cross(norm.S_target[:, 0], norm.S_target[:, 1]); n /= np.linalg.norm(n)
    if n[2] < 0:
        n = -n
    C = np.array([crete(od[..., k], mpp) for k in range(3)])
    f["lamelles_elast_mm_mm2"] = _elast(np.minimum(crete(od @ n, mpp), C[0]), G, od, mpp)
    f["lamelles_neutres_part"] = _part(C, G)
    return f
