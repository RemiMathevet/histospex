"""DimDet, famille « énergie et entropie par canal » (v0.1, recherche ; 19/12/2026).

Canaux : décomposition CHROMA de la lame (concentrations H, E, S, T ; S = safran en HES, NaN sur une H&E).
Cartes :
  - énergie de détail E_c,σ = G_2σ ∗ (G_σ ∗ c − G_2σ ∗ c)² (bande de différence de gaussiennes, lissée), σ ∈ SIGMAS_UM ;
  - entropie locale (bits) de la concentration quantifiée sur 16 niveaux dans [0, 2], disque de rayon RAYONS_ENT_UM.
Dimensions (rayons / σ gardés si ≥ 0,7 px et ≤ 1/8 du patch ; sinon NaN) :
  - energie_<c>_<σ>um_p10 / p50 / p90 (log10 de l'énergie) ; entropie_<c>_<r>um_p10 / p50 / p90 ;
  - spectre_energie_<c> = log10(énergie médiane à σ fin / à σ grossier) : granularité ;
  - vide_vrai_part : T < 0,15 et entropie T, H, E < 1 bit (disque fin) et énergie fine de T basse ;
  - matrice_homogene_part : E ≥ 0,15, entropie E < 1 bit et énergie fine de E basse (colloïde, œdème, hyalin) ;
  - lache_texture_part : T < 0,4 et entropie E ≥ 1,5 bit (stroma lâche, pâle mais texturé) ;
  - nettete_globale : log10 de l'énergie fine médiane de T sur le tissu (T ≥ 0,15).
Seuils en unités de concentration CHROMA (calibration de la lame) ; « énergie basse » = < ENERGIE_BASSE.
Filtres gaussiens et disques isotropes : invariance D4 vérifiée par test_energie.py.
"""
import numpy as np

from tampon import canal, flou, garder, lisse, matiere, safran

try:                                        # facultatif, comme dans chroma.py : sans lui, scikit-image (plus lent)
    from numba import njit
except ImportError:
    njit = None

CANAUX = ("H", "E", "S", "T")
SIGMAS_UM = (1.0, 4.0, 16.0, 32.0, 64.0)   # 32 et 64 µm (21/12) : champs à 4 et 8 µm/px (gardés si ≤ 1/8 du patch)
RAYONS_ENT_UM = (4.0, 16.0, 32.0, 64.0)
SPECTRE_MAX_UM = 16.0                       # spectre_energie entre échelles ≤ 16 µm : sens inchangé depuis la v0.1
NIVEAUX, C_MAX = 16, 2.0
T_VIDE, T_PALE, E_MIN, ENT_BAS, ENT_HAUT, ENERGIE_BASSE = 0.08, 0.4, 0.15, 1.0, 1.5, 5e-4  # ENT_HAUT calé sur GTEx : p90 E ≈ 1,6-2,2 bits ; T_VIDE = T_FRANC de compartiments_fins


def noms():
    out = []
    for c in CANAUX:
        out += [f"energie_{c}_{s:g}um_p{q}" for s in SIGMAS_UM for q in (10, 50, 90)]
        out += [f"entropie_{c}_{r:g}um_p{q}" for r in RAYONS_ENT_UM for q in (10, 50, 90)]
        out.append(f"spectre_energie_{c}")
    return out + ["vide_vrai_part", "matrice_homogene_part", "lache_texture_part", "nettete_globale"]


def _energie(x, sp, d=None):
    f = lambda: flou((lisse(x, sp, d) - lisse(x, 2 * sp, d)) ** 2, 2 * sp)
    c = canal(d, x)
    return f() if c is None else garder(d, ("_energie", c, float(sp)), f)


def _entropie_disque(q, r, n):
    """Entropie (bits) de q (niveaux 0 à n − 1) dans le disque de rayon r px, tronqué au bord : même formule et même ordre de
    sommation que skimage.filters.rank.entropy, qui parcourt 256 niveaux ; histogramme glissant le long des lignes."""
    h, w = q.shape
    out = np.zeros((h, w))
    demi = np.array([int(np.sqrt(r * r - k * k)) for k in range(-r, r + 1)])
    while True:                                 # arrondi de sqrt : demi-corde exacte du disque k² + j² ≤ r²
        k = np.arange(-r, r + 1)
        trop, peu = demi * demi + k * k > r * r, (demi + 1) ** 2 + k * k <= r * r
        if not (trop.any() or peu.any()):
            break
        demi = demi - trop + peu
    plein = int((2 * demi + 1).sum())
    table = np.zeros(plein + 1)
    for c in range(1, plein + 1):
        table[c] = c / plein * np.log(c / plein) / 0.6931471805599453
    for y in range(h):
        hi, pop = np.zeros(n, np.int64), 0
        k0, k1 = max(-r, -y), min(r, h - 1 - y)
        for k in range(k0, k1 + 1):
            for j in range(0, min(demi[k + r], w - 1) + 1):
                hi[q[y + k, j]] += 1
                pop += 1
        for x in range(w):
            if x:
                for k in range(k0, k1 + 1):
                    a, b = x - 1 - demi[k + r], x + demi[k + r]
                    if a >= 0:
                        hi[q[y + k, a]] -= 1
                        pop -= 1
                    if b < w:
                        hi[q[y + k, b]] += 1
                        pop += 1
            e = 0.0
            if pop == plein:
                for i in range(n):
                    e -= table[hi[i]]
            else:
                for i in range(n):
                    if hi[i]:
                        p = hi[i] / pop
                        e -= p * np.log(p) / 0.6931471805599453
            out[y, x] = e
    return out


if njit is not None:
    _entropie_disque = njit(cache=True)(_entropie_disque)


def _entropie(x, rp):
    q = np.clip(np.floor(x / C_MAX * NIVEAUX), 0, NIVEAUX - 1).astype(np.uint8)
    if njit is not None:
        return _entropie_disque(q, int(round(rp)), NIVEAUX)
    from skimage.filters.rank import entropy
    from skimage.morphology import disk
    return entropy(q, disk(int(round(rp))))


def cartes(d, mpp, h, w):
    """-> ({(c, σ_um): carte d'énergie}, {(c, r_um): carte d'entropie}) pour les échelles gardées."""
    En, Ent = {}, {}
    for c in CANAUX:
        if c == "S" and not safran(d):          # H&E : S n'est qu'un résidu
            continue
        x = np.asarray(d[c], np.float64)
        for s in SIGMAS_UM:
            sp = s / mpp
            if 0.7 <= sp <= min(h, w) / 8:
                En[(c, s)] = _energie(x, sp, d)
        for r in RAYONS_ENT_UM:
            rp = r / mpp
            if 0.7 <= rp <= min(h, w) / 8:
                Ent[(c, r)] = _entropie(x, rp)
    return En, Ent


def energie(norm, img, mpp, I0=None, d=None):
    d = norm.decompose(img, I0) if d is None else d
    h, w = np.asarray(d["T"]).shape
    En, Ent = cartes(d, mpp, h, w)
    f = {n: np.nan for n in noms()}
    q = lambda m, p: float(np.percentile(m, p))
    for (c, s), m in En.items():
        lm = np.log10(m + 1e-9)
        for p in (10, 50, 90):
            f[f"energie_{c}_{s:g}um_p{p}"] = q(lm, p)
    for (c, r), m in Ent.items():
        for p in (10, 50, 90):
            f[f"entropie_{c}_{r:g}um_p{p}"] = q(m, p)
    for c in CANAUX:
        sig = [s for s in SIGMAS_UM if (c, s) in En and s <= SPECTRE_MAX_UM]
        if len(sig) >= 2:
            f[f"spectre_energie_{c}"] = float(np.log10((np.median(En[(c, sig[0])]) + 1e-9) / (np.median(En[(c, sig[-1])]) + 1e-9)))
    T, E = np.asarray(d["T"]), np.asarray(d["E"])
    s0 = next((s for s in SIGMAS_UM if ("T", s) in En), None)
    r0 = next((r for r in RAYONS_ENT_UM if ("T", r) in Ent), None)
    if s0 is not None and r0 is not None:
        bas_T, bas_E = En[("T", s0)] < ENERGIE_BASSE, En[("E", s0)] < ENERGIE_BASSE
        lisse = lambda c: Ent[(c, r0)] < ENT_BAS
        f["vide_vrai_part"] = float(np.mean((matiere(d, mpp) < T_VIDE) & lisse("T") & lisse("H") & lisse("E") & bas_T))
        f["matrice_homogene_part"] = float(np.mean((E >= E_MIN) & lisse("E") & bas_E))
        f["lache_texture_part"] = float(np.mean((T < T_PALE) & (Ent[("E", r0)] >= ENT_HAUT)))
        tissu = matiere(d, mpp) >= T_VIDE
        f["nettete_globale"] = float(np.log10(np.median(En[("T", s0)][tissu]) + 1e-9)) if tissu.mean() > 0.05 else np.nan
    return f
