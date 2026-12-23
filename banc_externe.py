"""Banc externe du détecteur de noyaux contre des détecteurs publics, sur jeux annotés publics (vérité terrain).

Jeux (dossier BANC_NOYAUX, banc_externe_installer.sh ; mesure seulement, pas de redistribution) :
  nuinsseg  665 images 512² de 31 organes humains et souris, CC BY 4.0 ; zones « vagues » exclues ; µm/px non documenté,
            pris à 0,14 : caméra à pixel de 5,5 µm derrière un objectif 40× (0,1375) ; lymphocyte ≈ 43 px = 6 µm, noyaux
            malpighiens ≈ 85 px = 12 µm. ;
  pannuke   pli 3, au plus 60 patchs 256² par tissu (19 tissus), 0,25 µm/px, types de noyaux (5) ;
  monuseg   44 images 1000², 0,25 µm/px (StarDist H&E est entraîné sur MoNuSeg : biais signalé).
Méthodes : dimdet (noyaux.py v0.3), dimdet_ancien (seuil d'Otsu de dims_determ, via semis), qupath (0.7.1, détection
de cellules par partage des eaux, réglages par défaut H&E, noyaux seuls, qupath_noyaux.groovy), histomicstk (tutoriel
officiel : déconvolution, cDoG, max_clustering ; rayons convertis en µm ; avant-plan par Otsu sur le canal H au lieu du
seuil fixe 60, qui échoue sur les images pâles), stardist (2D_versatile_he, image remise à
0,25 µm/px par `scale`), cellpose (cpsam, GPU).
Calibration CHROMA H&E par groupe (organe NuInsSeg, image MoNuSeg, tissu PanNuke), mosaïque des images du groupe ;
ref_lame = médiane des niveau_patch du groupe.
Métriques : détection (centres appariés un pour un à ≤ 4 µm : P, R, F1), segmentation (PQ, appariement IoU > 0,5),
par organe / tissu, rappel par type de noyau (PanNuke), temps par image.

Usage :
  python banc_externe.py predire <methode> <jeu>   -> $BANC_NOYAUX/predictions/
  python banc_externe.py evaluer                   -> sorties/banc_externe/{resume.txt, *.csv}
"""
import csv, io, json, os, sys, time
from pathlib import Path

import numpy as np

D = Path(os.environ.get("BANC_NOYAUX", "bancs_noyaux"))
PRED = D / "predictions"
OUT = Path(__file__).with_name("sorties") / "banc_externe"
MPP = {"nuinsseg": 0.14, "pannuke": 0.25, "monuseg": 0.25}
TYPES_PN = ("néoplasique", "inflammatoire", "conjonctif", "mort", "épithélial")
APPARIE_UM, N_PN = 4.0, 60
METHODES = ("dimdet", "dimdet_ancien", "histomicstk", "qupath", "stardist", "cellpose")
QUPATH = Path.home() / "opt/QuPath/bin/QuPath"


# ---------------------------------------------------------------- jeux
def items(jeu):
    """-> liste de dicts {id, groupe, organe} (ordre fixe)."""
    if jeu == "nuinsseg":
        out = []
        for org in sorted(p.name for p in (D / "nuinsseg").iterdir() if (p / "tissue images").is_dir()):
            for f in sorted((D / "nuinsseg" / org / "tissue images").glob("*.png")):
                out.append({"id": f"{org}/{f.stem}", "groupe": org, "organe": org})
        return out
    if jeu == "pannuke":
        ty = np.load(D / "pannuke/Fold 3/images/fold3/types.npy")
        rng = np.random.default_rng(0)
        out = []
        for t in sorted(set(ty)):
            idx = np.flatnonzero(ty == t)
            for i in sorted(rng.choice(idx, min(N_PN, len(idx)), replace=False)):
                out.append({"id": str(i), "groupe": t, "organe": t})
        return out
    if jeu == "monuseg":
        import pyarrow.parquet as pq
        out = []
        for s in ("train", "test"):
            for k, p in enumerate(pq.read_table(D / f"monuseg/{s}.parquet", columns=["patient"]).column("patient").to_pylist()):
                out.append({"id": f"{s}/{k}", "groupe": f"{s}/{k}", "organe": s})
        return out
    raise ValueError(jeu)


_cache = {}


def charger(jeu, iid):
    """-> (image RGB uint8, vérité terrain étiquetée int32, masque à ignorer bool ou None, {étiquette: type} ou None)."""
    from PIL import Image
    if jeu == "nuinsseg":
        import tifffile
        org, st = iid.split("/")
        img = np.asarray(Image.open(D / "nuinsseg" / org / "tissue images" / f"{st}.png").convert("RGB"))
        gt = tifffile.imread(D / "nuinsseg" / org / "label masks modify" / f"{st}.tif").astype(np.int32)
        v = D / "nuinsseg" / org / "vague areas" / "mask binary" / f"{st}.png"
        ign = np.asarray(Image.open(v).convert("L")) > 0 if v.exists() else None
        return img, gt, ign, None
    if jeu == "pannuke":
        if "pn" not in _cache:
            _cache["pn"] = (np.load(D / "pannuke/Fold 3/images/fold3/images.npy", mmap_mode="r"),
                            np.load(D / "pannuke/Fold 3/masks/fold3/masks.npy", mmap_mode="r"))
        ims, mks = _cache["pn"]
        i = int(iid)
        img = np.clip(np.asarray(ims[i]), 0, 255).astype(np.uint8)
        mk = np.asarray(mks[i])
        gt, types, n = np.zeros(img.shape[:2], np.int32), {}, 0
        for c in range(5):
            for v in np.unique(mk[..., c]):
                if v > 0:
                    n += 1
                    gt[mk[..., c] == v] = n
                    types[n] = c
        return img, gt, None, types
    if jeu == "monuseg":
        import pyarrow.parquet as pq
        s, k = iid.split("/")
        if s not in _cache:
            _cache[s] = pq.read_table(D / f"monuseg/{s}.parquet").to_pylist()
        r = _cache[s][int(k)]
        img = np.asarray(Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB"))
        gt = np.zeros(img.shape[:2], np.int32)
        for n, m in enumerate(r["instances"], 1):
            gt[np.asarray(Image.open(io.BytesIO(m["bytes"]))) > 0] = n
        return img, gt, None, None
    raise ValueError(jeu)


# ---------------------------------------------------------------- calibration CHROMA (copie de bibliotheque_lames/chroma_he.calibrer_rgb)
H0 = np.array([0.650, 0.704, 0.286]); E0 = np.array([0.072, 0.990, 0.105])
H0, E0 = H0 / np.linalg.norm(H0), E0 / np.linalg.norm(E0)


def calibrer_rgb(th):
    """Mosaïque RGB -> calibration CHROMA H&E (NMF à 2 colorants ancrée sur Ruifrok, 3e vecteur résiduel)."""
    from skimage.filters import threshold_otsu
    from sklearn.decomposition import NMF
    th = np.asarray(th, np.float64)
    mx, mn = th.max(-1), th.min(-1); sat = (mx - mn) / (mx + 1)
    tis = (sat > threshold_otsu(sat)) & (mx > 40)
    bg = ~tis & (mx > 180)
    # sans verre (patch tout en tissu : NuInsSeg, PanNuke), I0 = 99,5e centile de l'image et non 255 : avec 255 sur une
    # image dont le blanc est vers 210, toute la densité optique est décalée et le contraste des noyaux s'écrase
    # plancher 100, pas 180 : les images NuInsSeg (caméra sur microscope) sont sous-exposées, leur « blanc » est vers
    # (165, 150, 155)
    I0 = (np.clip(np.percentile(th[bg], 95, axis=0), 180, 255) if bg.sum() > 100
          else np.clip(np.percentile(th.reshape(-1, 3), 99.5, axis=0), 100, 255))
    od = -np.log10(np.clip(th[tis], 1, None) / I0)
    od = od[(od.sum(1) > 0.15) & (od.max(1) < 3)]
    od = od[np.random.default_rng(0).choice(len(od), min(200_000, len(od)), replace=False)]
    W0 = np.stack([H0, E0])
    A0 = np.clip(od @ np.linalg.pinv(W0), 1e-4, None)
    nmf = NMF(2, init="custom", max_iter=500, random_state=0).fit(od, W=A0, H=W0.copy())
    V = nmf.components_ / np.linalg.norm(nmf.components_, axis=1, keepdims=True)
    if V[0] @ H0 < V[1] @ H0:
        V = V[::-1]
    H, E = V
    R = np.cross(H, E); R /= np.linalg.norm(R)
    c = od @ np.linalg.inv(np.stack([H, E, R]))
    mu = [float(np.median(c[c[:, j] > 1e-4, j])) if (c[:, j] > 1e-4).sum() > 16 else 1e-3 for j in range(2)]
    mu.append(max(float(np.median(np.abs(c[:, 2]))), 1e-3))
    return {"I0": I0.tolist(), "stain_vectors": {"H": H.tolist(), "E": E.tolist(), "S": R.tolist()},
            "stats": {"mu": mu, "sigma": [1.0, 1.0, 1.0]}}


def calibrations(jeu, its):
    """{groupe: (calibration, ref_lame)} en cache JSON."""
    f = PRED / f"{jeu}_calibrations.json"
    out = {k: (v[0], v[1]) for k, v in json.load(open(f)).items()} if f.exists() else {}
    par = {}
    for it in its:
        par.setdefault(it["groupe"], []).append(it["id"])
    if set(par) <= set(out):            # le cache peut venir d'un essai partiel (BANC_N) : on complète les groupes absents
        return out
    sys.path.insert(0, str(Path(__file__).parent))
    import chroma, noyaux as NX
    for g, ids in par.items():
        if g in out:
            continue
        ims = [charger(jeu, i)[0] for i in ids[:12]]
        cal = calibrer_rgb(np.concatenate(ims, 1) if len({x.shape for x in ims}) == 1 else ims[0])
        norm = chroma.CHROMA(cal)
        niv = []
        for im in ims:
            d = norm.decompose(im, np.array(cal["I0"]))
            niv.append(NX.niveau_patch(d["H"], d["T"] > 0.05))
        out[g] = (cal, float(np.nanmedian(niv)))
    json.dump(out, open(f, "w"))
    return out


# ---------------------------------------------------------------- méthodes
def _dimdet(args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.path.insert(0, str(Path(__file__).parent))
    import chroma, dims_determ as DD, noyaux as NX, semis as SM
    from skimage.measure import label
    jeu, iid, cal, ref, methode = args[:5]
    if len(args) > 5:                                          # réglage (regler) : facteur du seuil, part du second étage
        f_, pf_, fp_ = (*args[5], args[5][0])[:3]               # facteur de κ, second étage, facteur du plancher
        NX.KAPPA, NX.PLANCHER, NX.PALE_FRAC = 0.25 * f_, 0.2 * fp_, pf_   # relatifs aux valeurs v0.3 (0,25 / 0,2)
    img = charger(jeu, iid)[0]
    mpp = MPP[jeu]
    t0 = time.time()
    norm, I0 = chroma.CHROMA(cal), np.array(cal["I0"])
    d = norm.decompose(img, I0)
    tissu = d["T"] > 0.05
    if methode == "dimdet":
        lab, *_ = NX.segmenter(d["H"], tissu, DD.masque_eosine_dense(img), mpp, ref)
        ids = NX.mesures(lab, d["H"], d["E"], d["T"], tissu, mpp)["id"].astype(int)
        lut = np.zeros(lab.max() + 1, np.int32); lut[ids] = np.arange(1, len(ids) + 1)
        lab = lut[lab]
    else:                                   # ancien : composantes du masque de dims_determ, ≥ 15 µm² (seuil de regions)
        lab = label(SM.masque_noyaux(norm, img, mpp, I0=I0, d=d)[0], connectivity=2)
        a = np.bincount(lab.ravel()) * mpp * mpp
        lut = np.zeros(len(a), np.int32); ok = np.flatnonzero(a >= 15.0); ok = ok[ok > 0]
        lut[ok] = np.arange(1, len(ok) + 1)
        lab = lut[lab]
    return iid, lab.astype(np.uint16), time.time() - t0


def _histomicstk(args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import histomicstk as htk
    from scipy import ndimage as ndi
    jeu, iid = args[:2]
    img, mpp = charger(jeu, iid)[0], MPP[jeu]
    t0 = time.time()
    cm = htk.preprocessing.color_deconvolution.stain_color_map
    W = np.array([cm["hematoxylin"], cm["eosin"], cm["null"]]).T
    nuc = htk.preprocessing.color_deconvolution.color_deconvolution(img, W).Stains[:, :, 0].astype(float)
    from skimage.filters import threshold_otsu                # tutoriel : seuil fixe 60, régions géantes sur image pâle
    fg = ndi.binary_fill_holes(nuc < threshold_otsu(nuc))
    rmin, rmax = 2.5 / mpp, 3.75 / mpp                         # tutoriel : 10 et 15 px à 0,25 µm/px
    log_max, _ = htk.filters.shape.cdog(nuc, fg, sigma_min=rmin * np.sqrt(2), sigma_max=rmax * np.sqrt(2))
    seg, _, _ = htk.segmentation.nuclear.max_clustering(log_max, fg, int(round(2.5 / mpp)))
    seg = htk.segmentation.label.area_open(seg, int(round(5.0 / mpp ** 2))).astype(np.int32)   # 80 px à 0,25
    return iid, seg.astype(np.uint16), time.time() - t0


def regler(jeu, grille):
    """Réglage global du rappel de dimdet : pour chaque (facteur du seuil, part du second étage), détection sur tout le jeu,
    P / R / F1 / PQ agrégés -> sorties/banc_externe/reglage_<jeu>.csv. On choisit sur UN jeu, on vérifie sur les autres."""
    from multiprocessing import get_context
    OUT.mkdir(parents=True, exist_ok=True)
    its = items(jeu)
    cals = calibrations(jeu, its)
    verite = {it["id"]: charger(jeu, it["id"]) for it in its}
    lignes = []
    with get_context("spawn").Pool(int(os.environ.get("BANC_PROC", "10"))) as p:
        for g in grille:
            res = dict((iid, lab) for iid, lab, _ in p.imap_unordered(
                _dimdet, [(jeu, it["id"], *cals[it["groupe"]], "dimdet", g) for it in its], chunksize=4))
            ng = np_ = tp = 0; s = ptp = pfp = pfn = 0.0
            for iid, (img, gt, ign, _) in verite.items():
                gc, _ = centres(gt, MPP[jeu]); pc, _ = centres(res[iid], MPP[jeu])
                g2, p2 = gt.copy(), res[iid].astype(np.int32)
                if ign is not None:
                    k = lambda c: ~ign[np.clip((c[:, 0] / MPP[jeu]).astype(int), 0, gt.shape[0] - 1),
                                       np.clip((c[:, 1] / MPP[jeu]).astype(int), 0, gt.shape[1] - 1)] if len(c) else np.zeros(0, bool)
                    gc, pc = gc[k(gc)], pc[k(pc)]
                    g2[ign] = 0; p2[ign] = 0
                pa = apparier(pc, gc, APPARIE_UM)
                ng += len(gc); np_ += len(pc); tp += len(pa)
                a, b, c, d = pq(g2, p2); s += a; ptp += b; pfp += c; pfn += d
            P_, R_ = tp / max(np_, 1), tp / max(ng, 1)
            l = dict(jeu=jeu, facteur=g[0], second_etage=g[1], plancher=g[2] if len(g) > 2 else g[0], P=round(P_, 4), R=round(R_, 4),
                     F1=round(2 * P_ * R_ / max(P_ + R_, 1e-9), 4), PQ=round(s / max(ptp + 0.5 * pfp + 0.5 * pfn, 1e-9), 4))
            lignes.append(l)
            print(l, flush=True)
    with open(OUT / f"reglage_{jeu}.csv", "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(lignes[0])); w.writeheader(); w.writerows(lignes)


def predire(methode, jeu):
    PRED.mkdir(parents=True, exist_ok=True)
    its = items(jeu)
    if os.environ.get("BANC_N"):                               # essai rapide : 1 image sur k, BANC_N images
        its = its[::max(1, len(its) // int(os.environ["BANC_N"]))][:int(os.environ["BANC_N"])]
    f = PRED / f"{jeu}_{methode}.npz"
    res, temps = {}, {}
    if methode in ("dimdet", "dimdet_ancien", "histomicstk"):
        from multiprocessing import get_context
        cals = calibrations(jeu, its) if methode.startswith("dimdet") else {}
        fn = _dimdet if methode.startswith("dimdet") else _histomicstk
        args = [(jeu, it["id"], *cals.get(it["groupe"], (None, None)), methode) for it in its]
        with get_context("spawn").Pool(int(os.environ.get("BANC_PROC", "10"))) as p:
            for iid, lab, dt in p.imap_unordered(fn, args, chunksize=4):
                res[iid], temps[iid] = lab, dt
    elif methode == "stardist":
        from csbdeep.utils import normalize
        from stardist.models import StarDist2D
        m = StarDist2D.from_pretrained("2D_versatile_he")
        for it in its:
            img = charger(jeu, it["id"])[0]
            t0 = time.time()
            lab, _ = m.predict_instances(normalize(img, 1, 99.8, axis=(0, 1, 2)), scale=MPP[jeu] / 0.25, verbose=False)
            res[it["id"]], temps[it["id"]] = lab.astype(np.uint16), time.time() - t0
    elif methode == "cellpose":
        from cellpose import models
        m = models.CellposeModel(gpu=True)
        for it in its:
            img = charger(jeu, it["id"])[0]
            t0 = time.time()
            out = m.eval(img)
            res[it["id"]], temps[it["id"]] = np.asarray(out[0]).astype(np.uint16), time.time() - t0
    elif methode == "qupath":                                  # un lancement de QuPath par jeu, puis rastérisation
        import subprocess
        from PIL import Image
        from skimage.draw import polygon as poly
        base = D / "qupath" / jeu
        (base / "images").mkdir(parents=True, exist_ok=True)
        nom = {it["id"]: it["id"].replace("/", "__") for it in its}
        tailles = {}
        for it in its:
            img = charger(jeu, it["id"])[0]
            tailles[it["id"]] = img.shape[:2]
            f_ = base / "images" / f"{nom[it['id']]}.png"
            if not f_.exists():
                Image.fromarray(img).save(f_)
        r = subprocess.run([str(QUPATH), "script", str(Path(__file__).with_name("qupath_noyaux.groovy")),
                            "--args", f"[{base / 'images'},{base / 'geojson'},{MPP[jeu]}]"], capture_output=True, text=True)
        dts = {}                                               # « QUPATH <nom avec espaces>.png <n> <secondes> »
        for l in r.stdout.splitlines():
            if l.startswith("QUPATH "):
                n_, _, dt_ = l[7:].rsplit(" ", 2)
                dts[n_[:-4]] = float(dt_)
        for it in its:
            lab = np.zeros(tailles[it["id"]], np.int32)
            g_ = base / "geojson" / f"{nom[it['id']]}.geojson"
            feats = json.load(open(g_))["features"] if g_.exists() else []
            for k, ft in enumerate(feats, 1):
                geo = ft["geometry"]
                for pl in ([geo["coordinates"]] if geo["type"] == "Polygon" else geo["coordinates"] if geo["type"] == "MultiPolygon" else []):
                    xy = np.asarray(pl[0], float)
                    rr, cc = poly(xy[:, 1], xy[:, 0], lab.shape)
                    lab[rr, cc] = k
            res[it["id"]], temps[it["id"]] = lab.astype(np.uint16), dts.get(nom[it["id"]], np.nan)
    else:
        raise ValueError(methode)
    np.savez_compressed(f, ids=np.array(list(res)), temps=np.array([temps[k] for k in res]),
                        **{f"p{i}": res[k] for i, k in enumerate(res)})
    print(f"écrit {f} : {len(res)} images, {np.median(list(temps.values())):.2f} s médian par image", flush=True)


# ---------------------------------------------------------------- évaluation
def centres(lab, mpp):
    from scipy import ndimage as ndi
    n = int(lab.max())
    if n == 0:
        return np.zeros((0, 2)), np.zeros(0, int)
    ids = np.unique(lab[lab > 0])
    c = np.array(ndi.center_of_mass(np.ones_like(lab), lab, ids)) * mpp
    return c, ids


def apparier(a, b, d):
    """Paires (i, j) un pour un, gloutonnes par distance croissante, à ≤ d."""
    from scipy.spatial import cKDTree
    if len(a) == 0 or len(b) == 0:
        return []
    pr = sorted((dd, i, j) for i, js in enumerate(cKDTree(b).query_ball_point(a, d)) for j in js
                for dd in [np.hypot(*(a[i] - b[j]))])
    ua, ub, out = set(), set(), []
    for dd, i, j in pr:
        if i not in ua and j not in ub:
            ua.add(i); ub.add(j); out.append((i, j))
    return out


def pq(gt, pr):
    """(somme des IoU des paires IoU > 0,5, TP, FP, FN)."""
    g, p = gt.ravel().astype(np.int64), pr.ravel().astype(np.int64)
    k = (g > 0) & (p > 0)
    inter = np.bincount(g[k] * (p.max() + 1) + p[k])
    ag, ap = np.bincount(g), np.bincount(p)
    s, tp = 0.0, 0
    for code in np.flatnonzero(inter):
        i, j = divmod(int(code), int(p.max()) + 1)
        iou = inter[code] / (ag[i] + ap[j] - inter[code])
        if iou > 0.5:
            s += iou; tp += 1
    ng, npr = len(np.unique(g[g > 0])), len(np.unique(p[p > 0]))
    return s, tp, npr - tp, ng - tp


def evaluer():
    OUT.mkdir(parents=True, exist_ok=True)
    lignes, rows = [f"Banc externe, appariement des centres ≤ {APPARIE_UM} µm ; PQ à IoU > 0,5"], []
    for jeu in ("nuinsseg", "monuseg", "pannuke"):
        its = items(jeu)
        mpp = MPP[jeu]
        preds = {}
        for m in METHODES:
            f = PRED / f"{jeu}_{m}.npz"
            if f.exists():
                z = np.load(f)
                preds[m] = ({k: z[f"p{i}"] for i, k in enumerate(z["ids"])}, float(np.median(z["temps"])))
        if not preds:
            continue
        acc = {m: dict(ng=0, np=0, tp=0, s=0.0, ptp=0, pfp=0, pfn=0, org={}, typ=np.zeros((5, 2))) for m in preds}
        for it in its:
            img, gt, ign, types = charger(jeu, it["id"])
            gc, gid = centres(gt, mpp)
            if ign is not None and len(gc):
                k = ~ign[np.clip((gc[:, 0] / mpp).astype(int), 0, gt.shape[0] - 1), np.clip((gc[:, 1] / mpp).astype(int), 0, gt.shape[1] - 1)]
                gc, gid = gc[k], gid[k]
            for m, (P, _) in preds.items():
                if it["id"] not in P:
                    continue
                pr = P[it["id"]]
                pc = pr if pr.ndim == 2 and pr.shape[1] == 2 and pr.dtype.kind == "f" else centres(pr, mpp)[0]
                if ign is not None and len(pc):
                    pc = pc[~ign[np.clip((pc[:, 0] / mpp).astype(int), 0, gt.shape[0] - 1), np.clip((pc[:, 1] / mpp).astype(int), 0, gt.shape[1] - 1)]]
                pa = apparier(pc, gc, APPARIE_UM)
                a = acc[m]
                a["ng"] += len(gc); a["np"] += len(pc); a["tp"] += len(pa)
                o = a["org"].setdefault(it["organe"], [0, 0, 0])
                o[0] += len(gc); o[1] += len(pc); o[2] += len(pa)
                if types is not None:
                    vus = {gid[j] for _, j in pa}
                    for g_, t_ in types.items():
                        if g_ in set(gid):
                            a["typ"][t_, 0] += 1; a["typ"][t_, 1] += g_ in vus
                if not (pr.ndim == 2 and pr.dtype.kind == "f"):
                    g2 = gt.copy()
                    p2 = pr.astype(np.int32).copy()
                    if ign is not None:
                        g2[ign] = 0; p2[ign] = 0
                    s, tp, fp, fn = pq(g2, p2)
                    a["s"] += s; a["ptp"] += tp; a["pfp"] += fp; a["pfn"] += fn
        lignes.append(f"\n{jeu} ({len(its)} images, {MPP[jeu]} µm/px)")
        lignes.append(f"  {'méthode':<14} {'P':>5} {'R':>5} {'F1':>5} {'PQ':>5} {'comptes':>8} {'s/image':>8}")
        for m, a in acc.items():
            P_, R_ = a["tp"] / max(a["np"], 1), a["tp"] / max(a["ng"], 1)
            F = 2 * P_ * R_ / max(P_ + R_, 1e-9)
            PQ = a["s"] / max(a["ptp"] + 0.5 * a["pfp"] + 0.5 * a["pfn"], 1e-9) if a["ptp"] + a["pfp"] + a["pfn"] else float("nan")
            lignes.append(f"  {m:<14} {P_:5.2f} {R_:5.2f} {F:5.2f} {PQ:5.2f} {a['np'] / max(a['ng'], 1):7.2f}× {preds[m][1]:8.2f}")
            rows.append(dict(jeu=jeu, methode=m, P=round(P_, 4), R=round(R_, 4), F1=round(F, 4), PQ=round(PQ, 4),
                             comptes=round(a["np"] / max(a["ng"], 1), 3), s_image=round(preds[m][1], 3)))
            for org, (ng, np_, tp) in sorted(a["org"].items()):
                p2, r2 = tp / max(np_, 1), tp / max(ng, 1)
                rows.append(dict(jeu=jeu, methode=m, organe=org, P=round(p2, 4), R=round(r2, 4),
                                 F1=round(2 * p2 * r2 / max(p2 + r2, 1e-9), 4), comptes=round(np_ / max(ng, 1), 3)))
            if jeu == "pannuke":
                lignes.append("      rappel par type : " + ", ".join(f"{TYPES_PN[t]} {a['typ'][t, 1] / max(a['typ'][t, 0], 1):.2f} ({int(a['typ'][t, 0])})" for t in range(5)))
    cles = sorted({k for r in rows for k in r}, key=["jeu", "methode", "organe", "P", "R", "F1", "PQ", "comptes", "s_image"].index)
    with open(OUT / "resultats.csv", "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=cles); w.writeheader(); w.writerows(rows)
    txt = "\n".join(lignes)
    (OUT / "resume.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    if sys.argv[1] == "predire":
        predire(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "regler":            # regler <jeu> "f1:pf1,f2:pf2,…"
        regler(sys.argv[2], [tuple(float(x) for x in g.split(":")) for g in sys.argv[3].split(",")])
    else:
        evaluer()
