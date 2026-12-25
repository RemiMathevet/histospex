"""Le catalogue (dims_catalogue.EXISTANTES) doit décrire exactement les dimensions que renvoie dims_determ.regions().
Usage : python test_catalogue.py   (échoue si une dimension est ajoutée, retirée ou renommée sans mettre le catalogue à jour)"""
import numpy as np

import chroma
import dims_catalogue as C
import dims_determ as DD
import anneaux as AN
import energie as EN
import tourbillons as TB
import courbure as CB
import pavage as PV
import semis as SM
import noyaux_contexte as NC
import compartiments_fins as CF
import debris as DBR
import compartiments as CO
import objets as OB
import noyaux as NY
import marques as MQ
import couplage as CP
import polarite as PO
import pigment as PG
import globules as GL
import cercles as CE
import lamelles as LA


def main():
    S = np.column_stack([[0.65, 0.70, 0.29], [0.09, 0.99, 0.11], [0.10, 0.21, 0.97]])
    S /= np.linalg.norm(S, axis=0)
    I0 = np.array([240., 240., 240.])
    norm = chroma.CHROMA({"I0": I0.tolist(), "stats": {"mu": [0.] * 3, "sigma": [1.] * 3},
                          "stain_vectors": dict(zip("HES", S.T.tolist()))})
    rng = np.random.default_rng(0)
    od = np.zeros((224, 224, 3)) + 0.35 * S[:, 1]                       # stroma éosinophile
    yy, xx = np.indices((224, 224))
    for cy, cx in rng.integers(10, 214, (60, 2)):                       # noyaux
        od[(yy - cy) ** 2 + (xx - cx) ** 2 < 16] = 0.9 * S[:, 0]
    img = np.clip(I0 * 10.0 ** -od, 0, 255).astype(np.uint8)
    f = DD.regions(norm, img, np.ones((224, 224), int), mpp=0.5, I0=I0)[1]
    renvoyees = set(f)
    cites = {n.strip() for t in C.EXISTANTES.values() for g, _ in t for n in g.split(",")}
    assert renvoyees == cites, f"manquantes au catalogue : {sorted(renvoyees - cites)} ; inconnues : {sorted(cites - renvoyees)}"
    assert set(C.EXISTANTES) <= set(C.TYPES) and set(C.CANDIDATES) <= set(C.TYPES)
    import itertools, re
    def etendre(motif):  # « blobs_<clairs|roses>_<R>um » -> tous les noms ; <R> = anneaux.RAYONS_UM
        parts = re.split(r"(<[^>]+>)", motif)
        choix = [[str(r) for r in AN.RAYONS_UM] if p == "<R>" else sorted(cites) if p == "<EXISTANTES>"
                 else p[1:-1].split("|") if p.startswith("<") else [p] for p in parts]
        return {"".join(c) for c in itertools.product(*choix)}
    catalogue_nouvelles = set().union(*(etendre(n.strip()) for v in C.NOUVELLES.values() for g, _ in v for n in g.split(",")))
    code = set(AN.noms()) | set(EN.noms()) | set(TB.noms()) | set(CB.noms()) | set(PV.noms()) | set(SM.noms()) | set(CO.noms()) | set(OB.noms()) | set(NY.noms()) | set(NC.noms()) | set(CF.noms()) | set(DBR.noms()) | set(PG.noms()) | set(GL.noms()) | set(MQ.noms()) | set(CP.noms()) | set(PO.noms()) | set(CE.noms()) | set(LA.noms())
    assert catalogue_nouvelles == code, (f"codées hors catalogue : {sorted(code - catalogue_nouvelles)} ; "
                                         f"catalogue sans code : {sorted(catalogue_nouvelles - code)}")
    assert set(C.NOUVELLES) <= set(C.TYPES)
    print(f"catalogue OK : {len(cites)} existantes, {len(code)} nouvelles codées (anneaux, énergie, tourbillons, courbure, pavage, semis, compartiments, objets, noyaux, noyaux_contexte, compartiments_fins, debris, marques), "
          f"{sum(len(v) for v in C.CANDIDATES.values())} groupes candidats")


if __name__ == "__main__":
    main()
