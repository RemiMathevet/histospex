"""La V1 de DimDet : quelles dims garder parmi celles que calcule dims_tuile.toutes (24/12/2026).

    f = dims_v1.filtrer(dims_tuile.toutes(N, img, mpp, I0, ref_lame))
    f = dims_v1.filtrer(f, un_scanner=True)      # centre à un seul scanner : 46 dims de plus

dims_v1.csv donne le statut et la raison pour chaque dim ; ELAGAGE_V1.md l'explique. Contrôle : python test_dims_v1.py
"""
import csv
from pathlib import Path

with open(Path(__file__).with_name("dims_v1.csv"), encoding="utf-8", newline="") as h:
    V1 = {r["dim"]: r for r in csv.DictReader(h)}


def liste(un_scanner=False, grande_surface=False):
    s = {"defaut"} | ({"un_scanner"} if un_scanner else set()) | ({"grande_surface"} if grande_surface else set())
    return [d for d, r in V1.items() if r["statut"] in s]


def filtrer(f, **options):
    return {d: f[d] for d in liste(**options)}
