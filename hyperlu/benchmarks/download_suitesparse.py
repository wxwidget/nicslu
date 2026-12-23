#!/usr/bin/env python3
"""
Download the 3-split SuiteSparse Matrix Collection benchmark (51 matrices total):
  - dev     (21 matrices): development & profiling split
  - heldout (15 matrices): anti-overfitting validation split
  - blind   (15 matrices): strictly unseen final evaluation split

Covers 5 domains (Circuit, Power_Grid, PDE_FEM, CFD_Unsym, Complex_EM)
and 3 difficulty levels (Easy, Medium, Hard).
"""

import argparse
import concurrent.futures
import os
import shutil
import subprocess
import tarfile

SUITE = [
    # DEV (21 matrices)
    ("dev", "Circuit", "Easy", 0, "Hamm", "add20"),
    ("dev", "Circuit", "Easy", 0, "Hamm", "add32"),
    ("dev", "Circuit", "Medium", 0, "Hamm", "memplus"),
    ("dev", "Circuit", "Hard", 0, "Hamm", "scircuit"),
    ("dev", "Circuit", "Hard", 0, "ATandT", "twotone"),
    ("dev", "Power_Grid", "Easy", 0, "HB", "685_bus"),
    ("dev", "Power_Grid", "Easy", 0, "HB", "1138_bus"),
    ("dev", "Power_Grid", "Medium", 0, "HB", "bcsstk18"),
    ("dev", "Power_Grid", "Hard", 0, "AMD", "G2_circuit"),
    ("dev", "PDE_FEM", "Easy", 0, "HB", "nos5"),
    ("dev", "PDE_FEM", "Medium", 0, "Boeing", "crystm02"),
    ("dev", "PDE_FEM", "Medium", 0, "GHS_psdef", "wathen100"),
    ("dev", "PDE_FEM", "Hard", 0, "Nasa", "nasasrb"),
    ("dev", "CFD_Unsym", "Easy", 0, "HB", "sherman5"),
    ("dev", "CFD_Unsym", "Medium", 0, "Wang", "wang4"),
    ("dev", "CFD_Unsym", "Medium", 0, "FIDAP", "ex33"),
    ("dev", "CFD_Unsym", "Hard", 0, "Norris", "torso2"),
    ("dev", "Complex_EM", "Easy", 1, "HB", "young4c"),
    ("dev", "Complex_EM", "Medium", 1, "Bai", "qc2534"),
    ("dev", "Complex_EM", "Medium", 1, "Okunbor", "aft02"),
    ("dev", "Complex_EM", "Hard", 1, "FEMLAB", "waveguide3D"),
    # HELD-OUT (15 matrices)
    ("heldout", "Circuit", "Easy", 0, "Rajat", "rajat12"),
    ("heldout", "Circuit", "Medium", 0, "Hamm", "bcircuit"),
    ("heldout", "Circuit", "Hard", 0, "ATandT", "onetone2"),
    ("heldout", "Power_Grid", "Easy", 0, "HB", "bcsstk14"),
    ("heldout", "Power_Grid", "Medium", 0, "HB", "bcsstk16"),
    ("heldout", "Power_Grid", "Hard", 0, "GHS_psdef", "apache1"),
    ("heldout", "PDE_FEM", "Easy", 0, "HB", "nos7"),
    ("heldout", "PDE_FEM", "Medium", 0, "Boeing", "msc10848"),
    ("heldout", "PDE_FEM", "Hard", 0, "Williams", "cant"),
    ("heldout", "CFD_Unsym", "Easy", 0, "HB", "sherman3"),
    ("heldout", "CFD_Unsym", "Medium", 0, "Norris", "lung2"),
    ("heldout", "CFD_Unsym", "Hard", 0, "Goodwin", "rim"),
    ("heldout", "Complex_EM", "Easy", 1, "HB", "young1c"),
    ("heldout", "Complex_EM", "Medium", 1, "Cote", "mplate"),
    ("heldout", "Complex_EM", "Hard", 1, "QCD", "conf5_0-4x4-10"),
    # BLIND (15 matrices - strictly unseen)
    ("blind", "Circuit", "Easy", 0, "Bomhof", "circuit_1"),
    ("blind", "Circuit", "Medium", 0, "Bomhof", "circuit_3"),
    ("blind", "Circuit", "Hard", 0, "Hamm", "hcircuit"),
    ("blind", "Power_Grid", "Easy", 0, "HB", "494_bus"),
    ("blind", "Power_Grid", "Medium", 0, "HB", "bcsstk17"),
    ("blind", "Power_Grid", "Hard", 0, "Boeing", "bcsstk36"),
    ("blind", "PDE_FEM", "Easy", 0, "HB", "nos6"),
    ("blind", "PDE_FEM", "Medium", 0, "FIDAP", "ex11"),
    ("blind", "PDE_FEM", "Hard", 0, "Boeing", "crystm03"),
    ("blind", "CFD_Unsym", "Easy", 0, "HB", "sherman4"),
    ("blind", "CFD_Unsym", "Medium", 0, "Wang", "wang3"),
    ("blind", "CFD_Unsym", "Hard", 0, "FEMLAB", "poisson3Db"),
    ("blind", "Complex_EM", "Easy", 1, "HB", "young2c"),
    ("blind", "Complex_EM", "Medium", 1, "Bai", "mhd1280a"),
    ("blind", "Complex_EM", "Hard", 1, "QCD", "conf5_0-4x4-14"),
]


def download_one(item, data_dir):
    split, cat, diff, is_c, grp, name = item
    split_dir = os.path.join(data_dir, split)
    os.makedirs(split_dir, exist_ok=True)
    out_mtx = os.path.abspath(os.path.join(split_dir, f"{name}.mtx"))
    if os.path.exists(out_mtx):
        return (split, f"{name} {cat} {diff} {is_c} {out_mtx}\n")

    url = f"https://suitesparse-collection-website.herokuapp.com/MM/{grp}/{name}.tar.gz"
    tgz = os.path.join(split_dir, f"{name}.tar.gz")
    print(f"Downloading {split}/{grp}/{name}...", flush=True)
    subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", tgz, url], check=True)
    with tarfile.open(tgz, "r:gz") as tf:
        target = None
        for m in tf.getmembers():
            if m.name.endswith(f"/{name}.mtx") or m.name == f"{name}.mtx":
                target = m
                break
        if target is None:
            raise RuntimeError(f"No {name}.mtx in {tgz}")
        with tf.extractfile(target) as src, open(out_mtx, "wb") as dst:
            shutil.copyfileobj(src, dst)
    os.remove(tgz)
    return (split, f"{name} {cat} {diff} {is_c} {out_mtx}\n")


def main():
    ap = argparse.ArgumentParser(description="Download SuiteSparse benchmark matrices")
    ap.add_argument("--split", choices=["dev", "heldout", "blind", "all"], default="all")
    ap.add_argument("--data-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    os.makedirs(args.data_dir, exist_ok=True)
    items = [x for x in SUITE if args.split == "all" or x[0] == args.split]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(lambda it: download_one(it, args.data_dir), items))

    by_split = {}
    for sp, line in results:
        by_split.setdefault(sp, []).append(line)

    for sp, lines in by_split.items():
        list_path = os.path.join(args.data_dir, f"{sp}.list")
        with open(list_path, "w") as f:
            f.writelines(lines)
        print(f"Wrote {list_path} ({len(lines)} matrices)")


if __name__ == "__main__":
    main()
