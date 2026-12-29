#!/usr/bin/env python3
"""
Unified comparison & heldout evaluation script for HyperLU vs:
  - Open-source SOTA: SuiteSparse KLU, SuiteSparse UMFPACK
  - Commercial/Closed SOTA: NICSLU 202110, CKTSO
"""

import argparse
import math
import sys


def load_csv(paths):
    data = {}
    for p in paths:
        if not p:
            continue
        with open(p) as f:
            for line in f:
                if not line.startswith("CSV,"):
                    continue
                ps = line.strip().split(",")
                if len(ps) < 20:
                    continue
                solver, name, cat, diff = ps[1], ps[2], ps[3], ps[4]
                if solver in ("NICSLU_C", "HYPERLU", "HyperLU"):
                    solver = "HyperLU"
                is_c, n, nnz, ord_s = int(ps[5]), int(ps[6]), int(ps[7]), ps[8]
                vals = [float(x) for x in ps[9:15]]  # ana, f1, r1, f4, r4, sol
                nnz_lu, sn, relres, flops, status = (
                    float(ps[15]), int(ps[16]), float(ps[17]), float(ps[18]), ps[19]
                )
                key = (solver, name)
                if key not in data:
                    data[key] = dict(
                        solver=solver, name=name, cat=cat, diff=diff, is_c=is_c,
                        n=n, nnz=nnz, ord=ord_s, vals=vals, nnz_lu=nnz_lu, sn=sn,
                        relres=relres, flops=flops, status=status
                    )
                else:
                    cur = data[key]
                    if status == "OK" and cur["status"] != "OK":
                        data[key] = dict(
                            solver=solver, name=name, cat=cat, diff=diff, is_c=is_c,
                            n=n, nnz=nnz, ord=ord_s, vals=vals, nnz_lu=nnz_lu, sn=sn,
                            relres=relres, flops=flops, status=status
                        )
                    elif status == "OK":
                        for i in range(6):
                            if vals[i] > 0 and (cur["vals"][i] <= 0 or vals[i] < cur["vals"][i]):
                                cur["vals"][i] = vals[i]
    return data


def gm(xs):
    xs = [x for x in xs if x > 0 and math.isfinite(x)]
    if not xs:
        return float("nan")
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def detect_single_tag(paths):
    tags = set()
    for p in paths:
        if not p:
            continue
        with open(p) as f:
            for line in f:
                if line.startswith("CSV,"):
                    ps = line.strip().split(",")
                    if len(ps) >= 20:
                        tags.add(ps[1])
    return next(iter(tags)) if len(tags) == 1 else None


def main():
    ap = argparse.ArgumentParser(description="Compare HyperLU against open-source and SOTA solvers")
    ap.add_argument("--title", default="HyperLU Benchmark")
    ap.add_argument("--hyperlu", required=True, help="Comma-separated HyperLU CSV files")
    ap.add_argument("--baselines", required=True, help="Comma-separated baseline CSV files (KLU, UMFPACK, NICSLU_202110, CKTSO)")
    args = ap.parse_args()

    hy_paths = args.hyperlu.split(",")
    hy_data = load_csv(hy_paths)
    single_tag = detect_single_tag(hy_paths)
    if single_tag and single_tag not in ("HyperLU", "HYPERLU", "NICSLU_C"):
        remapped = {}
        for (sv, nm), rec in hy_data.items():
            if sv == single_tag:
                rec = dict(rec)
                rec["solver"] = "HyperLU"
                remapped[("HyperLU", nm)] = rec
            else:
                remapped[(sv, nm)] = rec
        hy_data = remapped

    D = {}
    D.update(hy_data)
    D.update(load_csv(args.baselines.split(",")))

    names = []
    seen = set()
    for p in hy_paths:
        with open(p) as f:
            for line in f:
                if line.startswith("CSV,"):
                    nm = line.split(",")[2]
                    if nm not in seen:
                        names.append(nm)
                        seen.add(nm)

    avail = [s for s in ("KLU", "UMFPACK", "NICSLU_202110", "CKTSO", "HYLU", "SUBTREELU")
             if any((s, nm) in D for nm in names)]
    mt_solvers = ("NICSLU_202110", "CKTSO", "HYLU", "SUBTREELU")

    print(f"=== {args.title} ({len(names)} SuiteSparse matrices) ===")
    print(f"Baselines detected: {', '.join(avail)}")
    hdr = f"{'Matrix':14s} {'Cat':10s} {'Diff':4s} {'C':1s} | {'HyperLU F1/F4/R4/Sol (ms)':26s} | {'KLU F1/Sol':13s} | {'UMF F1/Sol':13s} | {'O_2021 F4':9s} | {'CKTSO F4':8s} | {'HYLU F4':8s} | {'SubLU F4':8s} | {'Res(H)':7s}"
    print(hdr)
    print("-" * len(hdr))

    def fv(d, idx, dec=2):
        if not d or d["vals"][idx] <= 0:
            return "ERR"
        v = d["vals"][idx]
        return f"{v:.{dec}f}" if v < 1000 else f"{v:.0f}"

    for nm in names:
        h = D.get(("HyperLU", nm))
        if not h:
            continue
        klu = D.get(("KLU", nm))
        umf = D.get(("UMFPACK", nm))
        orig = D.get(("NICSLU_202110", nm))
        ckt = D.get(("CKTSO", nm))
        hyl = D.get(("HYLU", nm))
        sub = D.get(("SUBTREELU", nm))
        h_str = f"{fv(h,1)}/{fv(h,3)}/{fv(h,4)}/{fv(h,5,2)}"
        k_str = f"{fv(klu,1)}/{fv(klu,5,2)}" if klu else "-"
        u_str = f"{fv(umf,1)}/{fv(umf,5,2)}" if umf else "-"
        o_str = fv(orig, 3) if orig else "-"
        c_str = fv(ckt, 3) if ckt else "-"
        y_str = fv(hyl, 3) if hyl else "-"
        s_str = fv(sub, 3) if sub else "-"
        res_s = "ERR" if h["relres"] > 1e8 else f"{h['relres']:.0e}"
        print(f"{nm:14s} {h['cat']:10s} {h['diff'][:4]:4s} {'Z' if h['is_c'] else 'R'} | {h_str:26s} | {k_str:13s} | {u_str:13s} | {o_str:9s} | {c_str:8s} | {y_str:8s} | {s_str:8s} | {res_s:7s}")

    print("\nSUMMARY (Geometric Mean Speedup > 1.0x means HyperLU is FASTER):")
    for base in avail:
        idx_f = 3 if base in mt_solvers else 1
        idx_r = 4 if base in mt_solvers else 2
        ana_sp = gm([D[(base, nm)]["vals"][0] / D[("HyperLU", nm)]["vals"][0]
                     for nm in names if (base, nm) in D and ("HyperLU", nm) in D and D[(base, nm)]["vals"][0] > 0 and D[("HyperLU", nm)]["vals"][0] > 0])
        f1_sp = gm([D[(base, nm)]["vals"][1] / D[("HyperLU", nm)]["vals"][1]
                    for nm in names if (base, nm) in D and ("HyperLU", nm) in D and D[(base, nm)]["vals"][1] > 0 and D[("HyperLU", nm)]["vals"][1] > 0])
        r1_sp = gm([D[(base, nm)]["vals"][2] / D[("HyperLU", nm)]["vals"][2]
                    for nm in names if (base, nm) in D and ("HyperLU", nm) in D and D[(base, nm)]["vals"][2] > 0 and D[("HyperLU", nm)]["vals"][2] > 0])
        f4_sp = gm([D[(base, nm)]["vals"][idx_f] / D[("HyperLU", nm)]["vals"][3]
                    for nm in names if (base, nm) in D and ("HyperLU", nm) in D and D[(base, nm)]["vals"][idx_f] > 0 and D[("HyperLU", nm)]["vals"][3] > 0])
        r4_sp = gm([D[(base, nm)]["vals"][idx_r] / D[("HyperLU", nm)]["vals"][4]
                    for nm in names if (base, nm) in D and ("HyperLU", nm) in D and D[(base, nm)]["vals"][idx_r] > 0 and D[("HyperLU", nm)]["vals"][4] > 0])
        sol_sp = gm([D[(base, nm)]["vals"][5] / D[("HyperLU", nm)]["vals"][5]
                     for nm in names if (base, nm) in D and ("HyperLU", nm) in D and D[(base, nm)]["vals"][5] > 0 and D[("HyperLU", nm)]["vals"][5] > 0])
        ok_b = sum(1 for nm in names if (base, nm) in D and D[(base, nm)]["status"] == "OK" and D[(base, nm)]["relres"] < 1e-8)
        ok_h = sum(1 for nm in names if ("HyperLU", nm) in D and D[("HyperLU", nm)]["status"] == "OK" and D[("HyperLU", nm)]["relres"] < 1e-8)
        print(f"  vs {base:14s}: ANA={ana_sp:5.2f}x | F1={f1_sp:5.2f}x | R1={r1_sp:5.2f}x | F4={f4_sp:5.2f}x | R4={r4_sp:5.2f}x | Sol={sol_sp:5.2f}x | Pass: HyperLU {ok_h}/{len(names)} vs {base} {ok_b}/{len(names)}")

    print("\nEND-TO-END & REPEATED-REUSE HORIZON SUMMARY (T(K) = Ana + F + K*(RF + Sol), GM Speedup > 1.0x = HyperLU faster):")
    has_umf = False
    for base in avail:
        idx_f = 3 if base in mt_solvers else 1
        idx_r = 4 if base in mt_solvers else 2
        if base == "UMFPACK":
            has_umf = True
        e1_ratios, e4_ratios = [], []
        s10_ratios, s100_ratios, s1000_ratios = [], [], []
        for nm in names:
            if (base, nm) not in D or ("HyperLU", nm) not in D:
                continue
            hv = D[("HyperLU", nm)]["vals"]
            bv = D[(base, nm)]["vals"]
            if hv[0] > 0 and hv[1] > 0 and hv[5] > 0 and bv[0] > 0 and bv[1] > 0 and bv[5] > 0:
                e1_ratios.append((bv[0] + bv[1] + bv[5]) / (hv[0] + hv[1] + hv[5]))
            if hv[0] > 0 and hv[3] > 0 and hv[5] > 0 and bv[0] > 0 and bv[idx_f] > 0 and bv[5] > 0:
                e4_ratios.append((bv[0] + bv[idx_f] + bv[5]) / (hv[0] + hv[3] + hv[5]))
            rf_b = bv[idx_r] if bv[idx_r] > 0 else (bv[idx_f] if (base == "UMFPACK" and bv[idx_f] > 0) else -1.0)
            if hv[0] > 0 and hv[3] > 0 and hv[4] > 0 and hv[5] > 0 and bv[0] > 0 and bv[idx_f] > 0 and rf_b > 0 and bv[5] > 0:
                for k, lst in ((10, s10_ratios), (100, s100_ratios), (1000, s1000_ratios)):
                    tb = bv[0] + bv[idx_f] + k * (rf_b + bv[5])
                    th = hv[0] + hv[3] + k * (hv[4] + hv[5])
                    lst.append(tb / th)
        print(
            f"  vs {base:14s}: E1={gm(e1_ratios):5.2f}x | E4={gm(e4_ratios):5.2f}x | "
            f"SIM10={gm(s10_ratios):5.2f}x | SIM100={gm(s100_ratios):5.2f}x | "
            f"SIM1000={gm(s1000_ratios):5.2f}x | n={len(s100_ratios)}"
        )
    if has_umf:
        print("  Note: UMFPACK has no refactor API, so RF uses F1 (full numeric factorization per step).")


if __name__ == "__main__":
    main()

