#!/usr/bin/env python3
"""
Analyze repeated-reuse & coefficient-perturbation CSVs (REUSE, 27-col schema)
produced by bench_reuse, bench_reuse_suitesparse, and bench_reuse_dlopen.
"""

import argparse
import math
from collections import defaultdict


def gm(xs):
    xs = [x for x in xs if x > 0.0 and math.isfinite(x)]
    if not xs:
        return float("nan")
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def fmt_x(v):
    if not math.isfinite(v):
        return "-"
    return f"{v:.2f}x"


def fmt_ms(v):
    if v is None or not math.isfinite(v) or v < 0:
        return "ERR"
    if v < 1.0:
        return f"{v:.3f}"
    if v < 100.0:
        return f"{v:.2f}"
    if v < 1000.0:
        return f"{v:.1f}"
    return f"{v:.0f}"


def load_reuse_csv(paths):
    """Return (records_dict, series_order, scenario_order, matrix_order, matrix_meta)."""
    recs = {}  # (series, scenario, matrix) -> dict
    series_info = {}  # series -> (solver, threads)
    series_order = []
    scen_order = []
    scen_mode = {}
    mat_order = []
    mat_meta = {}

    for p in paths:
        p = p.strip()
        if not p:
            continue
        with open(p) as f:
            for line in f:
                if not line.startswith("REUSE,"):
                    continue
                ps = line.strip().split(",")
                if len(ps) < 27:
                    continue
                solver = ps[1]
                name, cat, diff = ps[2], ps[3], ps[4]
                is_c, n, nnz = int(ps[5]), int(ps[6]), int(ps[7])
                ord_s, path_id, threads = ps[8], int(ps[9]), int(ps[10])
                scen, mode = ps[11], ps[12]
                frac, delta, steps = float(ps[13]), float(ps[14]), int(ps[15])
                chg_row_pct, chg_nnz_pct = float(ps[16]), float(ps[17])
                ana_ms, f0_ms = float(ps[18]), float(ps[19])
                rf_avg_ms, rf_p50_ms, sol_avg_ms = float(ps[20]), float(ps[21]), float(ps[22])
                total_ms = float(ps[23])
                fallbacks = int(ps[24])
                max_relres = float(ps[25])
                status = ps[26]

                series = f"{solver}@{threads}T"
                if series not in series_info:
                    series_info[series] = (solver, threads)
                    series_order.append(series)
                if scen not in scen_mode:
                    scen_mode[scen] = mode
                    scen_order.append(scen)
                if name not in mat_meta and n > 0:
                    mat_meta[name] = dict(cat=cat, diff=diff, is_c=is_c, n=n, nnz=nnz)
                elif name not in mat_meta:
                    mat_meta[name] = dict(cat=cat, diff=diff, is_c=is_c, n=n, nnz=nnz)
                if name not in mat_order:
                    mat_order.append(name)

                recs[(series, scen, name)] = dict(
                    series=series, solver=solver, threads=threads, name=name,
                    cat=cat, diff=diff, is_c=is_c, n=n, nnz=nnz, ord=ord_s,
                    path_id=path_id, scenario=scen, mode=mode, frac=frac,
                    delta=delta, steps=steps, chg_row_pct=chg_row_pct,
                    chg_nnz_pct=chg_nnz_pct, ana_ms=ana_ms, f0_ms=f0_ms,
                    rf_avg_ms=rf_avg_ms, rf_p50_ms=rf_p50_ms,
                    sol_avg_ms=sol_avg_ms, total_ms=total_ms,
                    fallbacks=fallbacks, max_relres=max_relres, status=status,
                )

    return recs, series_info, series_order, scen_order, scen_mode, mat_order, mat_meta


def is_ok(r):
    return (
        r is not None
        and r["status"] == "OK"
        and r["ana_ms"] >= 0.0
        and r["f0_ms"] > 0.0
        and r["rf_avg_ms"] >= 0.0
        and (r["rf_avg_ms"] + r["sol_avg_ms"]) > 0.0
        and r["sol_avg_ms"] >= 0.0
        and r["steps"] > 0
        and r["max_relres"] < 1e-8
    )


def proj_tk(r, k):
    return r["ana_ms"] + r["f0_ms"] + float(k) * (r["rf_avg_ms"] + r["sol_avg_ms"])


def proj_f0_k(r, k):
    return r["f0_ms"] + float(k) * (r["rf_avg_ms"] + r["sol_avg_ms"])


def choose_primary(series_info, series_order, requested):
    if requested:
        if requested in series_info:
            return requested
        for s in series_order:
            if series_info[s][0] == requested:
                return s
    # Default: highest-thread HyperLU series
    hy = [s for s in series_order if series_info[s][0].lower() in ("hyperlu", "nicslu_c")]
    if hy:
        hy.sort(key=lambda s: series_info[s][1], reverse=True)
        return hy[0]
    return series_order[0] if series_order else ""


def find_full_scen(scen_order, scen_mode):
    for sc in scen_order:
        if sc == "full100" or scen_mode.get(sc) == "full":
            return sc
    return None


def main():
    ap = argparse.ArgumentParser(description="Analyze repeated-reuse benchmark CSVs")
    ap.add_argument("--title", default="HyperLU Repeated-Reuse Benchmark")
    ap.add_argument("--csv", required=True, help="Comma-separated REUSE CSV files")
    ap.add_argument("--primary", default="", help="Primary series label (e.g. HyperLU@4T)")
    ap.add_argument("--horizons", default="1,10,20,100,1000", help="Comma-separated reuse horizons K")
    args = ap.parse_args()

    horizons = [int(x.strip()) for x in args.horizons.split(",") if x.strip()]
    recs, series_info, series_order, scen_order, scen_mode, mat_order, mat_meta = load_reuse_csv(args.csv.split(","))
    if not recs:
        raise SystemExit("No REUSE records found in input CSVs")

    primary = choose_primary(series_info, series_order, args.primary)
    others = [s for s in series_order if s != primary]
    full_scen = find_full_scen(scen_order, scen_mode)

    print(f"=== {args.title} ({len(mat_order)} matrices, primary={primary}) ===")
    print(f"Series: {', '.join(series_order)}")
    print(f"Scenarios: {', '.join(scen_order)}\n")

    # 1. Per-Scenario Summary Table
    print("## 1. Per-Scenario Summary (All Series)")
    print("| Series | Scenario | Mode | Avg Chg Rows % | Avg Chg NNZ % | Pass | Fallbacks (Rate) | GM `F0/RF` | GM `RF/RF_full` |")
    print("| :--- | :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: |")
    for ser in series_order:
        for sc in scen_order:
            rows = [recs[(ser, sc, nm)] for nm in mat_order if (ser, sc, nm) in recs]
            if not rows:
                continue
            ok_rows = [r for r in rows if is_ok(r)]
            total_steps = sum(r["steps"] for r in rows if r["steps"] > 0)
            total_fb = sum(r["fallbacks"] for r in rows)
            fb_rate = (100.0 * total_fb / total_steps) if total_steps > 0 else 0.0
            avg_r = sum(r["chg_row_pct"] for r in ok_rows) / len(ok_rows) if ok_rows else 0.0
            avg_z = sum(r["chg_nnz_pct"] for r in ok_rows) / len(ok_rows) if ok_rows else 0.0
            f0_rf = gm([r["f0_ms"] / r["rf_avg_ms"] for r in ok_rows if r["rf_avg_ms"] > 0])
            rf_sens = float("nan")
            if full_scen:
                rf_sens = gm([
                    r["rf_avg_ms"] / recs[(ser, full_scen, r["name"])]["rf_avg_ms"]
                    for r in ok_rows
                    if (ser, full_scen, r["name"]) in recs
                    and is_ok(recs[(ser, full_scen, r["name"])])
                    and recs[(ser, full_scen, r["name"])]["rf_avg_ms"] > 0
                ])
            print(
                f"| `{ser}` | `{sc}` | {scen_mode[sc]} | {avg_r:.3f}% | {avg_z:.4f}% | "
                f"{len(ok_rows)}/{len(rows)} | {total_fb}/{total_steps} ({fb_rate:.1f}%) | "
                f"{fmt_x(f0_rf)} | {fmt_x(rf_sens)} |"
            )

    # 2. Head-to-Head Multi-Horizon Speedup Table
    if others:
        print(f"\n## 2. Head-to-Head Multi-Horizon Speedup (`{primary}` vs Baselines, GM > 1.0x = `{primary}` Faster)")
        h_cols = " | ".join(f"`T({k})`" for k in horizons)
        h_align = " | ".join("---:" for _ in horizons)
        print(f"| Baseline | Scenario | N | `RF_avg` | `RF_p50` | `Step` | `Cold` | `F0+20` | {h_cols} |")
        print(f"| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | {h_align} |")
        for base in others:
            for sc in scen_order:
                pairs = []
                for nm in mat_order:
                    rp = recs.get((primary, sc, nm))
                    rb = recs.get((base, sc, nm))
                    if is_ok(rp) and is_ok(rb):
                        pairs.append((rp, rb))
                if not pairs:
                    continue
                sp_rf = gm([rb["rf_avg_ms"] / rp["rf_avg_ms"] for rp, rb in pairs if rp["rf_avg_ms"] > 0])
                sp_p50 = gm([rb["rf_p50_ms"] / rp["rf_p50_ms"] for rp, rb in pairs if rp["rf_p50_ms"] > 0 and rb["rf_p50_ms"] > 0])
                sp_step = gm([(rb["rf_avg_ms"] + rb["sol_avg_ms"]) / (rp["rf_avg_ms"] + rp["sol_avg_ms"])
                              for rp, rb in pairs if (rp["rf_avg_ms"] + rp["sol_avg_ms"]) > 0])
                sp_cold = gm([(rb["ana_ms"] + rb["f0_ms"] + rb["sol_avg_ms"]) / (rp["ana_ms"] + rp["f0_ms"] + rp["sol_avg_ms"])
                              for rp, rb in pairs if (rp["ana_ms"] + rp["f0_ms"] + rp["sol_avg_ms"]) > 0])
                sp_f20 = gm([proj_f0_k(rb, 20) / proj_f0_k(rp, 20) for rp, rb in pairs if proj_f0_k(rp, 20) > 0])
                sp_tk = [gm([proj_tk(rb, k) / proj_tk(rp, k) for rp, rb in pairs if proj_tk(rp, k) > 0]) for k in horizons]
                tk_str = " | ".join(fmt_x(v) for v in sp_tk)
                print(
                    f"| `{base}` | `{sc}` | {len(pairs)} | {fmt_x(sp_rf)} | {fmt_x(sp_p50)} | "
                    f"{fmt_x(sp_step)} | {fmt_x(sp_cold)} | {fmt_x(sp_f20)} | {tk_str} |"
                )

    # 3. Category Breakdown Table
    cat_scens = []
    for want in (full_scen, "pt1@0.2", "pt1", "loc1"):
        if want and want in scen_order and want not in cat_scens:
            cat_scens.append(want)
    if not cat_scens:
        cat_scens = scen_order[:3]

    if others and cat_scens:
        print(f"\n## 3. Category Breakdown (`{primary}` vs Baselines on `RF_avg` / `T(100)`)")
        cats = sorted({mat_meta[nm]["cat"] for nm in mat_order if nm in mat_meta})
        for sc in cat_scens:
            print(f"\n### Scenario: `{sc}`")
            b_cols = " | ".join(f"vs `{b}` (RF / T100)" for b in others)
            b_align = " | ".join("---:" for _ in others)
            print(f"| Category | `{primary}` Pass | {b_cols} |")
            print(f"| :--- | :---: | {b_align} |")
            for cat in cats:
                cnms = [nm for nm in mat_order if mat_meta[nm]["cat"] == cat]
                pok = sum(1 for nm in cnms if is_ok(recs.get((primary, sc, nm))))
                cells = []
                for b in others:
                    pairs = [(recs[(primary, sc, nm)], recs[(b, sc, nm)])
                             for nm in cnms
                             if is_ok(recs.get((primary, sc, nm))) and is_ok(recs.get((b, sc, nm)))]
                    if not pairs:
                        cells.append("-")
                    else:
                        srf = gm([rb["rf_avg_ms"] / rp["rf_avg_ms"] for rp, rb in pairs if rp["rf_avg_ms"] > 0])
                        st100 = gm([proj_tk(rb, 100) / proj_tk(rp, 100) for rp, rb in pairs])
                        cells.append(f"{fmt_x(srf)} / {fmt_x(st100)} (n={len(pairs)})")
                print(f"| {cat} | {pok}/{len(cnms)} | " + " | ".join(cells) + " |")

    # 4. Per-Matrix Detail Table (primary series)
    det_scens = [sc for sc in scen_order if sc in ("pt1@0.2", "pt1", "nnz32@0.2", "nnz32", "loc1", "loc5", "loc10", "rand5", "full100")]
    if not det_scens:
        det_scens = scen_order[:6]
    ref_scen = full_scen if full_scen else scen_order[0]
    cmp_bases = [b for b in others if not b.startswith(series_info[primary][0] + "@")]
    if not cmp_bases:
        cmp_bases = others[:2]

    print(f"\n## 4. Per-Matrix Detail (`{primary}`, Times in `ms`)")
    sc_hdr = " | ".join(f"`RF({sc})`" for sc in det_scens)
    sc_aln = " | ".join("---:" for _ in det_scens)
    cb_hdr = (" | " + " | ".join(f"T100 vs `{b}`" for b in cmp_bases)) if cmp_bases else ""
    cb_aln = (" | " + " | ".join("---:" for _ in cmp_bases)) if cmp_bases else ""
    print(f"| Matrix | Cat | C | n | nnz | Ana | F0 | {sc_hdr} | Sol | FB | MaxRes{cb_hdr} |")
    print(f"| :--- | :--- | :---: | ---: | ---: | ---: | ---: | {sc_aln} | ---: | ---: | ---:{cb_aln} |")
    for nm in mat_order:
        meta = mat_meta[nm]
        ref = recs.get((primary, ref_scen, nm))
        ana_s = fmt_ms(ref["ana_ms"]) if ref else "-"
        f0_s = fmt_ms(ref["f0_ms"]) if ref else "-"
        sol_s = fmt_ms(ref["sol_avg_ms"]) if ref else "-"
        rf_cells = []
        tot_fb = 0
        max_res = 0.0
        has_any = False
        for sc in scen_order:
            r = recs.get((primary, sc, nm))
            if r:
                has_any = True
                tot_fb += r["fallbacks"]
                if r["max_relres"] > max_res:
                    max_res = r["max_relres"]
        for sc in det_scens:
            r = recs.get((primary, sc, nm))
            rf_cells.append(fmt_ms(r["rf_avg_ms"]) if is_ok(r) else (r["status"] if r else "-"))
        res_s = f"{max_res:.1e}" if has_any and max_res < 1e8 else "ERR"
        cb_cells = []
        for b in cmp_bases:
            rb = recs.get((b, ref_scen, nm))
            if is_ok(ref) and is_ok(rb):
                cb_cells.append(fmt_x(proj_tk(rb, 100) / proj_tk(ref, 100)))
            else:
                cb_cells.append("-")
        cb_str = (" | " + " | ".join(cb_cells)) if cmp_bases else ""
        print(
            f"| `{nm}` | {meta['cat']} | {'Z' if meta['is_c'] else 'R'} | {meta['n']} | {meta['nnz']} | "
            f"{ana_s} | {f0_s} | " + " | ".join(rf_cells) + f" | {sol_s} | {tot_fb} | {res_s}{cb_str} |"
        )

    # 5. Mermaid xychart-beta Reuse Horizon Speedup Curve
    if others and full_scen and horizons:
        print(f"\n## 5. Multi-Horizon Reuse Speedup Curve (`{full_scen}`, GM > 1.0x = `{primary}` Faster)")
        series_curves = []
        ymax = 1.5
        for b in others:
            vals = []
            for k in horizons:
                pairs = [
                    (recs[(primary, full_scen, nm)], recs[(b, full_scen, nm)])
                    for nm in mat_order
                    if is_ok(recs.get((primary, full_scen, nm))) and is_ok(recs.get((b, full_scen, nm)))
                ]
                sp = gm([proj_tk(rb, k) / proj_tk(rp, k) for rp, rb in pairs if proj_tk(rp, k) > 0])
                v = sp if math.isfinite(sp) else 0.0
                vals.append(v)
                if v > ymax:
                    ymax = v
            if any(v > 0.0 for v in vals):
                series_curves.append((b, vals))
        if series_curves:
            xs = ", ".join(f'"K={k}"' for k in horizons)
            y_top = math.ceil(ymax * 1.15 * 2.0) / 2.0
            print("```mermaid")
            print("xychart-beta")
            print(f'    title "{primary} End-to-End Reuse Speedup T(K) ({full_scen})"')
            print(f"    x-axis [{xs}]")
            print(f'    y-axis "Speedup (GM)" 0 --> {y_top:.1f}')
            for _, vals in series_curves:
                ys = ", ".join(f"{v:.2f}" for v in vals)
                print(f"    line [{ys}]")
            print("```")
            legend = ", ".join(f"`{b}` (`{vals[-1]:.2f}x` @ K={horizons[-1]})" for b, vals in series_curves)
            print(f"\n> Lines (in order): {legend}.")


if __name__ == "__main__":
    main()
