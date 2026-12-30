#!/usr/bin/env python3
"""Build results.json and results.md from the ledgers (single source of truth for the paper).

Paired by seed: Δ = PSNR(B650) − PSNR(B150) at the same scene/view/seed.
Also aggregates: plain vanilla and exposure-corrected vanilla baselines, strict-cap arm,
component ablations, budget-enforcement statistics, points-per-image densities and
SSIM/LPIPS means per view and arm.
"""
import json
import os
import re
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RES = "/media/hdd/Autism Coding/thesis-3dgs/results"
RUNS = "/media/hdd/Autism Coding/thesis-3dgs/runs"
ARC = "/media/hdd/Autism Coding/thesis-3dgs/runs_archive"
SPLITS = "/media/hdd/Autism Coding/thesis-3dgs/release/splits/split_index.json"


def path_of(rel):
    for b in (RUNS, ARC):
        if os.path.exists(f"{b}/{rel}"):
            return f"{b}/{rel}"
    return f"{RUNS}/{rel}"


SCENES = ["room", "fern", "fortress", "leaves", "horns", "orchids", "trex", "flower"]


def final_count(run_dir):
    p = f"{path_of(os.path.basename(run_dir.rstrip('/')))}/point_cloud/iteration_10000/point_cloud.ply"
    if not os.path.exists(p):
        return None
    raw = open(p, "rb").read(400).decode("latin1", "replace")
    m = re.search(r"element vertex (\d+)", raw)
    return int(m.group(1)) if m else None


def auto_cap(sc, v, seed):
    p = path_of(f"_c_{sc}_{v}v_capauto_s{seed}.step0.log")
    if not os.path.exists(p):
        return None
    m = re.search(r"MAX_GAUSSIANS auto = (\d+)", open(p, errors="ignore").read())
    return int(m.group(1)) if m else None


def init_info(sc, v, seed, n_train):
    p = path_of(f"_c_{sc}_{v}v_capauto_s{seed}.step0.log")
    if not os.path.exists(p):
        return None
    m = re.search(r"Number of points at initialisation\s*:\s*(\d+)", open(p, errors="ignore").read())
    if not m:
        return None
    n = int(m.group(1))
    return {"init_points": n, "n_train": n_train, "pts_per_image": n / n_train}


def load(path):
    rows = []
    if os.path.exists(path):
        for l in open(path):
            try:
                rows.append(json.loads(l))
            except Exception:
                pass
    return rows


def latest_ok(rows):
    latest = {}
    for r in rows:
        latest[r["tag"]] = r
    return [r for r in latest.values() if r.get("status") == "ok"]


def agg_pairs(cells, v):
    """Per-scene paired aggregates for one view count (B150 vs B650)."""
    per_scene = {}
    for sc in SCENES:
        ds, ons, offs, seeds = [], [], [], []
        ssim_on, ssim_off, lp_on, lp_off = [], [], [], []
        fins_on, fins_off = [], []
        for seed in sorted({c[3] for c in cells if c[0] == sc and c[1] == v}):
            a = cells.get((sc, v, "auto", seed))
            b = cells.get((sc, v, "650000", seed))
            if not a or not b:
                continue
            ds.append(b["psnr"] - a["psnr"])
            ons.append(a["psnr"]); offs.append(b["psnr"]); seeds.append(seed)
            ssim_on.append(a["ssim"]); ssim_off.append(b["ssim"])
            lp_on.append(a["lpips"]); lp_off.append(b["lpips"])
            fins_on.append(a.get("final")); fins_off.append(b.get("final"))
        if not ds:
            continue
        per_scene[sc] = {
            "on": st.mean(ons), "off": st.mean(offs), "deltas": ds, "mean": st.mean(ds),
            "sd": st.stdev(ds) if len(ds) > 1 else None, "seeds": seeds,
            "ssim_on": st.mean(ssim_on), "ssim_off": st.mean(ssim_off),
            "ssim_delta": st.mean([b - a for a, b in zip(ssim_on, ssim_off)]),
            "lpips_on": st.mean(lp_on), "lpips_off": st.mean(lp_off),
            "lpips_delta": st.mean([b - a for a, b in zip(lp_on, lp_off)]),
            "final_on": int(st.mean([x for x in fins_on if x])) if any(fins_on) else None,
            "final_off": int(st.mean([x for x in fins_off if x])) if any(fins_off) else None,
        }
    return per_scene


def main():
    rows = load(f"{HERE}/campaign.jsonl")
    ok = latest_ok(rows)
    cells = {(r["scene"], r["views"], str(r["cap"]), r["seed"]): r for r in ok}
    out_cells = []
    for (sc, v, cap, seed), r in sorted(cells.items()):
        run_dir = f"{RUNS}/_c_{sc}_{v}v_cap{cap}_s{seed}"
        cv = auto_cap(sc, v, seed) if cap == "auto" else 650000
        fin = final_count(run_dir)
        out_cells.append({**r, "final": fin, "cap_value": cv,
                          "reached": (fin >= cv) if (fin and cv) else None})

    deltas = {str(v): agg_pairs(cells, v) for v in (3, 6, 9)}

    # ---- budget enforcement stats ----
    on = [c for c in out_cells if str(c["cap"]) == "auto"]
    off = [c for c in out_cells if str(c["cap"]) == "650000"]
    budget = {
        "b150": {"n": len(on), "min": min(c["final"] for c in on), "max": max(c["final"] for c in on),
                 "ratio_min": min(c["final"] / c["cap_value"] for c in on),
                 "ratio_max": max(c["final"] / c["cap_value"] for c in on),
                 "ratio_mean": st.mean(c["final"] / c["cap_value"] for c in on)},
        "b650": {"n": len(off), "min": min(c["final"] for c in off), "max": max(c["final"] for c in off),
                 "reached": sum(1 for c in off if c["final"] >= 650000),
                 "reached_by_view": {str(v): sum(1 for c in off if c["views"] == v and c["final"] >= 650000)
                                     for v in (3, 6, 9)},
                 "n_by_view": {str(v): sum(1 for c in off if c["views"] == v) for v in (3, 6, 9)}},
    }

    # ---- points-per-image density (init points / training images) ----
    density = {}
    if os.path.exists(SPLITS):
        si = json.load(open(SPLITS))
        for sc in SCENES:
            density[sc] = {}
            for v in (3, 6, 9):
                key = f"{sc}_{v}vppC"
                if key not in si:
                    continue
                n_train = len([i for i in si[key]["images"] if i not in set(si[key]["test"])])
                info = init_info(sc, v, 1, n_train)
                if info:
                    density[sc][str(v)] = {**info, "auto_cap": auto_cap(sc, v, 1)}

    # ---- vanilla baselines at every view count ----
    def vmap(fname, suff):
        rows = latest_ok(load(f"{HERE}/{fname}"))
        return {r["tag"]: r for r in rows}

    vlatest = vmap("vanilla.jsonl", "vanilla")
    velatest = vmap("vanilla_exp.jsonl", "vanillaexp")
    vanilla = {}
    for v in (3, 6, 9):
        per_scene = {}
        for sc in SCENES:
            pairs = []
            for seed in (1, 2, 3):
                on_c = cells.get((sc, v, "auto", seed))
                off_c = cells.get((sc, v, "650000", seed))
                if not (on_c and off_c):
                    continue
                vr = vlatest.get(f"{sc}_{v}v_vanilla_s{seed}")
                er = velatest.get(f"{sc}_{v}v_vanillaexp_s{seed}")
                pairs.append((vr, er, on_c, off_c, seed))
            if pairs:
                vv = [p[0]["psnr"] for p in pairs if p[0]]
                ee = [p[1]["psnr"] for p in pairs if p[1]]
                per_scene[sc] = {
                    "vanilla": st.mean(vv) if vv else None,
                    "vanilla_exp": st.mean(ee) if ee else None,
                    "ours_on": st.mean([p[2]["psnr"] for p in pairs]),
                    "ours_off": st.mean([p[3]["psnr"] for p in pairs]),
                    "seeds": [p[4] for p in pairs],
                }
        if per_scene:
            vanilla[str(v)] = per_scene

    # ---- strict-cap arm (3 views) ----
    srows = latest_ok(load(f"{HERE}/strict.jsonl"))
    strict = {}
    if srows:
        scells = []
        for r in srows:
            run_dir = f"{RUNS}/_cS_{r['scene']}_{r['views']}v_cap{r['cap']}_s{r['seed']}"
            fin = final_count(run_dir)
            kl = "b150" if str(r["cap"]) == "auto" else "b650"
            gate = cells.get((r["scene"], r["views"], str(r["cap"]), r["seed"]))
            scells.append({"scene": r["scene"], "views": r["views"], "seed": r["seed"], "cap": kl,
                           "psnr": r["psnr"], "ssim": r["ssim"], "lpips": r["lpips"],
                           "final": fin, "cap_value": 150000 if kl == "b150" else 650000,
                           "gate_psnr": gate["psnr"] if gate else None,
                           "delta_vs_gate": (r["psnr"] - gate["psnr"]) if gate else None})
        by_scene = {}
        for sc in SCENES:
            by_scene[sc] = {}
            for kl in ("b150", "b650"):
                xs = [c for c in scells if c["scene"] == sc and c["cap"] == kl]
                gs = [c["gate_psnr"] for c in xs if c["gate_psnr"] is not None]
                if xs and gs:
                    ss = st.mean([c["psnr"] for c in xs])
                    by_scene[sc][kl] = {"strict": ss, "gate": st.mean(gs), "delta": ss - st.mean(gs),
                                        "sd": st.stdev([c["psnr"] - c["gate_psnr"] for c in xs])
                                        if len(xs) > 1 else None, "n": len(xs)}
        mean_strict = {}
        for kl in ("b150", "b650"):
            xs = [c for c in scells if c["cap"] == kl and c["gate_psnr"] is not None]
            if xs:
                dm = [v["delta"] for v in (by_scene[s].get(kl) for s in SCENES) if v]
                mean_strict[kl] = {
                    "n": len(xs), "gate": st.mean([c["gate_psnr"] for c in xs]),
                    "strict": st.mean([c["psnr"] for c in xs]),
                    "delta": st.mean([c["psnr"] - c["gate_psnr"] for c in xs]),
                    "final_min": min(c["final"] for c in xs if c["final"]),
                    "final_max": max(c["final"] for c in xs if c["final"]),
                    "at_cap": sum(1 for c in xs if c["final"] == c["cap_value"]),
                    "scene_mean_delta": st.mean(dm) if dm else None,
                }
        strict = {"cells": scells, "by_scene": by_scene, "mean": mean_strict}

    # ---- ablations (3-view) ----
    arows = latest_ok(load(f"{HERE}/ablation.jsonl"))
    alatest = {}
    for r in arows:
        alatest[r["tag"]] = r
    ablation = {}
    for arm in ("nodepth", "nocor"):
        acells = {}
        for r in alatest.values():
            if r.get("arm") != arm:
                continue
            acells[(r["scene"], r["views"], str(r["cap"]), r["seed"])] = r
        if not acells:
            continue
        per_scene = {}
        for sc in SCENES:
            ds, ons, offs, seeds = [], [], [], []
            for seed in (1, 2, 3):
                a = acells.get((sc, 3, "auto", seed))
                b = acells.get((sc, 3, "650000", seed))
                if not a or not b:
                    continue
                ds.append(b["psnr"] - a["psnr"])
                ons.append(a["psnr"]); offs.append(b["psnr"]); seeds.append(seed)
            if ds:
                per_scene[sc] = {"on": st.mean(ons), "off": st.mean(offs), "deltas": ds,
                                 "mean": st.mean(ds), "seeds": seeds,
                                 "sd": st.stdev(ds) if len(ds) > 1 else None}
        cells_meta = []
        for (sc, v, cap, seed), r in sorted(acells.items()):
            rd = f"_c_ab_{arm}_{sc}_{v}v_cap{cap}_s{seed}"
            cells_meta.append({**r, "final": final_count(rd)})
        if len(per_scene) == len(SCENES) and all(len(e["seeds"]) == 3 for e in per_scene.values()):
            ablation[arm] = {"3": per_scene, "cells": cells_meta}

    json.dump({"cells": out_cells, "deltas": deltas, "vanilla": vanilla, "strict": strict,
               "ablation": ablation, "budget": budget, "density": density},
              open(f"{RES}/results.json", "w"), indent=1)
    if out_cells:
        cols = ["tag", "scene", "views", "seed", "cap", "psnr", "ssim", "lpips", "final", "cap_value", "reached"]
        with open(f"{RES}/cells.csv", "w") as f:
            f.write(",".join(cols) + "\n")
            for c in out_cells:
                f.write(",".join("" if c.get(k) is None else str(c.get(k)) for k in cols) + "\n")

    # ---- markdown report ----
    lines = ["# Verified results", ""]
    for v in ("3", "6", "9"):
        lines += [f"## {v}-view", "",
                  "| scene | B150 | B650 | Δ per seed | mean Δ | sd seeds | ssim Δ | lpips Δ |",
                  "|---|---|---|---|---|---|---|---|"]
        for sc, e in deltas[v].items():
            dstr = ", ".join(f"{x:+.2f}" for x in e["deltas"])
            sd = f"{e['sd']:.2f}" if e["sd"] is not None else "-"
            lines.append(f"| {sc} | {e['on']:.2f} | {e['off']:.2f} | {dstr} | {e['mean']:+.2f} | {sd} | "
                         f"{e['ssim_delta']:+.4f} | {e['lpips_delta']:+.4f} |")
        ms = [e["mean"] for e in deltas[v].values()]
        lines += [f"\nscene mean Δ: {st.mean(ms):+.3f} dB (sd {st.stdev(ms):.3f})", ""]
    lines += ["## budget stats", "```", json.dumps(budget, indent=1), "```", ""]
    if density:
        lines += ["## density (init points / training images)", "", "| scene | view | init pts | n_train | pts/img | auto cap |",
                  "|---|---|---|---|---|---|"]
        for sc, dv in density.items():
            for v, e in dv.items():
                lines.append(f"| {sc} | {v} | {e['init_points']} | {e['n_train']} | {e['pts_per_image']:.1f} | {e['auto_cap']} |")
        lines.append("")
    if vanilla:
        lines += ["## baselines by view", "", "| view | scene | vanilla | vanilla+exp | B150 | B650 |", "|---|---|---|---|---|---|"]
        for v, per in vanilla.items():
            for sc, e in per.items():
                ve = f"{e['vanilla_exp']:.2f}" if e.get("vanilla_exp") is not None else "–"
                vv = f"{e['vanilla']:.2f}" if e.get("vanilla") is not None else "–"
                lines.append(f"| {v} | {sc} | {vv} | {ve} | {e['ours_on']:.2f} | {e['ours_off']:.2f} |")
        lines.append("")
    if strict:
        lines += ["## strict-cap (3v) vs gate", "", "| arm | n | gate | strict | delta | final min–max | at cap |", "|---|---|---|---|---|---|---|"]
        for kl, e in strict["mean"].items():
            lines.append(f"| {kl} | {e['n']} | {e['gate']:.2f} | {e['strict']:.2f} | {e['delta']:+.2f} | "
                         f"{e['final_min']}–{e['final_max']} | {e['at_cap']} |")
        lines.append("")
    if ablation:
        lines += ["## ablations (3v)", ""]
        for arm, d in ablation.items():
            lines += [f"### {arm}", "| scene | B150 | B650 | Δ |", "|---|---|---|---|"]
            for sc, e in d["3"].items():
                lines.append(f"| {sc} | {e['on']:.2f} | {e['off']:.2f} | {e['mean']:+.2f} |")
            lines.append("")
    open(f"{RES}/results.md", "w").write("\n".join(lines) + "\n")
    print(f"wrote results.json/results.md: {len(out_cells)} cells, vanilla views {list(vanilla)}, "
          f"strict {len(strict.get('cells', []))}, ablations {list(ablation)}")
    print("budget:", json.dumps(budget))
    print("strict:", json.dumps(strict.get("mean", {})))


if __name__ == "__main__":
    main()
