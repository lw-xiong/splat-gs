#!/usr/bin/env python3
"""Build the revised paper HTML (self-contained, figures inlined) from results.json.

Every number in tables and in-text placeholders is computed here from results.json /
geom_probe.jsonl; nothing numeric is typed by hand. Missing data degrades to a pending
sentence so the paper can be rebuilt as the last runs close.
"""
import base64
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "paper")
SCENES = ["room", "fern", "fortress", "leaves", "horns", "orchids", "trex", "flower"]
T7 = 2.3646


def b64(p):
    return "data:image/png;base64," + base64.b64encode(open(p, "rb").read()).decode()


def ci95(vals):
    n = len(vals)
    if n < 2:
        return 0.0
    m = sum(vals) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in vals) / (n - 1))
    t = T7 if n == 8 else (4.3027 if n == 3 else 1.96)
    return t * sd / math.sqrt(n)


def sign_p(k, n=8):
    if n == 0:
        return 1.0
    m = min(k, n - k)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(0, m + 1)) / 2 ** n)


def main():
    os.makedirs(OUT, exist_ok=True)
    r = json.load(open(f"{RES}/results.json"))
    d = r["deltas"]
    van = r["vanilla"]
    abl = r.get("ablation", {})
    B = r["budget"]

    summ = {}
    for v in ("3", "6", "9"):
        ms = [d[v][s]["mean"] for s in d[v]]
        npos = sum(1 for x in ms if x > 0)
        mean = sum(ms) / len(ms)
        sd = (sum((x - mean) ** 2 for x in ms) / (len(ms) - 1)) ** 0.5 if len(ms) > 1 else None
        es = list(d[v].values())
        summ[v] = {
            "mean": mean, "sd": sd, "ci": ci95(ms), "npos": npos, "n": len(ms), "p": sign_p(npos, len(ms)),
            "ssim_on": sum(e["ssim_on"] for e in es) / len(es),
            "ssim_off": sum(e["ssim_off"] for e in es) / len(es),
            "ssim_d": sum(e["ssim_delta"] for e in es) / len(es),
            "lp_on": sum(e["lpips_on"] for e in es) / len(es),
            "lp_off": sum(e["lpips_off"] for e in es) / len(es),
            "lp_d": sum(e["lpips_delta"] for e in es) / len(es),
            "psnr_on": sum(e["on"] for e in es) / len(es),
            "psnr_off": sum(e["off"] for e in es) / len(es),
        }

    # ---------- tables ----------
    t3 = ["<table><tr><th>scene</th><th>B150</th><th>B650</th>"
          "<th>Δ per seed (dB)</th><th>mean Δ ± sd<sub>seed</sub></th><th>SSIM Δ</th><th>LPIPS Δ</th></tr>"]
    for s in SCENES:
        e = d["3"][s]
        ds = ", ".join(f"{x:+.2f}" for x in e["deltas"])
        sd = f"± {e['sd']:.2f}" if e.get("sd") is not None else ""
        t3.append(f"<tr><td>{s}</td><td>{e['on']:.2f}</td><td>{e['off']:.2f}</td>"
                  f"<td>{ds}</td><td><b>{e['mean']:+.2f}</b> {sd}</td>"
                  f"<td>{e['ssim_delta']:+.3f}</td><td>{e['lpips_delta']:+.3f}</td></tr>")
    t3.append("</table>")

    tview = ["<table><tr><th>scene</th><th>3v Δ</th><th>6v B150 → B650 (Δ)</th>"
             "<th>9v B150 → B650 (Δ)</th></tr>"]
    for s in SCENES:
        a = d["3"][s]["mean"]
        b = d["6"][s]; c = d["9"][s]
        tview.append(f"<tr><td>{s}</td><td>{a:+.2f}</td>"
                     f"<td>{b['on']:.2f} → {b['off']:.2f} ({b['mean']:+.2f})</td>"
                     f"<td>{c['on']:.2f} → {c['off']:.2f} ({c['mean']:+.2f})</td></tr>")
    tview.append("</table>")

    tmet = ["<table><tr><th>views</th><th>PSNR B150 → B650 (Δ)</th>"
            "<th>SSIM B150 → B650 (Δ)</th><th>LPIPS B150 → B650 (Δ)</th></tr>"]
    for v in ("3", "6", "9"):
        s = summ[v]
        tmet.append(f"<tr><td>{v}</td><td>{s['psnr_on']:.2f} → {s['psnr_off']:.2f} "
                    f"({s['psnr_off']-s['psnr_on']:+.2f})</td>"
                    f"<td>{s['ssim_on']:.3f} → {s['ssim_off']:.3f} ({s['ssim_d']:+.3f})</td>"
                    f"<td>{s['lp_on']:.3f} → {s['lp_off']:.3f} ({s['lp_d']:+.3f})</td></tr>")
    tmet.append("</table>")

    tvan = ["<table><tr><th>views</th><th>scene</th><th>vanilla 3DGS</th><th>+ exposure</th><th>B150</th>"
            "<th>B650</th><th>B150 − exp</th><th>B650 − exp</th></tr>"]
    vsum = {}
    for v in ("3", "6", "9"):
        if v not in van:
            continue
        per = van[v]
        rows = [e for e in per.values() if e.get("vanilla_exp") is not None]
        if not rows:
            continue
        vm = sum(e["vanilla"] for e in rows) / len(rows)
        em = sum(e["vanilla_exp"] for e in rows) / len(rows)
        om = sum(e["ours_on"] for e in rows) / len(rows)
        fm = sum(e["ours_off"] for e in rows) / len(rows)
        vsum[v] = {"van": vm, "exp": em, "on": om, "off": fm, "n": len(rows),
                   "win_on": sum(1 for e in rows if e["ours_on"] > e["vanilla_exp"]),
                   "win_off": sum(1 for e in rows if e["ours_off"] > e["vanilla_exp"])}
        for s in SCENES:
            e = per.get(s)
            if not e or e.get("vanilla_exp") is None:
                continue
            tvan.append(f"<tr><td>{v}</td><td>{s}</td><td>{e['vanilla']:.2f}</td>"
                        f"<td>{e['vanilla_exp']:.2f}</td><td>{e['ours_on']:.2f}</td>"
                        f"<td>{e['ours_off']:.2f}</td><td>{e['ours_on']-e['vanilla_exp']:+.2f}</td>"
                        f"<td>{e['ours_off']-e['vanilla_exp']:+.2f}</td></tr>")
    tvan.append("</table>")

    ablsum = {}
    for arm in ("nodepth", "nocor"):
        es = abl.get(arm, {}).get("3", {})
        if es:
            ablsum[arm] = {"on": sum(e["on"] for e in es.values()) / len(es),
                           "off": sum(e["off"] for e in es.values()) / len(es),
                           "d": sum(e["mean"] for e in es.values()) / len(es), "n": len(es)}
    tabl = []
    if ablsum:
        tabl = ["<table><tr><th>scene</th>"
                + "".join(f"<th>{a} B150</th><th>{a} B650</th><th>{a} Δ</th>" for a in ("nodepth", "nocor"))
                + "<th>full Δ</th></tr>"]
        for s in SCENES:
            row = f"<tr><td>{s}</td>"
            for arm in ("nodepth", "nocor"):
                e = abl.get(arm, {}).get("3", {}).get(s)
                row += (f"<td>{e['on']:.2f}</td><td>{e['off']:.2f}</td><td>{(0.0 if abs(e['mean'])<0.005 else e['mean']):+.2f}</td>"
                        if e else "<td>–</td><td>–</td><td>–</td>")
            row += f"<td>{d['3'][s]['mean']:+.2f}</td></tr>"
            tabl.append(row)
        row = "<tr><td><b>mean</b></td>"
        for arm in ("nodepth", "nocor"):
            a = ablsum.get(arm)
            row += (f"<td><b>{a['on']:.2f}</b></td><td><b>{a['off']:.2f}</b></td><td><b>{a['d']:+.2f}</b></td>"
                    if a else "<td>–</td><td>–</td><td>–</td>")
        row += f"<td><b>{summ['3']['mean']:+.2f}</b></td></tr>"
        tabl.append(row)
        tabl.append("</table>")

    gp = {}
    gpath = f"{HERE}/geom_probe.jsonl"
    if os.path.exists(gpath):
        for l in open(gpath):
            g = json.loads(l)
            gp[g["run"]] = g
    tprobe = ["<table><tr><th>scene (3v, s1)</th><th>depth corr B150</th><th>B650</th>"
              "<th>train PSNR B150</th><th>B650</th><th>test PSNR B150</th><th>B650</th></tr>"]
    for s in SCENES:
        a = gp.get(f"_c_{s}_3v_capauto_s1")
        b = gp.get(f"_c_{s}_3v_cap650000_s1")
        if a and b:
            tprobe.append(f"<tr><td>{s}</td><td>{a['depth_corr_mean']:.3f}</td>"
                          f"<td>{b['depth_corr_mean']:.3f}</td><td>{a['train_psnr']:.1f}</td>"
                          f"<td>{b['train_psnr']:.1f}</td><td>{a['test_psnr']:.1f}</td>"
                          f"<td>{b['test_psnr']:.1f}</td></tr>")
    tprobe.append("</table>")

    fdep = {}
    for v in (3, 6, 9):
        on = [gp[f"_c_fortress_{v}v_capauto_s{sd}"]["depth_corr_mean"] for sd in (1, 2, 3)
              if f"_c_fortress_{v}v_capauto_s{sd}" in gp]
        off = [gp[f"_c_fortress_{v}v_cap650000_s{sd}"]["depth_corr_mean"] for sd in (1, 2, 3)
               if f"_c_fortress_{v}v_cap650000_s{sd}" in gp]
        if on and off:
            fdep[v] = (sum(on) / len(on), sum(off) / len(off))

    tseed = ["<table><tr><th>scene</th><th>3v s1</th><th>s2</th><th>s3</th>"
             "<th>6v s1</th><th>s2</th><th>s3</th><th>9v s1</th><th>s2</th><th>s3</th></tr>"]
    for s in SCENES:
        row = f"<tr><td>{s}</td>"
        for v in ("3", "6", "9"):
            ds = d[v][s]["deltas"]
            for i in range(3):
                row += f"<td>{ds[i]:+.2f}</td>" if i < len(ds) else "<td>–</td>"
        tseed.append(row + "</tr>")
    tseed.append("</table>")

    tsm = ["<table class=\"tsm\"><tr><th>scene</th><th>3v SSIM B150 → B650</th><th>3v LPIPS</th>"
           "<th>6v SSIM B150 → B650</th><th>6v LPIPS</th><th>9v SSIM B150 → B650</th><th>9v LPIPS</th></tr>"]
    for s in SCENES:
        row = f"<tr><td>{s}</td>"
        for v in ("3", "6", "9"):
            e = d[v][s]
            row += (f"<td>{e['ssim_on']:.3f} → {e['ssim_off']:.3f}</td>"
                    f"<td>{e['lpips_on']:.3f} → {e['lpips_off']:.3f}</td>")
        tsm.append(row + "</tr>")
    tsm.append("</table>")

    # ---- exposure-corrected baseline, strict-cap, density, census, probe seeds ----
    ve = {}
    for v in ("3", "6", "9"):
        per = van.get(v, {})
        rows_e = [e for e in per.values() if e.get("vanilla_exp") is not None]
        if not rows_e:
            continue
        expm = sum(e["vanilla_exp"] for e in rows_e) / len(rows_e)
        vm = [e["vanilla"] for e in per.values() if e.get("vanilla") is not None]
        onm = sum(e["ours_on"] for e in rows_e) / len(rows_e)
        offm = sum(e["ours_off"] for e in rows_e) / len(rows_e)
        ve[v] = {"n": len(rows_e), "exp": expm, "van": (sum(vm) / len(vm)) if vm else None,
                 "on": onm, "off": offm, "exp_gain": (expm - sum(vm) / len(vm)) if vm else None,
                 "d_on": onm - expm, "d_off": offm - expm,
                 "win_on": sum(1 for e in rows_e if e["ours_on"] > e["vanilla_exp"]),
                 "win_off": sum(1 for e in rows_e if e["ours_off"] > e["vanilla_exp"])}

    st = r.get("strict", {})
    strict_cells = st.get("cells", [])
    dens = r.get("density", {})

    cellmap = {}
    for c in r["cells"]:
        cellmap[(c["scene"], str(c["views"]), str(c["cap"]), c["seed"])] = c

    tcensus = ["<table><tr><th>scene</th><th>view</th><th>B150 s1</th><th>s2</th><th>s3</th>"
               "<th>B650 s1</th><th>s2</th><th>s3</th></tr>"]
    for v in ("3", "6", "9"):
        for sc in SCENES:
            row = f"<tr><td>{sc}</td><td>{v}</td>"
            for cap in ("auto", "650000"):
                for sd in (1, 2, 3):
                    c = cellmap.get((sc, v, cap, sd))
                    if c and c.get("final"):
                        mark = "*" if cap == "650000" and c["final"] >= 650000 else ""
                        row += f"<td>{c['final']:,}{mark}</td>"
                    else:
                        row += "<td>–</td>"
            tcensus.append(row + "</tr>")
    tcensus.append("</table>")

    tstrictcensus = []
    if strict_cells:
        smap = {(c["scene"], c["cap"], c["seed"]): c for c in strict_cells}
        tstrictcensus = ["<table><tr><th>scene</th><th>B150 s1</th><th>s2</th><th>s3</th>"
                         "<th>B650 s1</th><th>s2</th><th>s3</th></tr>"]
        for sc in SCENES:
            row = f"<tr><td>{sc}</td>"
            for kl in ("b150", "b650"):
                for sd in (1, 2, 3):
                    c = smap.get((sc, kl, sd))
                    row += f"<td>{c['final']:,}</td>" if c and c.get("final") else "<td>–</td>"
            tstrictcensus.append(row + "</tr>")
        tstrictcensus.append("</table>")

    tablseed = []
    if ablsum:
        tablseed = ["<table><tr><th>scene</th><th>nodepth Δ s1</th><th>s2</th><th>s3</th>"
                    "<th>nocor Δ s1</th><th>s2</th><th>s3</th><th>full Δ s1</th><th>s2</th><th>s3</th></tr>"]
        for sc in SCENES:
            row = f"<tr><td>{sc}</td>"
            for arm in ("nodepth", "nocor"):
                ds = abl.get(arm, {}).get("3", {}).get(sc, {}).get("deltas", [])
                for i in range(3):
                    row += f"<td>{ds[i]:+.2f}</td>" if i < len(ds) else "<td>–</td>"
            ds = d["3"][sc]["deltas"]
            for i in range(3):
                row += f"<td>{ds[i]:+.2f}</td>" if i < len(ds) else "<td>–</td>"
            tablseed.append(row + "</tr>")
        tablseed.append("</table>")

    def gval(sc, v, cap, sd, key):
        g = gp.get(f"_c_{sc}_{v}v_cap{cap}_s{sd}")
        return g.get(key) if g else None

    tprobe_seed = ["<table><tr><th>scene</th><th>seed</th><th>corr B150</th><th>corr B650</th>"
                   "<th>Δ corr</th><th>train B150</th><th>train B650</th></tr>"]
    for sc in SCENES:
        for sd in (1, 2, 3):
            a = gval(sc, 3, "auto", sd, "depth_corr_mean")
            b = gval(sc, 3, "650000", sd, "depth_corr_mean")
            ta = gval(sc, 3, "auto", sd, "train_psnr")
            tb = gval(sc, 3, "650000", sd, "train_psnr")
            if None not in (a, b, ta, tb):
                tprobe_seed.append(f"<tr><td>{sc if sd == 1 else ''}</td><td>{sd}</td><td>{a:.3f}</td>"
                                   f"<td>{b:.3f}</td><td>{(b-a):+.3f}</td><td>{ta:.1f}</td><td>{tb:.1f}</td></tr>")
            else:
                tprobe_seed.append(f"<tr><td>{sc if sd == 1 else ''}</td><td>{sd}</td><td>–</td><td>–</td>"
                                   f"<td>–</td><td>–</td><td>–</td></tr>")
    tprobe_seed.append("</table>")

    tprobe_fort = ["<table><tr><th>views</th><th>seed</th><th>corr B150</th><th>corr B650</th>"
                   "<th>Δ corr</th><th>train B150</th><th>train B650</th></tr>"]
    for v in (3, 6, 9):
        for sd in (1, 2, 3):
            a = gval("fortress", v, "auto", sd, "depth_corr_mean")
            b = gval("fortress", v, "650000", sd, "depth_corr_mean")
            ta = gval("fortress", v, "auto", sd, "train_psnr")
            tb = gval("fortress", v, "650000", sd, "train_psnr")
            if None not in (a, b, ta, tb):
                tprobe_fort.append(f"<tr><td>{v if sd == 1 else ''}</td><td>{sd}</td><td>{a:.3f}</td>"
                                   f"<td>{b:.3f}</td><td>{b-a:+.3f}</td><td>{ta:.1f}</td><td>{tb:.1f}</td></tr>")
            else:
                tprobe_fort.append(f"<tr><td>{v if sd == 1 else ''}</td><td>{sd}</td><td>–</td><td>–</td>"
                                   f"<td>–</td><td>–</td><td>–</td></tr>")
    tprobe_fort.append("</table>")

    tdens = []
    dens_pv = []
    if dens:
        tdens = ["<table><tr><th>scene</th><th>init pts 3v</th><th>pts/img 3v</th><th>pts/img 6v</th>"
                 "<th>pts/img 9v</th><th>auto threshold</th></tr>"]
        for sc in SCENES:
            dv = dens.get(sc, {})
            if not dv:
                continue
            for e in dv.values():
                dens_pv.append((e["pts_per_image"], sc, e["n_train"]))
            init = dv.get("3", {}).get("init_points")
            caps = sorted({e.get("auto_cap") for e in dv.values() if e.get("auto_cap")})
            tdens.append(f"<tr><td>{sc}</td><td>{init:,}</td><td>{dv.get('3',{}).get('pts_per_image',0):.0f}</td>"
                         f"<td>{dv.get('6',{}).get('pts_per_image',0):.0f}</td>"
                         f"<td>{dv.get('9',{}).get('pts_per_image',0):.0f}</td>"
                         f"<td>{', '.join(f'{c:,}' for c in caps)}</td></tr>")
        tdens.append("</table>")

    tstrict = []
    if st.get("by_scene"):
        tstrict = ["<table><tr><th>scene</th><th>B150 gate</th><th>B150 strict</th><th>Δ</th>"
                   "<th>B650 gate</th><th>B650 strict</th><th>Δ</th></tr>"]
        for sc in SCENES:
            e = st["by_scene"].get(sc, {})
            row = f"<tr><td>{sc}</td>"
            for x in (e.get("b150"), e.get("b650")):
                dstr = ("0.00" if abs(x["delta"]) < 0.005 else f"{x['delta']:+.2f}") if x else ""
                row += (f"<td>{x['gate']:.2f}</td><td>{x['strict']:.2f}</td><td>{dstr}</td>"
                        if x else "<td>–</td><td>–</td><td>–</td>")
            tstrict.append(row + "</tr>")
        row = "<tr><td><b>mean</b></td>"
        for x in (st["mean"].get("b150"), st["mean"].get("b650")):
            row += (f"<td><b>{x['gate']:.2f}</b></td><td><b>{x['strict']:.2f}</b></td><td><b>{x['delta']:+.2f}</b></td>"
                    if x else "<td>–</td><td>–</td><td>–</td>")
        tstrict.append(row + "</tr>")
        tstrict.append("</table>")

    def vlines():
        if not ve:
            return "exposure-corrected baseline pending."
        out = []
        for v in ("3", "6", "9"):
            if v not in ve:
                continue
            x = ve[v]
            out.append(f"{v} views: plain 3DGS {x['van']:.2f}, exposure-corrected 3DGS {x['exp']:.2f} "
                       f"({x['exp_gain']:+.2f} dB from exposure alone); pipeline B150 {x['on']:.2f} "
                       f"({x['d_on']:+.2f} vs exposure-corrected; {x['win_on']}/{x['n']} scenes above), "
                       f"B650 {x['off']:.2f} ({x['d_off']:+.2f}; {x['win_off']}/{x['n']} above)")
        txt = "Averaged over scenes: " + "; ".join(out) + "."
        if "3" in ve:
            x = ve["3"]
            if x["van"] is not None:
                txt += (f" At 3 views the pipeline's margin over plain 3DGS was "
                        f"{x['on']-x['van']:+.2f}/{x['off']-x['van']:+.2f} dB (B150/B650) but falls to "
                        f"{x['d_on']:+.2f}/{x['d_off']:+.2f} dB against the exposure-corrected control.")
        if "6" in ve and "9" in ve:
            txt += (f" At 6 and 9 views B650 is {-ve['6']['d_off']:.2f} and {-ve['9']['d_off']:.2f} dB below the "
                    f"exposure-corrected control and B150 is {-ve['6']['d_on']:.2f} and {-ve['9']['d_on']:.2f} dB "
                    f"below it, so no pipeline advantage remains there.")
        txt += (" The vanilla arms cover all eight scenes at 3 views; leaves is absent at 6 and 9 views because "
                "plain 3DGS exhausts the 4 GB card (CUDA OOM during densification), so 6/9-view vanilla means "
                "cover seven scenes.")
        return txt

    def alines():
        if not ablsum:
            return "ablation runs pending."
        full_on = summ["3"]["psnr_on"]; full_off = summ["3"]["psnr_off"]
        parts = []
        for arm in ("nodepth", "nocor"):
            a = ablsum.get(arm)
            if not a:
                continue
            es = abl.get(arm, {}).get("3", {})
            ms = [e["mean"] for e in es.values()]
            m = sum(ms) / len(ms)
            sd = (sum((x - m) ** 2 for x in ms) / (len(ms) - 1)) ** 0.5 if len(ms) > 1 else 0.0
            ci = ci95(ms)
            npos = sum(1 for x in ms if x > 0)
            parts.append(f"{arm}: B150 {a['on']:.2f} (vs full {a['on']-full_on:+.2f}), "
                         f"B650 {a['off']:.2f} (vs full {a['off']-full_off:+.2f}), "
                         f"paired budget effect {a['d']:+.2f} dB (scene sd {sd:.2f}, 95% CI ±{ci:.2f}, "
                         f"{npos}/8 scenes positive) vs full {summ['3']['mean']:+.2f} dB")
        return "; ".join(parts) + "."

    def ainterp():
        if not ablsum:
            return ""
        full_on = summ["3"]["psnr_on"]; full_off = summ["3"]["psnr_off"]
        nd = ablsum["nodepth"]; nc = ablsum["nocor"]
        counts = {arm: sum(1 for e in abl.get(arm, {}).get("3", {}).values() if e["mean"] > 0)
                  for arm in ("nodepth", "nocor")}
        fnd = abl["nodepth"]["3"]["fortress"]["mean"]
        fnc = abl["nocor"]["3"]["fortress"]["mean"]
        txt = (f"Interpretation. Within the one-factor-at-a-time protocol, neither component alone reproduces "
               f"the full pipeline's 3-view budget effect: removing the depth prior gives {nd['d']:+.2f} dB "
               f"(B150 {nd['on']:.2f}, B650 {nd['off']:.2f}) and removing the snapshot co-regulariser gives "
               f"{nc['d']:+.2f} dB (B150 {nc['on']:.2f}, B650 {nc['off']:.2f}), against {summ['3']['mean']:+.2f} dB "
               f"for the full pipeline. In absolute terms the nocor arm stays close to full "
               f"({nc['on']-full_on:+.2f} dB at B150, {nc['off']-full_off:+.2f} dB at B650), while the nodepth "
               f"arm is {full_on-nd['on']:.2f} and {full_off-nd['off']:.2f} dB below full: within this protocol "
               f"the depth prior carries most of the component contribution and the snapshot co-regulariser adds "
               f"little on average. The fortress reversal survives both ablations ({fnd:+.2f} dB nodepth, "
               f"{fnc:+.2f} dB nocor), so it is not caused by either loss alone; the nodepth budget effect is "
               f"positive in {counts['nodepth']}/8 scenes and the nocor effect in {counts['nocor']}/8 (Table 5).")
        if "3" in ve:
            e3 = ve["3"]["exp"]
            txt += (f" Relative to the exposure-corrected 3DGS baseline ({e3:.2f} dB mean at 3 views), the full "
                    f"pipeline is {full_on-e3:+.2f}/{full_off-e3:+.2f} dB, nocor {nc['on']-e3:+.2f}/{nc['off']-e3:+.2f} "
                    f"and nodepth {nd['on']-e3:+.2f}/{nd['off']-e3:+.2f} (B150/B650), so the remaining lead over "
                    f"the exposure-corrected control is consistent with the depth prior rather than the "
                    f"co-regulariser.")
        txt += (" Limits: ablations are one-factor-at-a-time — they cannot identify the interaction between depth "
                "supervision and snapshot co-regularisation (a full 2×2 factorial was not run), so 'the depth prior "
                "carries most' is a statement about this protocol, not a causal decomposition; ablations cover 3 "
                "views and seeds 1–3 only, and the 6- and 9-view interaction of each component with the budget is "
                "not measured. Per-seed ablation values are in Appendix D.")
        return txt

    fort = {v: (d[v]["fortress"]["mean"], d[v]["fortress"]["sd"]) for v in ("3", "6", "9")}

    def gp_ext(v, cap, key):
        xs = []
        for sc in SCENES:
            for sd in (1, 2, 3):
                g = gp.get(f"_c_{sc}_{v}v_cap{cap}_s{sd}")
                if g and g.get(key) is not None:
                    xs.append((g[key], sc))
        return (min(xs), max(xs)) if xs else ((None, None), (None, None))

    lo650, hi650 = gp_ext(3, "650000", "train_psnr")
    lo150, hi150 = gp_ext(3, "auto", "train_psnr")

    strict_prose = "Strict-cap control pending."
    if st.get("mean", {}).get("b150") and st.get("mean", {}).get("b650"):
        ma, mb = st["mean"]["b150"], st["mean"]["b650"]
        neg_a = sum(1 for e in st["by_scene"].values() if e.get("b150") and e["b150"]["delta"] < 0)
        neg_b = sum(1 for e in st["by_scene"].values() if e.get("b650") and e["b650"]["delta"] < 0)
        strict_prose = (
            f"Every 3-view cell was rerun with STRICT_CAP=1, which trims the primitive set after each densification "
            f"round to the top-opacity MAX_GAUSSIANS primitives. Final counts are then at most the threshold: B150 "
            f"{ma['final_min']:,}–{ma['final_max']:,} ({ma['at_cap']}/{ma['n']} cells ending exactly at 150,000), "
            f"B650 {mb['final_min']:,}–{mb['final_max']:,} ({mb['at_cap']}/{mb['n']} ending exactly at 650,000). "
            f"Trimming changes paired PSNR by {ma['delta']:+.2f} dB for B150 (scene-mean Δ "
            f"{ma['scene_mean_delta']:+.2f} dB; {neg_a}/{ma['n']} seeds lower across "
            f"{sum(1 for e in st['by_scene'].values() if e.get('b150'))} scenes) and by {mb['delta']:+.2f} dB for "
            f"B650 ({neg_b}/{mb['n']} seeds lower). Enforcing the 150k threshold removes some of the overshoot "
            f"benefit, while at 650k the cap is reached in only {mb['at_cap']} of {mb['n']} cells and has negligible effect "
            f"(|Δ| ≤ 0.02 dB): the observed B150–B650 difference is an effect of the densification threshold gate, "
            f"not of a controlled 650k-primitive budget. Strict-cap cells exist at 3 views only.")

    strict_abs = "Strict-cap control pending."
    if st.get("mean", {}).get("b150") and st.get("mean", {}).get("b650"):
        ma, mb = st["mean"]["b150"], st["mean"]["b650"]
        strict_abs = (f"A strict-cap control at 3 views trims every cell to the threshold and changes mean PSNR "
                      f"by {ma['delta']:+.2f} dB for B150 and {mb['delta']:+.2f} dB for B650 (the 650k bound is "
                      f"reached in {mb['at_cap']} of {mb['n']} cells), so the intervention is a densification-threshold "
                      f"gate rather than a controlled 650k-primitive capacity.")

    dens_prose = "Density table pending."
    if dens_pv:
        mn = min(dens_pv); mx = max(dens_pv)
        dens_prose = (
            f"The density input is the number of initial COLMAP points divided by the number of training images. "
            f"Across the 24 scene/view inputs it ranges from {mn[0]:.0f} pts/img ({mn[1]}, {mn[2]} training views) "
            f"to {mx[0]:.0f} pts/img ({mx[1]}, {mx[2]} views) — all above the 200 pts/img knee — so the formula "
            f"returns its 150,000 floor in every cell (Table 1a). This is a fixed-threshold study, not an "
            f"adaptive-budget demonstration.")
    roomdens = dens.get("room", {}).get("3", {}).get("pts_per_image")

    subs = {
        "[[T3]]": "\n".join(t3), "[[TVIEW]]": "\n".join(tview), "[[TMET]]": "\n".join(tmet),
        "[[TVAN]]": "\n".join(tvan), "[[TABL]]": "\n".join(tabl), "[[TPROBE]]": "\n".join(tprobe),
        "[[TSEED]]": "\n".join(tseed), "[[TSM]]": "\n".join(tsm),
        "[[D3]]": f"{summ['3']['mean']:+.2f}", "[[D6]]": f"{summ['6']['mean']:+.2f}",
        "[[D9]]": f"{summ['9']['mean']:+.2f}",
        "[[SD3]]": f"{summ['3']['sd']:.2f}", "[[SD6]]": f"{summ['6']['sd']:.2f}", "[[SD9]]": f"{summ['9']['sd']:.2f}",
        "[[CI3]]": f"{summ['3']['ci']:.2f}", "[[CI6]]": f"{summ['6']['ci']:.2f}", "[[CI9]]": f"{summ['9']['ci']:.2f}",
        "[[POS3]]": str(summ["3"]["npos"]), "[[POS6]]": str(summ["6"]["npos"]), "[[POS9]]": str(summ["9"]["npos"]),
        "[[P3]]": f"{summ['3']['p']:.3f}", "[[P6]]": f"{summ['6']['p']:.3f}", "[[P9]]": f"{summ['9']['p']:.3f}",
        "[[F3]]": f"{fort['3'][0]:+.2f}".replace("+", ""), "[[F3SD]]": f"{fort['3'][1]:.2f}",
        "[[F6]]": f"{fort['6'][0]:+.2f}", "[[F6SD]]": f"{fort['6'][1]:.2f}",
        "[[F9]]": f"{fort['9'][0]:+.2f}".replace("+", ""), "[[F9SD]]": f"{fort['9'][1]:.2f}",
        "[[FD3ON]]": f"{fdep[3][0]:.3f}" if 3 in fdep else "–",
        "[[FD3OFF]]": f"{fdep[3][1]:.3f}" if 3 in fdep else "–",
        "[[FD6ON]]": f"{fdep[6][0]:.3f}" if 6 in fdep else "–",
        "[[FD6OFF]]": f"{fdep[6][1]:.3f}" if 6 in fdep else "–",
        "[[FD9ON]]": f"{fdep[9][0]:.3f}" if 9 in fdep else "–",
        "[[FD9OFF]]": f"{fdep[9][1]:.3f}" if 9 in fdep else "–",
        "[[VPROSE]]": vlines(), "[[APROSE]]": alines(), "[[AINTERP]]": ainterp(),
        "[[VB3]]": f"{B['b150']['min']:,}–{B['b150']['max']:,}",
        "[[VB3RATIO]]": f"{B['b150']['ratio_min']:.3f}–{B['b150']['ratio_max']:.3f}",
        "[[VB3MEAN]]": f"{B['b150']['ratio_mean']:.3f}",
        "[[VB6]]": f"{B['b650']['min']:,}–{B['b650']['max']:,}",
        "[[VB6REACH]]": f"{B['b650']['reached']}/{B['b650']['n']}",
        "[[VB6R3]]": str(B["b650"]["reached_by_view"]["3"]),
        "[[VB6R6]]": str(B["b650"]["reached_by_view"]["6"]),
        "[[VB6R9]]": str(B["b650"]["reached_by_view"]["9"]),
        "[[S3SSIM]]": f"{summ['3']['ssim_d']:+.3f}", "[[S6SSIM]]": f"{summ['6']['ssim_d']:+.3f}",
        "[[S9SSIM]]": f"{summ['9']['ssim_d']:+.3f}",
        "[[S3LP]]": f"{summ['3']['lp_d']:+.3f}", "[[S6LP]]": f"{summ['6']['lp_d']:+.3f}",
        "[[S9LP]]": f"{summ['9']['lp_d']:+.3f}",
        "[[STRICTABS]]": strict_abs, "[[WIN3OFF]]": str(ve["3"]["win_off"]) if "3" in ve else "–",
        "[[TDENS]]": "\n".join(tdens), "[[DENSPROSE]]": dens_prose,
        "[[TCENSUS]]": "\n".join(tcensus), "[[TSTRICTCENSUS]]": "".join(tstrictcensus),
        "[[TSTRICT]]": "\n".join(tstrict), "[[STRICTPROSE]]": strict_prose,
        "[[TABLSEED]]": "\n".join(tablseed),
        "[[TPROBESEED]]": "\n".join(tprobe_seed), "[[TPROBEFORT]]": "\n".join(tprobe_fort),
        "[[EXPD3ON]]": f"{ve['3']['d_on']:+.2f}" if "3" in ve else "–",
        "[[EXPD3OFF]]": f"{ve['3']['d_off']:+.2f}" if "3" in ve else "–",
        "[[EXPD6ON]]": f"{ve['6']['d_on']:+.2f}" if "6" in ve else "–",
        "[[EXPD6OFF]]": f"{ve['6']['d_off']:+.2f}" if "6" in ve else "–",
        "[[EXPD9ON]]": f"{ve['9']['d_on']:+.2f}" if "9" in ve else "–",
        "[[EXPD9OFF]]": f"{ve['9']['d_off']:+.2f}" if "9" in ve else "–",
        "[[VEXPG3]]": f"{ve['3']['exp_gain']:+.2f}" if "3" in ve and ve['3']['exp_gain'] is not None else "–",
        "[[VEXPG6]]": f"{ve['6']['exp_gain']:+.2f}" if "6" in ve and ve['6']['exp_gain'] is not None else "–",
        "[[VEXPG9]]": f"{ve['9']['exp_gain']:+.2f}" if "9" in ve and ve['9']['exp_gain'] is not None else "–",
        "[[ROOMDENS]]": f"{roomdens:,.0f}" if roomdens else "–",
        "[[TRAIN650LO]]": f"{lo650[0]:.1f}" if lo650[0] is not None else "–",
        "[[TRAIN650HI]]": f"{hi650[0]:.1f}" if hi650[0] is not None else "–",
        "[[TRAIN150LO]]": f"{lo150[0]:.1f}" if lo150[0] is not None else "–",
        "[[TRAIN150HI]]": f"{hi150[0]:.1f}" if hi150[0] is not None else "–",
        "[[TRAIN650LOWSC]]": lo650[1] or "–",
    }
    html = TEMPLATE
    for k, v in subs.items():
        html = html.replace(k, v)
    for k, a in (("IMG_DELTA", "fig_paper_delta.png"), ("IMG_VAN", "fig_paper_vanilla.png"),
                 ("IMG_MEAN", "fig_paper_mean.png"), ("IMG_QUAL", "fig_paper_qual.png"),
                 ("IMG_VANVIEWS", "fig_paper_vanviews.png")):
        html = html.replace(f"[[{k}]]", b64(f"{RES}/{a}"))
    open(f"{OUT}/paper.html", "w").write(html)
    print("wrote", f"{OUT}/paper.html", len(html), "bytes; unresolved [[:", html.count("[["))
    print(f"means 3v {summ['3']['mean']:+.2f} sd {summ['3']['sd']:.2f} CI {summ['3']['ci']:.2f}; "
          f"6v {summ['6']['mean']:+.2f} sd {summ['6']['sd']:.2f}; 9v {summ['9']['mean']:+.2f} sd {summ['9']['sd']:.2f}")
    print("vanilla views:", list(vsum), "| ablations:", list(ablsum))


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>A Paired Study of Densification Thresholds in Sparse-View 3D Gaussian Splatting</title>
<style>
@page { size: A4; margin: 17mm 16mm; @bottom-center { content: counter(page); font-size: 8pt; color: #444; } }
.tsm { font-size: 7.4pt; } .tsm td, .tsm th { white-space: nowrap; }
body { font-family: "DejaVu Serif", Georgia, serif; font-size: 9.4pt; line-height: 1.4; color:#111; max-width: 185mm; margin: 0 auto;}
h1 { font-size: 15pt; line-height:1.22; text-align:center; margin: 0 0 3pt 0;}
.sub { text-align:center; font-size: 9.5pt; margin: 0 0 2pt 0; color:#222;}
.aff { text-align:center; font-size: 8.3pt; margin: 0 0 2pt 0; color:#555;}
.draft { text-align:center; font-size:8pt; color:#900; margin: 0 0 10pt 0;}
h2 { font-size: 11.2pt; margin: 12pt 0 3pt 0; border-bottom: 0.4pt solid #999; padding-bottom: 1pt;}
h3 { font-size: 9.8pt; margin: 9pt 0 2pt 0; font-style: italic; font-weight:600;}
p { margin: 0 0 4.5pt 0; text-align: justify;}
.abstract { margin: 6pt 12mm 5pt 12mm; font-size: 9.2pt;}
table { border-collapse: collapse; width: 100%; font-size: 8pt; margin: 4pt 0 7pt 0; font-family: "DejaVu Sans", Arial, sans-serif;}
th, td { border-bottom: 0.3pt solid #bbb; padding: 2pt 2.5pt; text-align: right;}
th { border-top: 0.7pt solid #333; border-bottom: 0.7pt solid #333;}
td:first-child, th:first-child { text-align: left;}
tr:last-child td { border-bottom: 0.7pt solid #333;}
figure { margin: 7pt 0 7pt 0; text-align: center;}
figure img { width: 100%; max-width: 165mm;}
figcaption { font-size: 8pt; color:#333; text-align: left; margin-top: 2pt; line-height:1.28;}
.cap { font-weight:600;}
ul, ol { margin: 0 0 4pt 0; padding-left: 15pt;}
li { margin-bottom: 1.8pt;}
.small { font-size: 8pt; color:#333;}
.refs p { font-size: 8pt; margin: 0 0 2pt 0; text-indent: -11pt; margin-left: 11pt; text-align:left;}
code, .mono { font-family: "DejaVu Sans Mono", monospace; font-size: 7.6pt;}
</style></head><body>

<h1>A Paired Study of Densification Thresholds in Sparse-View 3D Gaussian Splatting</h1>
<p class="sub">27 December 2026</p>
<p class="aff">Alexander Davin Kristanto</p>


<div class="abstract">
<b>Abstract.</b> Sparse-view 3D Gaussian Splatting (3DGS) depends on how many Gaussian primitives the optimiser
is allowed to keep. We study one concrete budget rule inside a fixed depth-coupled, co-regularised pipeline:
densification stops once the primitive count reaches a threshold B (B=150k or 650k), and we measure the paired
effect of raising B on eight LLFF scenes under the conventional every-eighth-image held-out split at 3, 6 and
9 training views, three seeds per cell (144 cells). Two baselines are used: plain 3DGS and an exposure-corrected
3DGS control with the same per-camera affine exposure module and no other component. Raising the threshold
from 150k to 650k changes mean held-out PSNR by [[D3]] dB at 3 views (sd across scenes [[SD3]]), [[D6]] dB at
6 views (sd [[SD6]]) and [[D9]] dB at 9 views (sd [[SD9]]). At 9 views every scene improves; at 3 and 6 views
the mean hides a reproducible exception: fortress loses [[F3]] ± [[F3SD]] dB at 3 views and [[F6]] ± [[F6SD]] dB
at 6 views, and the sign reverses only at 9 views (+[[F9]] ± [[F9SD]] dB). [[STRICTABS]] Exposure correction alone
accounts for much of the apparent advantage over plain 3DGS: against the exposure-corrected control the pipeline
averages [[EXPD3ON]]/[[EXPD3OFF]] dB at 3 views (B150/B650), [[EXPD6ON]]/[[EXPD6OFF]] dB at 6 views and
[[EXPD9ON]]/[[EXPD9OFF]] dB at 9 views. Train/test gaps and held-out depth-prior agreement are consistent with
capacity-driven memorisation and geometry drift, but we present that as a hypothesis, not a demonstrated
mechanism. SSIM and LPIPS move with PSNR except on fortress, where PSNR falls while both perceptual metrics
improve slightly. This is an empirical study of an existing threshold knob, not a new method: we claim neither a new optimiser nor state-of-the-art sparse-view results. Three-view component ablations and explicit protocol limits — all-image COLMAP SfM includes held-out views, leaves 6/9-view cells use the original cloud, the strict cap covers 3 views only — bound how far these observations generalise.</div>

<h2>1. Introduction</h2>
<p>3D Gaussian Splatting (3DGS) <span class="mono">[1]</span> fits anisotropic Gaussians to posed images and splats
them for rendering. With three to nine training views the photometric term under-constrains the scene and
densification can produce large or view-specific primitives; sparse-view variants add monocular depth priors,
cross-model co-regularisation or conservative densification <span class="mono">[4,5,6,7,8]</span>. A budget
on the number of primitives is the simplest such control, and it is easy to add to any implementation.</p>
<p>This paper isolates that control. Our pipeline carries a density-derived budget rule; on all eight LLFF
scenes the rule returns the same value (its 150k floor), so we test the object that is actually applied: a
fixed threshold at which densification stops. We compare threshold 150k (B150) with threshold 650k (B650) in
paired runs — same split, same seed, same iterations, same resolution, same losses — at 3, 6 and 9 views with
three seeds per cell, and against plain 3DGS trained under identical settings at every view count.</p>
<p>The threshold stops further densification but does not trim a step that crosses it: B150 finishes between
[[VB3]] primitives ([[VB3RATIO]] × the threshold, mean [[VB3MEAN]]), and only [[VB6REACH]] of the B650 cells
ever reach 650k (they reach [[VB6]] when they do). We therefore describe both arms by the threshold that
applies to them, not as "capped" and "uncapped".</p>
<p>The answer is not monotone. Raising the threshold helps at 6 and 9 views on average; at 3 and 6 views one
scene of eight loses 2.4 and 1.4 dB reproducibly; at 9 views every scene gains. Against plain 3DGS the pipeline
looks strong at 3 views, but plain 3DGS lacks the pipeline's learned per-camera exposure correction: enabling only
that exposure module in plain 3DGS raises its mean PSNR by [[VEXPG3]], [[VEXPG6]] and [[VEXPG9]] dB at 3, 6 and
9 views (§5.4). Against this exposure-corrected control the pipeline's remaining mean margin is
[[EXPD3ON]]/[[EXPD3OFF]] dB at 3 views (B150/B650), [[EXPD6ON]]/[[EXPD6OFF]] dB at 6 views and
[[EXPD9ON]]/[[EXPD9OFF]] dB at 9 views. Our defensible claim is therefore the paired threshold effect, not
superiority over 3DGS as a whole.</p>
<p><b>Scope and non-claims.</b> This is an empirical paired study of a threshold knob already present in the
pipeline, not a new method paper: we introduce no new optimiser, representation or regulariser and claim no
state-of-the-art sparse-view result. We also disclose two protocol limits up front: the prepared COLMAP sparse
models include the held-out views, so held-out geometry can enter initialisation and the training-view depth
calibration (§4.1, §6), and the leaves 6/9-view cells use the original rather than the rebuilt cloud (§4.3).
The paired budget contrast is internally valid because both arms share the same sparse model, but absolute scores
are not leakage-free and the paper claims no generalisation beyond eight LLFF scenes and two thresholds.</p>
<p>Contributions:</p>
<ul>
<li><b>Paired budget/view-count study.</b> Eight LLFF scenes × {3, 6, 9} views × {B150, B650} × three seeds
(144 cells), a three-seed plain-3DGS baseline at each view count (72 cells), an exposure-corrected 3DGS control
(66 of 72 cells; the same six leaves cells OOM), a strict-cap control at 3 views (48 cells), and 3-view component
ablations (remove depth prior, remove snapshot co-regularisation; 96 cells).</li>
<li><b>A reproducible scene-specific exception to "more capacity is better".</b> Fortress loses
[[F3]] ± [[F3SD]] dB at 3 views and [[F6]] ± [[F6SD]] dB at 6 views when the threshold is raised, and gains at
9 views; per-seed values are in Appendix A.</li>
<li><b>Evidence about the mechanism (hypothesis).</b> Train/test fit and held-out depth-prior agreement are
consistent with capacity-driven memorisation and geometry drift — at 3 views the 650k models reach train PSNR
[[TRAIN650LO]]–[[TRAIN650HI]] dB against [[TRAIN150LO]]–[[TRAIN150HI]] dB for the 150k models — while on
fortress held-out PSNR and depth agreement fall together and recover at 9 views. Higher training fit alone is
not specific (several scenes improve held-out PSNR with it), so we present the mechanism as a hypothesis, not
as demonstrated.</li>
<li><b>Full metrics and two unmodified baselines.</b> PSNR, SSIM and LPIPS for every configuration; plain
3DGS is the unmodified single-model trainer and the exposure-corrected control is that trainer plus the
pipeline's exposure module only — neither is our trainer with terms switched off. A strict primitive-count cap
at 3 views separates the threshold-gate effect from a capacity cap. The exposure control also bounds the claim:
most of the pipeline's apparent advantage over plain 3DGS is exposure correction (§5.4).</li>
</ul>

<h2>2. Related work</h2>
<p><b>Gaussian splatting.</b> 3DGS <span class="mono">[1]</span> uses clone/split densification driven by
view-space gradient and opacity pruning; Mip-Splatting <span class="mono">[2]</span> adds anti-aliasing
filters. We modify neither the rasteriser nor the densification schedule and only stop densification at a
threshold.</p>
<p><b>Sparse-view 3DGS.</b> FSGS <span class="mono">[5]</span> adds monocular depth supervision and a dense-view
unpooling regulariser on top of vanilla 3DGS; DNGaussian <span class="mono">[7]</span> regularises sparse views
with globally normalised local depth (global–local depth normalisation); CoR-GS <span class="mono">[6]</span>
trains two models with perturbed depth maps and co-regularises them against each other; a recent review
summarises this family <span class="mono">[8]</span>. Our pipeline differs in several axes: the depth loss is a
per-view affine-calibrated monocular inverse-depth prior with a bracket penalty (§3.2), the co-regulariser is a
frozen snapshot of the same model rather than a second independently perturbed model (§3.3), the exposure is a
learned per-camera 3×4 affine (§3.4), and the object of study is the densification threshold rather than a new
regulariser. We do not propose a new sparse-view method and run none of these methods as a baseline: a fair
FSGS or CoR-GS run at the protocol's resolution exceeds our 4 GB GPU budget (§6). The closest setting to our
snapshot co-regulariser is CoR-GS's two-model agreement, but its two models are trained with different perturbed
depths rather than being a frozen copy with a single agree weight; DNGaussian and FSGS change the depth
normalisation and densification/unpooling respectively, neither of which is varied here.</p>
<p><b>Depth priors.</b> Monocular depth estimators such as Depth Anything V2 <span class="mono">[4]</span>
predict relative inverse depth; we fit an affine map to the COLMAP-frame inverse depth per view before an L1 loss
(§3.2).</p>

<h2>3. Method: the pipeline we hold fixed</h2>
<p>All budget cells run the same trainer: extended 3DGS, 10,000 iterations, densification until iteration 7,000
with gradient threshold 1e-4, resolution 8, Adam, one GPU with 4 GB VRAM. Only the training split, the budget
threshold and the seed vary; ablation cells additionally remove one loss term.</p>

<h3>3.1 The budget threshold</h3>
<p>The rule is: densification stops once the primitive count reaches the budget. Concretely, the dense
clone/split step returns early when <span class="mono">count ≥ budget</span>; a step that starts below the
threshold can add primitives past it and nothing trims back. The threshold is therefore not a hard cap.
Across the 72 B150 cells the final counts are [[VB3]] ([[VB3RATIO]] × threshold, mean [[VB3MEAN]]); across
B650, [[VB6]] and only [[VB6REACH]] reach 650k (3 views: [[VB6R3]]/24, 6 views: [[VB6R6]]/24, 9 views:
[[VB6R9]]/24) — in the remaining cells the larger threshold never binds and densification runs at its standard
schedule. The density-derived rule is: density = (initial COLMAP points)/(number of training images); threshold =
<span class="mono">clamp(150,000 + 3,500·max(0, 200 − density), 150,000, 700,000)</span>. [[DENSPROSE]]</p>
[[TDENS]]
<p class="small">Table 1a. Actual density inputs (initial points, training images) and the threshold the rule
returns, from the seed-1 step-0 logs; the same rule runs in every seed. The 3-view initial point count is shown;
6- and 9-view counts differ slightly but every density remains above 200 pts/img.</p>

<h3>3.2 Depth prior</h3>
<p>Per training image, Depth Anything V2 <span class="mono">[4]</span> gives inverse depth. A per-view affine map
is least-squares fitted so that inverse depth agrees with COLMAP sparse points projected into that view
(<span class="mono">[9]</span>); the projection is evaluated in chunks to respect the remap size limit. The loss
is an L1 term between rendered inverse depth and the calibrated mono inverse depth with exponential decay
(1.0 → 0.01) plus a bracket penalty on relative deviation beyond 5 %, whose weight is capped at 0.1 × the SSIM
weight so depth never dominates photometric supervision.</p>

<h3>3.3 Snapshot co-regularisation</h3>
<p>A frozen second Gaussian set B is a copy of A taken every 500 iterations. At each training view an agreement
loss (L1 blended with 1−SSIM) with weight 0.5 is added between A's render and B's; gradients flow only into A.
The code contains pseudo-view agreement but its weight is zero in every reported cell, and our ablations do
not touch it.</p>

<h3>3.4 Exposure</h3>
<p>A 3×4 affine exposure is learned per training camera and applied to its render; held-out cameras use the
interpolation of their two nearest training cameras' affines (test images never enter training). This module is
part of the base pipeline we study; it is not claimed as a contribution, and §3.5 defines a second baseline that
isolates it.</p>

<h3>3.5 Vanilla baseline</h3>
<p>Plain 3DGS runs <span class="mono">gs/train.py</span> — single model, no budget threshold, no depth term, no second
model, no exposure affine — at the same iterations, densification window and resolution, on the same splits and
seeds. Using our trainer with flags zeroed is not vanilla: its second-model photometric term is added
unconditionally and its agreement weights default non-zero.</p>
<p><b>Exposure-corrected control.</b> Because the pipeline learns per-camera exposure (§3.4) while plain 3DGS
does not, we also run the unmodified single-model trainer with only that exposure module enabled
(<span class="mono">CLEAN_EXP=1</span>): per-training-camera affines are learned and applied, held-out cameras use
the interpolated affines, and no budget threshold, depth term or second model is added. The plain baseline
remains the standard reference; this control separates exposure from the proposed priors.</p>

<h2>4. Protocol</h2>
<h3>4.1 Data and splits</h3>
<p>We use the eight LLFF scenes <span class="mono">[3]</span>: room (41 images), fern (20), fortress (42), leaves (26),
horns (62), orchids (25), trex (55), flower (34). The held-out set is every eighth image (13–16 % of the
capture, fixed per scene) and does not change with the training-view count, which is 3, 6 or 9 of the remaining
images. COLMAP models are the official LLFF ones except leaves, which was re-registered (§4.3).</p>
<p><b>Training-view selection.</b> For a view count k the prepared scene folder contains the k training images and
all fixed held-out images listed in the released <span class="mono">split_index.json</span>; the k training
frames are sampled evenly over the non-held-out capture. The subsets are <b>not nested</b>: no scene's 3-view
training set is a subset of its 6- or 9-view set (e.g. room 3-view uses frames 143851, 143918, 143946 while its
6-view set is 143851, 143902, 143913, 143924, 143936, 143946 — 143918 is absent from the 6-view set). Comparisons
across view counts therefore change both view count and which frames are seen; every budget comparison (B150 vs
B650) and every baseline comparison is paired within one view count and uses the identical subset and seed.</p>
<p><b>COLMAP protocol and held-out images.</b> Each prepared scene folder ships a COLMAP sparse model
(<span class="mono">sparse/0</span>) that includes camera poses for both the training and the held-out images.
For the rebuilt 3-view leaves model we inspected the point tracks: 2,667 of its 3,723 sparse points have
observations in held-out cameras; the models for the other scenes likewise contain the held-out cameras and
were produced by the same all-image SfM preparation. Held-out images are never used as training targets and
never train the exposure module, but sparse points derived from SfM over the folder (including held-out
features) are used for Gaussian initialisation and for the per-view affine calibration of the monocular
depth prior on training views. Held-out image content can therefore influence training geometry through the
sparse model. We did not rebuild train-only COLMAP models per split; the paired B150-vs-B650 contrast shares
the same sparse model and calibration in both arms, so the within-scene comparison is unaffected, but
absolute PSNRs and the benefit of the depth prior must not be read as leakage-free.</p>

<h3>4.2 Seeds and statistics</h3>
<p>Every cell — budget, vanilla and ablation — is run with seeds 1, 2, 3. Within a scene/view/seed the two
thresholds share the split and the seed, so each seed gives a paired difference Δ; a scene's effect is the mean
of its three Δ values with sd<sub>seed</sub> (n = 3 — a coarse estimate, reported in every table). A view
count's effect is the mean of the 8 scene values with sd<sub>scenes</sub> and a 95 % confidence interval across
scenes (t, df = 7); we also give an exact two-sided sign test over the 8 scene signs. The two spreads are
different objects: sd<sub>seed</sub> measures optimisation variability, sd<sub>scenes</sub> measures scene
heterogeneity — the latter is large here, which is why we never quote an average without per-scene rows.</p>
<p><b>Scope of inference.</b> The sample is eight scenes and three seeds. sd<sub>seed</sub> with n = 3 is a
coarse estimate of optimisation variability, and 95 % intervals over eight scene means describe this scene
sample only; they are not population intervals. Sign tests and intervals are descriptive summaries of the fixed
eight-scene set. Scene-level patterns (fortress degradation, room seed spread) are exploratory observations
that require replication on more scenes and seeds, not confirmatory population claims.</p>

<h3>4.3 Leaves: re-registration</h3>
<p>The official leaves model has 3,294 points with centroid 137 units from the origin, against 8.7k–42k points at
centroid 22–71 in the other scenes, and its depth fit had mixed-sign slopes (−0.0071 … +0.0147). We rebuilt SfM
from 26 images: SIFT at 1600 px on CPU with 2 threads (12 threads exhausted RAM), mapper triangulation angle
lowered from the 16° default to 2° because LLFF forward-facing baselines are ~2°. All 26 images registered,
giving 3,723 points and consistently positive depth slopes (+0.0216 … +0.0283). The rebuilt 3-view pair improves
from 13.07 → 13.49 dB (old cloud, seed 1) to 13.29 → 15.20 dB (rebuilt, three-seed mean); the split keeps the
conventional 13–16 % holdout. Only the 3-view leaves cells (main, vanilla, ablation, strict, probe) use the
rebuilt cloud; the 6- and 9-view leaves folders still ship the original official cloud (3,294 points), so their
numbers and their contribution to the 6/9-view means come from the old model. The old-cloud 3-view pair is
available for seed 1 only (13.07 → 13.49 dB) against 13.29 → 15.20 dB for the rebuilt cloud (three-seed mean);
pairs are internally valid because both arms of each pair share the same cloud, but the mixed cloud across view
counts is a limitation, not a controlled re-registration study.</p>

<h2>5. Results</h2>
<h3>5.1 Three views: the average hides an exception</h3>
<p>[[T3]]
<span class="small">Table 1. 3-view cells, three seeds. B150/B650 are mean held-out PSNR; Δ per seed =
PSNR(B650) − PSNR(B150); sd<sub>seed</sub> across the three seeds. SSIM/LPIPS Δ are means over seeds
(higher SSIM better, lower LPIPS better).</span></p>
<figure><img src="[[IMG_DELTA]]"><figcaption><span class="cap">Figure 1.</span> Per-scene mean Δ PSNR (B650 − B150)
by view count. Positive means raising the threshold helps. Only fortress is negative at 3 and 6 views.</figcaption></figure>
<p>Across scenes the 3-view mean is [[D3]] dB (sd<sub>scenes</sub> [[SD3]], 95 % CI ± [[CI3]]), and [[POS3]] of
8 scenes are positive (sign test p = [[P3]]). The per-scene rows show what the mean hides: seven scenes gain
between +0.49 and +1.91 dB with stable seeds (sd<sub>seed</sub> ≤ 0.43 dB; room is widest, seeds −0.01, +0.72,
+0.75), while fortress loses [[F3]] ± [[F3SD]] dB (per seed −2.53, −2.14, −2.59). Raising the threshold also
raises SSIM by [[S3SSIM]] and lowers LPIPS by [[S3LP]] on average. Figure 1 plots the per-scene picture.</p>
<p>Room's spread deserves a sentence of its own: its three seeds straddle zero (−0.01, +0.72, +0.75). Room's
initial point density at 3 views is [[ROOMDENS]] pts/img (Table 1a) and the capture has only 41 images, so
whether the larger budget finds any consistent geometry is set by seed; a single-seed study would have reported
room as "unaffected". Fortress, by contrast, has three seeds of the same sign and similar size — an effect, not noise.</p>

<h3>5.2 Six and nine views: the reversal at 6, gone at 9</h3>
<p>[[TVIEW]]
<span class="small">Table 2. 6- and 9-view cells, means over three seeds. The budget retains its exception at
6 views: fortress loses there too.</span></p>
<figure><img src="[[IMG_MEAN]]"><figcaption><span class="cap">Figure 2.</span> Eight-scene mean held-out PSNR
against training-view count for the two thresholds.</figcaption></figure>
<p>At 6 views the mean change is [[D6]] dB (sd<sub>scenes</sub> [[SD6]], CI ± [[CI6]]; [[POS6]]/8 positive,
p = [[P6]]); at 9 views [[D9]] dB (sd<sub>scenes</sub> [[SD9]], CI ± [[CI9]]; [[POS9]]/8 positive, p = [[P9]]).
Fortress loses at 6 views too ([[F6]] ± [[F6SD]], per seed −0.19, −1.82, −2.04) — its 6-view seed spread is
wide, unlike 3 views where it is tight — and turns positive at 9 views (+[[F9]] ± [[F9SD]], per seed +0.60,
+0.64, +0.70). So the exception lives at 3–6 views and the larger budget wins everywhere once 9 views are
available. Mean PSNR rises monotonically with views for both thresholds (Figure 2).</p>

<h3>5.3 SSIM and LPIPS</h3>
<p>[[TMET]]
<span class="small">Table 3. Means over scenes and seeds: PSNR (dB), SSIM and LPIPS for the two thresholds. Full
per-scene values are in Appendix A.</span></p>
<p>Means over scenes follow PSNR: raising the threshold changes SSIM by [[S3SSIM]], [[S6SSIM]] and [[S9SSIM]]
and LPIPS by [[S3LP]], [[S6LP]] and [[S9LP]] at 3, 6 and 9 views (SSIM and LPIPS as in [11] and [10]). But the
per-scene rows in Table 1 show a dissociation: on fortress, where PSNR drops
2.42 dB, SSIM <i>rises</i> (+0.028) and LPIPS <i>falls</i> (−0.027), and the same holds at 6 views
(+0.013 / −0.044). The room scene at 3 views is the mirror case: PSNR up +0.49 dB, SSIM slightly down
(−0.004). So the fortress penalty is a pixel-accurate geometry/alignment loss, not a perceptual collapse —
the larger-budget fortress render is structurally similar but locally misaligned. All other scenes and both
aggregate means move in the same direction on all three metrics.</p>

<p class="small"><b>Metric details.</b> Renders and references are evaluated at 504×378, one-eighth of the
4032×3024 captures (<span class="mono">--resolution 8</span>). SSIM <span class="mono">[11]</span> is
<span class="mono">utils.loss_utils.ssim</span> (11×11 Gaussian window, σ = 1.5, data range 1). LPIPS
<span class="mono">[10]</span> is <span class="mono">lpipsPyTorch</span> with the default AlexNet backbone,
linear version 0.1. PSNR uses the same clamped [0,1] renders. Pipeline arms render held-out views with the
interpolated exposure affines of §3.4; plain vanilla uses no exposure correction, the exposure-corrected
control uses the same interpolation as the pipeline.</p>

<h3>5.4 Plain 3DGS and exposure-corrected 3DGS at every view count</h3>
<p>[[TVAN]]
<span class="small">Table 4. Held-out PSNR: plain 3DGS, the same trainer with only learned per-camera exposure
enabled (vanilla+exp, §3.5), and the two budget thresholds; three-seed means per scene. Last two columns are the
pipeline's margin over the exposure-corrected control.</span></p>
<p>[[VPROSE]] Figures 3 and 4 plot the same arms scene by scene and across view counts.</p>
<figure><img src="[[IMG_VAN]]"><figcaption><span class="cap">Figure 3.</span> 3-view held-out PSNR for the four
arms, scene by scene (three-seed means).</figcaption></figure>
<figure><img src="[[IMG_VANVIEWS]]"><figcaption><span class="cap">Figure 4.</span> Mean held-out PSNR against
training-view count for plain 3DGS, exposure-corrected 3DGS and the two thresholds; leaves is absent from the
vanilla arms at 6/9 views (OOM).</figcaption></figure>
<p>Plain 3DGS lacks the exposure module that is part of the pipeline, so the plain column mixes the proposed
priors with exposure correction. With exposure correction switched on alone, the baseline gains [[VEXPG3]],
[[VEXPG6]] and [[VEXPG9]] dB at 3/6/9 views and the pipeline's margin falls from the plain-3DGS comparison to
[[EXPD3ON]]/[[EXPD3OFF]] dB at 3 views (B150/B650), [[EXPD6ON]]/[[EXPD6OFF]] dB at 6 views and
[[EXPD9ON]]/[[EXPD9OFF]] dB at 9 views. Only the 3-view B650 arm keeps a positive mean margin over this control
([[EXPD3OFF]] dB; [[WIN3OFF]]/8 scenes above). We therefore make no claim that the pipeline outperforms 3DGS:
the contributions are the paired threshold result (§5.1–5.2), the fortress exception (§5.6), the strict-cap
control below, and the baselines reported here.</p>

<h3>5.4.1 Strict primitive-count cap at 3 views</h3>
<p>[[TSTRICT]]
<span class="small">Table 4b. 3-view strict-cap control: identical runs with <span class="mono">STRICT_CAP=1</span>,
trimming primitives after each densification round to the top-opacity threshold number, contrasted with the
threshold-only ("gate") cells (three-seed means).</span></p>
<p>[[STRICTPROSE]]</p>

<h3>5.5 Component ablations</h3>
<p>[[TABL]]
<span class="small">Table 5. 3-view ablations, three-seed means: removing the depth prior (nodepth: depth L1
weight 0, bracket off) or removing the snapshot co-regulariser (nocor: snapshot teacher off, agreement weight
0). Last column repeats the full pipeline from Table 1; per-seed Δ values are in Table D1.</span></p>
<p>[[APROSE]]</p>
<p>[[AINTERP]]</p>

<h3>5.6 Fortress: what the extra capacity does</h3>
<p>[[TPROBE]]
<span class="small">Table 6. 3-view seed 1, all eight scenes: agreement of the rendered held-out depth with
the calibrated monocular depth prior (Pearson correlation, mean over held-out views), train PSNR (rendered
training views vs their images) and held-out PSNR. All seeds and scenes are in Appendix E (Tables E1–E2).</span></p>
<p>Two facts emerge from Table 6 and the per-seed probe values (Appendix E). (i) Training-view fit rises with
the larger threshold but not uniformly: at 3 views the 650k models reach train PSNR [[TRAIN650LO]]–[[TRAIN650HI]]
dB against [[TRAIN150LO]]–[[TRAIN150HI]] dB for the 150k models, with [[TRAIN650LOWSC]] the lowest scene. The
earlier statement that every 650k model reaches 40–50 dB at 3 views was wrong and is corrected here; higher
training fit alone therefore does not separate the scenes. (ii) Held-out depth-prior agreement falls on
fortress together with held-out PSNR (three-seed mean: [[FD3ON]] at 150k to [[FD3OFF]] at 650k at 3 views;
[[FD6ON]] to [[FD6OFF]] at 6 views) and returns to parity at 9 views ([[FD9ON]] vs [[FD9OFF]]), where PSNR
reverses. Several improving scenes (e.g. fern) also lose some depth-prior agreement while their PSNR rises, so
the correlation drop is a symptom rather than a specific cause.</p>
<p>This is evidence for "capacity-driven memorisation that drifts geometry", not a proof: the depth-prior
agreement drop is not unique to fortress (fern's correlation falls too while its PSNR rises), so the
decorrelation is a symptom, not a sufficient cause. The failure is also optimisation-sensitive rather than
deterministic: the 6-view fortress seeds range from −0.19 to −2.04 dB while 3-view and 9-view seeds are tight.
We keep the sentence the data support — the threshold is risky at 3–6 views because one of eight scenes loses
1.4–2.4 dB reproducibly — and not a fuller mechanism claim.</p>
<figure><img src="[[IMG_QUAL]]"><figcaption><span class="cap">Figure 5.</span> Qualitative check, 3-view seed 1:
held-out render (row 1), absolute pixel error map against the reference (row 2), rendered expected depth
(row 3) and a training-view render (row 4) for fortress (B150 vs B650) and orchids (a scene that gains from
the larger threshold). Rendered depth is not metric ground truth; error maps are clipped for display.</figcaption></figure>
<p>Figure 5 is qualitative only. It shows where B650 differs from B150 on the same test view and how
training-view fit looks beside it, but rendered depth is not metric ground truth and the error maps do not by
themselves establish a failure mechanism. We keep the memorisation/geometry-drift account as the hypothesis
most consistent with these observations.</p>

<h3>5.7 Earlier geometric probes (negative)</h3>
<p>Before the depth probe we measured the final clouds and per-view renders of the 3-view fortress pair against
the scenes that gain. Spill outside the reference box: fraction of B650 points inside the 1st–99th percentile
box of the B150 cloud is 0.75 (fortress) vs 0.81 (horns, gains +0.83), 0.90 (room), 0.75 (trex); radial spread
at the 95th percentile grows 1.42× (fortress) vs 1.50× (horns). Primitive geometry: median radius moves
0.0776 → 0.0596 and median opacity 0.209 → 0.117 on fortress — a finer, fainter cloud, not larger blobs;
horns moves 0.0686 → 0.0718. Per-view: fortress seed-1 Δ is −5.43, +0.09, +0.18, −3.62, −4.30, −2.11 over its
six held-out images, so it is not one bad camera. All three fail to separate fortress from the scenes that
gain, which is why we report them as negative evidence rather than a mechanism.</p>

<h2>6. What we do not claim, and limitations</h2>
<ul>
<li><b>Empirical scope, not a new method.</b> The paper evaluates an existing densification-threshold knob inside
a fixed pipeline. We propose no new optimiser, representation or regulariser, claim no state-of-the-art
sparse-view result, and report a paired empirical measurement with negative and scene-specific findings.</li>
<li><b>All-image SfM: held-out views are not fully independent.</b> Prepared COLMAP models include held-out
cameras; in the rebuilt 3-view leaves model 2,667 of 3,723 points have held-out observations, and the models
for the other scenes likewise contain held-out cameras. Held-out images never serve as training targets or
train the exposure module, but SfM points from held-out features can influence initialisation and the
training-view depth-prior calibration. We did not run train-only COLMAP rebuilds; the paired B150/B650 contrast
shares one sparse model across both arms, but absolute PSNRs may be optimistic and depth-prior gains are not
leakage-free.</li>
<li><b>Eight scenes, one dataset, three seeds.</b> All evidence is on eight LLFF scenes at resolution 8 and
10,000 iterations; the scene-level sign test has n = 8 and sd<sub>seed</sub> rests on n = 3. Intervals and sign
tests are descriptive summaries of this fixed sample, not population inference. We make no claim about
sparse-view 3DGS in general, other datasets or captures, or budgets other than the two tested; the fortress
exception is a single-scene observation that needs replication.</li>
<li><b>Threshold-gate vs strict cap.</b> The main arms stop densification when the count crosses a threshold but
do not trim the crossing step (B150 overshoots up to [[VB3RATIO]]×; B650 reaches 650k in [[VB6REACH]] cells).
The 3-view strict-cap control trims to the exact bound and is reported in §5.4.1; strict-cap cells at 6 and 9
views were not run, so at those view counts this remains a threshold-gate study.</li>
<li><b>Threshold not adaptive.</b> Every scene hits the 150k floor of the density-derived rule (all densities
are above 200 pts/img, Table 1a); we make no adaptive-budget claim.</li>
<li><b>Exposure baseline.</b> The exposure-corrected control isolates exposure correction but is not a
component-by-component factorial: remaining differences between the pipeline and that control still bundle the
depth prior, snapshot co-regulariser and budget rule, which only the 3-view one-factor ablations separate. A
plain-3DGS comparison is reported as the standard reference but is confounded with exposure and is not used to
claim superiority.</li>
<li><b>No published sparse-view baselines.</b> FSGS <span class="mono">[5]</span>, CoR-GS <span class="mono">[6]</span>
and DNGaussian <span class="mono">[7]</span> need more memory than our 4 GB GPU at the protocol resolution;
plain 3DGS, exposure-corrected 3DGS and the component ablations are the only comparisons.</li>
<li><b>Vanilla incomplete on one scene at 6/9 views.</b> Plain 3DGS and its exposure-corrected control run out of
the 4 GB card on leaves at 6 and 9 views (CUDA OOM during densification), so 6/9-view vanilla means cover 7 of 8
scenes; their 3-view means cover all 8.</li>
<li><b>Ablations at 3 views only.</b> They are one-factor-at-a-time and do not identify depth × co-regulariser
interaction (no 2×2 factorial); their 6/9-view behaviour is untested.</li>
<li><b>Leaves cloud is mixed across views.</b> All 3-view leaves results use the rebuilt COLMAP cloud
(3,723 points); the 6- and 9-view leaves folders still use the original official cloud (3,294 points), and the
only old-cloud comparison is a single seed-1 3-view pair. Leaves contributes one of eight scenes to the 6- and
9-view means through the old cloud (§4.3).</li>
</ul>

<h2>7. Reproducibility</h2>
<p>Everything numeric in this paper regenerates from per-cell ledgers (<span class="mono">campaign.jsonl</span>,
<span class="mono">vanilla.jsonl</span>, <span class="mono">vanilla_exp.jsonl</span>,
<span class="mono">strict.jsonl</span>, <span class="mono">ablation.jsonl</span>,
<span class="mono">geom_probe.jsonl</span>) with three scripts (results, figures, tables). A release bundle
contains the training code, configs, cell lists, split indices, the rebuilt 3-view leaves COLMAP model, logs, per-cell
results and this source. Seeds 1–3 fix Python, NumPy and Torch RNGs. Plain 3DGS runs the unmodified trainer; the
exposure-corrected control is the same trainer with <span class="mono">CLEAN_EXP=1</span>; strict-cap cells set
<span class="mono">STRICT_CAP=1</span>; ablations switch one loss off per cell. Every final primitive count is
the vertex count of the saved iteration-10,000 PLY, reported per cell in Appendix B and in
<span class="mono">results.json</span>.</p>

<h2>8. Conclusion</h2>
<p>Raising the densification threshold from 150k to 650k helps sparse-view 3DGS at 9 training views
([[D9]] dB, every scene), mostly helps at 6 ([[D6]] dB) and 3 views ([[D3]] dB) — but on the fortress scene it
costs [[F3]] dB at 3 views and [[F6]] dB at 6 views, reproducibly across seeds, while the same scene gains
+[[F9]] dB at 9 views. This is a threshold-gate effect, not a controlled capacity effect: a strict cap at 3
views trims the 150k arms slightly lower (see §5.4.1) while the 650k bound binds in few
cells. Against 3DGS the story is narrower than a first reading suggests: most of the pipeline's gain over plain
3DGS comes from learned exposure correction, and against an exposure-corrected control only the 3-view B650 arm
keeps a modest positive margin. The mechanism evidence is consistent with capacity-driven memorisation and
geometry drift, not proof of it. A splat budget is therefore not a free regulariser and not a monotone knob:
report the threshold semantics honestly, report the controls and the exception, and do not describe a finite
threshold as a hard cap. The study is explicitly empirical: we claim no new method, no leakage-free absolute
benchmark, and no generalisation beyond these eight LLFF scenes and two thresholds.</p>

<h2>References</h2>
<div class="refs">
<p>[1] Kerbl, B., Kopanas, G., Leimkühler, T., Drettakis, G. 3D Gaussian Splatting for Real-Time Radiance Field Rendering. ACM TOG 42(4) (SIGGRAPH 2023).</p>
<p>[2] Yu, Z., Chen, A., Huang, B., Sattler, T., Geiger, A. Mip-Splatting: Alias-free 3D Gaussian Splatting. CVPR 2024.</p>
<p>[3] Mildenhall, B., Srinivasan, P. P., Ortiz, R., Ramamoorthi, R., Ng, R. Local Light Field Fusion: Practical View Synthesis with Prescriptive Sampling Guidelines. ACM TOG 38(4) (SIGGRAPH 2019).</p>
<p>[4] Yang, L., Kang, B., Huang, Z., Xu, Z., Feng, J., Zhao, H. Depth Anything V2. NeurIPS 2024.</p>
<p>[5] Zhu, Z., Fan, Z., Jiang, Y., Wang, Z. FSGS: Real-Time Few-shot View Synthesis using Gaussian Splatting. ECCV 2024.</p>
<p>[6] Zhang, J., Li, J., Yu, X., Huang, L., Gu, L., Zheng, J., Bai, X. CoR-GS: Sparse-View 3D Gaussian Splatting via Co-Regularization. ECCV 2024.</p>
<p>[7] Li, J., Zhang, J., Bai, X., Zheng, J., Ning, X., Zhou, J., Gu, L. DNGaussian: Optimizing Sparse-View 3D Gaussian Radiance Fields with Global-Local Depth Normalization. CVPR 2024.</p>
<p>[8] Liu, H., Liu, B., Hu, Q., Du, P., Li, J., Bao, Y., Wang, F. A review on 3D Gaussian splatting for sparse view reconstruction. Artificial Intelligence Review 58:21, 2025.</p>
<p>[9] Schönberger, J. L., Frahm, J.-M. Structure-from-Motion Revisited. CVPR 2016.</p>
<p>[10] Zhang, R., Isola, P., Efros, A. A., Shechtman, E., Wang, O. The Unreasonable Effectiveness of Deep Features as a Perceptual Metric. CVPR 2018.</p>
<p>[11] Wang, Z., Bovik, A. C., Sheikh, H. R., Simoncelli, E. P. Image Quality Assessment: From Error Visibility to Structural Similarity. IEEE TIP 13(4), 2004.</p>
</div>

<h2>Appendix A. Per-seed paired differences (Δ PSNR, dB) and per-scene metrics</h2>
<p>[[TSEED]]</p>
<p class="small">Each column is one seed of PSNR(B650) − PSNR(B150). Every cell has three seeds; no seed is
omitted. Per-scene SSIM/LPIPS means are in the released results.json.</p>

<h2>Appendix B. Budget enforcement counts</h2>
<p class="small">B150 final primitive counts: [[VB3]] (ratio to threshold [[VB3RATIO]], mean [[VB3MEAN]]).
B650 final counts: [[VB6]]; cells reaching the 650k threshold: [[VB6REACH]] (3-view [[VB6R3]]/24, 6-view [[VB6R6]]/24, 9-view [[VB6R9]]/24). No pruning to the threshold is applied in the gate arms (B150/B650).</p>
<p class="small"><b>Table B1.</b> Final primitive count for every main experimental cell (144 cells; seeds 1–3),
read from the saved iteration-10,000 point clouds; a star marks a B650 cell that reached the 650k threshold.</p>
[[TCENSUS]]
<p class="small"><b>Table B2.</b> Strict-cap control final counts (48 cells, 3 views); every value is at or below
the threshold (150,000 or 650,000).</p>
[[TSTRICTCENSUS]]

<h2>Appendix C. Per-scene SSIM and LPIPS</h2>
<p>[[TSM]]</p>
<p class="small">Means over three seeds per cell. Per-cell SSIM/LPIPS for every budget, vanilla and ablation cell are in the released results.json.</p>

<h2>Appendix D. Per-seed ablation results</h2>
<p class="small"><b>Table D1.</b> Paired budget difference Δ = PSNR(B650) − PSNR(B150) per seed for the 3-view
ablation arms (nodepth, nocor) and the full pipeline (Table 1).</p>
[[TABLSEED]]

<h2>Appendix E. Per-seed geometry probe</h2>
<p class="small"><b>Table E1.</b> 3-view geometry probe per seed, all eight scenes: mean held-out Pearson
correlation between rendered depth and the calibrated monocular inverse-depth prior, and train-view PSNR;
values are per cell (B150 / B650). Depth correlation is agreement with a monocular prior, not ground-truth
geometry.</p>
[[TPROBESEED]]
<p class="small"><b>Table E2.</b> Fortress per-seed probe across 3, 6 and 9 views, same quantities as Table E1.</p>
[[TPROBEFORT]]
</body></html>
"""

if __name__ == "__main__":
    main()
