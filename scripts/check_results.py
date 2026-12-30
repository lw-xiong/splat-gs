#!/usr/bin/env python3
"""Verify that results/, the ledgers, README.md and paper/ agree on the headline numbers.

Run locally or in CI:  python3 scripts/check_results.py
Standard library only; no data, GPU or venv needed.
"""
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENES = ["room", "fern", "fortress", "leaves", "horns", "orchids", "trex", "flower"]
CAPS = {"B150": "auto", "B650": "650000"}
# Paper revision 5 (21 December 2026): scene means from results/results.json.
HEADLINE = {3: ("17.66", "18.14"), 6: ("20.03", "21.38"), 9: ("20.39", "22.89")}
FORTRESS = {3: -2.42, 6: -1.35, 9: 0.65}
STRICT = {"b150": -0.16, "b650": -0.01}
PAPER_TITLE = "A Paired Study of Densification Thresholds in Sparse-View 3D Gaussian Splatting"
LEDGERS = {"campaign.jsonl": 144, "strict.jsonl": 48, "vanilla.jsonl": 66,
           "vanilla_exp.jsonl": 66, "ablation.jsonl": 96, "geom_probe.jsonl": 144}


def fail(msg):
    sys.exit("FAIL: " + msg)


def load_jsonl(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def latest_ok(rows):
    latest = {}
    for row in rows:
        if "tag" in row:
            latest[row["tag"]] = row
    return [row for row in latest.values() if row.get("status") == "ok"]


def check_results(results):
    cells = results["cells"]
    if len(cells) != 144:
        fail(f"results.json holds {len(cells)} cells, expected 144")
    by_arm = {}
    for cell in cells:
        key = (cell["views"], cell["scene"], cell["cap"], cell["seed"])
        if key in by_arm:
            fail(f"duplicate cell key {key}")
        by_arm[key] = cell
    for views in HEADLINE:
        for cap in CAPS.values():
            for scene in SCENES:
                for seed in (1, 2, 3):
                    if (views, scene, cap, seed) not in by_arm:
                        fail(f"missing cell {views}v {scene} cap={cap} seed={seed}")

    for views, expected in HEADLINE.items():
        means = {}
        for name, cap in CAPS.items():
            per_scene = [sum(c["psnr"] for c in cells
                             if c["views"] == views and c["scene"] == scene and c["cap"] == cap) / 3
                         for scene in SCENES]
            means[name] = sum(per_scene) / len(per_scene)
        got = (f"{means['B150']:.2f}", f"{means['B650']:.2f}")
        if got != expected:
            fail(f"{views}v headline means {got} != paper {expected}")
        for scene in SCENES:
            delta = results["deltas"][str(views)][scene]["mean"]
            if scene == "fortress" and round(delta, 2) != FORTRESS[views]:
                fail(f"fortress {views}v delta {delta:.2f} != {FORTRESS[views]}")

    for arm, expected in STRICT.items():
        mean = results["strict"]["mean"][arm]
        if mean["n"] != 24 or round(mean["delta"], 2) != expected:
            fail(f"strict {arm}: n={mean['n']} delta={mean['delta']:.2f}, expected 24 / {expected}")


def check_csv(results):
    with open(os.path.join(ROOT, "results", "cells.csv")) as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) != 144:
        fail(f"cells.csv has {len(rows)} rows, expected 144")
    tags = {row["tag"] for row in rows}
    if tags != {cell["tag"] for cell in results["cells"]}:
        fail("cells.csv tags do not match results.json cells")


def check_ledgers():
    exp = os.path.join(ROOT, "experiment")
    for name, expected in LEDGERS.items():
        rows = load_jsonl(os.path.join(exp, name))
        if name == "geom_probe.jsonl":
            count = len({row["run"] for row in rows})
        else:
            count = len(latest_ok(rows))
        if count != expected:
            fail(f"{name}: {count} latest-ok entries, expected {expected}")


def check_paper_and_readme():
    with open(os.path.join(ROOT, "README.md")) as fh:
        readme = fh.read()
    for views, pair in HEADLINE.items():
        for number in pair:
            if number not in readme:
                fail(f"README.md does not show {views}v headline number {number}")
    html_path = os.path.join(ROOT, "paper", "paper.html")
    with open(html_path) as fh:
        html = fh.read()
    if PAPER_TITLE not in html or "27 December 2026" not in html:
        fail("paper/paper.html is not the revision 5 manuscript")
    pdf_path = os.path.join(ROOT, "paper", "paper.pdf")
    with open(pdf_path, "rb") as fh:
        if fh.read(5) != b"%PDF-":
            fail("paper/paper.pdf is not a PDF")
    if os.path.getsize(pdf_path) < 1_000_000:
        fail("paper/paper.pdf is unexpectedly small")


def main():
    with open(os.path.join(ROOT, "results", "results.json")) as fh:
        results = json.load(fh)
    check_results(results)
    check_csv(results)
    check_ledgers()
    check_paper_and_readme()
    print("ok: 144 cells, 3/6/9-view means, fortress, strict cap, ledgers, paper, README all agree")


if __name__ == "__main__":
    main()
