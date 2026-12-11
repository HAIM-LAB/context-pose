"""Rerun the pose-free table rows on the new_clips dataset (`new_clips`).

Every row of tab:eavf, tab:video, tab:motion and tab:variants is retrained
with the flags of its original runs, read from their saved reports, on the
`data/new_<name>` manifests: the classes objective (three valence classes and
high arousal) in place of `--objective final`, and the regression objective.
Each seed is a 5-fold cross-validation over the train folder that also scores
the held-out test folder with every fold's checkpoint (`crossval --holdout`).
Seeds run in parallel; finished seeds are skipped.

`--set multilevel` runs the multi-level fusion experiment instead
(`multilevel`, MULTILEVEL_ROWS): the Swin stage maps alone and with each
group of aligned hand-crafted maps, at all stages and at one stage, pooled
by max instead of average, as PCA vectors, and added to annotation + VLM
and annotation + face, under the same protocol and settings as the table rows.
`--set hoghof` runs the HOG-HOF pairs tab:video lacks (HOGHOF_PAIRS).

    uv run python -m asd_contextpose.new_clips_runs --list reports/new_clips_runs.json
    uv run python -m asd_contextpose.new_clips_runs --workers 8
    uv run python -m asd_contextpose.new_clips_runs --set multilevel --workers 4
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from asd_contextpose import (
    curves,
    eclip_stream_tables,
    motion_stream_tables,
    motion_variant_tables,
    video_stream_tables,
)

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = ROOT / "checkpoints"
OUTPUT = CHECKPOINTS / "new"
SEEDS = (1, 2, 3, 4, 5)
THREADS = "2"  # CPU threads per training process, so parallel seeds do not thrash
OBJECTIVES = {"cls": "classes", "reg": "regression"}

# The settings of the table rows (tab:video and later), and their three contexts.
BASE = (
    "--num-joints 11 --joint-features 4 --epochs 60 --patience 10 --lr 3e-4 "
    "--width 64 --dropout 0.3 --head-dropout 0.3 --weight-decay 0.05 --augment"
)
VIDEO = "--model annotation_attention --subject none --inputs pose --residual-by joint_order"  # fmt: skip
AV = "--model text_attention --text-dim 384 --subject none --inputs all --residual-by event_text --text-skip"  # fmt: skip
AF = "--model annotation_attention --subject none --face-dim 768 --face-dropout 0.3 --face-targets both --inputs all --residual-by event_text"  # fmt: skip
ML = "--multilevel 1,2,3,4"
ALL = "--handcrafted hog,hof,diff,filters,sift"
HOGHOF = "--handcrafted hog,hof"
# name -> (data, flags): det manifests for video only and face, vlm for VLM.
MULTILEVEL_ROWS = {
    "ML": ("det", f"{VIDEO} {ML}"),
    "ML_HOGHOF": ("det", f"{VIDEO} {ML} {HOGHOF}"),
    "ML_DIFF": ("det", f"{VIDEO} {ML} --handcrafted diff"),
    "ML_FILTERS": ("det", f"{VIDEO} {ML} --handcrafted filters"),
    "ML_SIFT": ("det", f"{VIDEO} {ML} --handcrafted sift"),
    "ML_ALL": ("det", f"{VIDEO} {ML} {ALL}"),
    **{
        f"ML_HOGHOF_S{k}": ("det", f"{VIDEO} {ML} {HOGHOF} --handcrafted-stages {k}")
        for k in (1, 2, 3, 4)
    },
    "ML_HOGHOF_MAX": ("det", f"{VIDEO} {ML} --handcrafted hoghof_max"),
    "ML_HOGHOF_PCA": ("det", f"{VIDEO} {ML} {HOGHOF} --handcrafted-mode vector"),
    "ML_ALL_PCA": ("det", f"{VIDEO} {ML} {ALL} --handcrafted-mode vector"),
    "AV_ML": ("vlm", f"{AV} {ML}"),
    "AV_ML_ALL": ("vlm", f"{AV} {ML} {ALL}"),
    "AF_ML": ("det", f"{AF} {ML}"),
    "AF_ML_ALL": ("det", f"{AF} {ML} {ALL}"),
}
# The HOG-HOF pairs tab:video lacks: each is its VST row with the stream swapped,
# as H_V is VST_V.
HOGHOF_PAIRS = {"E_H": "E_VST", "H_A": "VST_A", "H_F": "VST_F"}


def table_runs() -> dict[str, str]:
    """Binary run folder -> regression run folder, for every table row."""
    runs = dict(eclip_stream_tables.RUNS.values())
    for module in (video_stream_tables, motion_stream_tables, motion_variant_tables):
        runs.update(row[-1] for row in module.ROWS)
    return runs


def recorded(run: str) -> tuple[str, list[str]]:
    """The data folder and train flags (without --seed) of a run's first seed."""
    seed = CHECKPOINTS / run / "seed1"
    flags = json.loads((seed / "cv_report.json").read_text())["train_args"]
    with (seed / "fold_0" / "train.csv").open(newline="") as handle:
        data = Path(next(csv.DictReader(handle))["path"]).parents[1].name
    at = flags.index("--seed")
    return data, flags[:at] + flags[at + 2 :]


def jobs() -> list[dict]:
    out = []
    for binary, regression in table_runs().items():
        for short, run in (("cls", binary), ("reg", regression)):
            data, flags = recorded(run)
            at = flags.index("--objective")
            flags[at + 1] = OBJECTIVES[short]
            out.append(
                {
                    "name": f"{short}/{binary}",
                    "data": f"data/new_{data}",
                    "flags": flags,
                }
            )
    return out


def multilevel_jobs() -> list[dict]:
    return [
        {
            "name": f"{short}/multilevel/{name}",
            "data": f"data/new_mlf_{data}",
            "flags": f"{BASE} {flags} --objective {objective}".split(),
        }
        for short, objective in OBJECTIVES.items()
        for name, (data, flags) in MULTILEVEL_ROWS.items()
    ]


def hoghof_jobs() -> list[dict]:
    by_name = {job["name"]: job for job in jobs()}
    out = []
    for short in OBJECTIVES:
        for name, source in HOGHOF_PAIRS.items():
            job = by_name[f"{short}/final/video/{source}"]
            flags = [
                "hoghof:274" if flag == "vst:1024" else flag for flag in job["flags"]
            ]
            assert flags != job["flags"], f"{source} has no VST stream"
            out.append({**job, "name": f"{short}/final/video/{name}", "flags": flags})
    return out


def run_seed(job: dict, seed: int) -> str:
    directory = OUTPUT / job["name"]
    out = directory / f"seed{seed}"
    if (out / "cv_report.json").exists():
        return "skip"
    directory.mkdir(parents=True, exist_ok=True)
    data = ROOT / job["data"]
    command = [
        sys.executable, "-m", "asd_contextpose.crossval",
        "--device", "cuda",
        "--output", str(out),
        "--seed", str(seed),
        "--manifests", str(data / "train.csv"),
        "--holdout", str(data / "test.csv"),
        *job["flags"],
    ]  # fmt: skip
    with open(f"{out}.log", "w") as log:
        code = subprocess.call(
            command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={
                **os.environ,
                "PYTHONWARNINGS": "ignore",
                "OMP_NUM_THREADS": THREADS,
                "MKL_NUM_THREADS": THREADS,
            },
        )
    return "ok" if code == 0 else f"FAILED ({code})"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--list", type=Path, help="write the jobs as JSON and stop")
    parser.add_argument("--only", default="", help="substring of the job names")
    parser.add_argument(
        "--set", choices=("tables", "multilevel", "hoghof"), default="tables"
    )
    args = parser.parse_args(argv)
    found = {"tables": jobs, "multilevel": multilevel_jobs, "hoghof": hoghof_jobs}[
        args.set
    ]()
    todo = [job for job in found if args.only in job["name"]]
    if args.list:
        args.list.write_text(json.dumps(todo, indent=1) + "\n")
        print(f"{len(todo)} jobs -> {args.list}")
        return
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {
            pool.submit(run_seed, job, seed): f"{job['name']} seed{seed}"
            for job in todo
            for seed in SEEDS
        }
        for future in as_completed(futures):
            if future.result() != "skip":
                print(f"{futures[future]}: {future.result()}", flush=True)
    for job in todo:  # the curves of all seeds of each row
        curves.plot(OUTPUT / job["name"], title=job["name"])
    print("ALL DONE")


if __name__ == "__main__":
    main()
