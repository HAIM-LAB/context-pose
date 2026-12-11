"""Train the table rows on the ASBD_Plus_AAD_10Fold dataset (`tenfold`).

Each seed is one 10-fold cross-validation with the dataset's fixed folds
(`crossval --fold-column fold --test-version original`): run k tests the
original clips of the k-th fold from the end, validates on the fold before it
and trains on the other eight, with every fold's augmented copies in training
and validation. Every fold model also scores the held-out `test` clips. Each
row is trained for the classes objective (three valence classes, high
arousal) and for regression, with 5 seeds run in parallel; finished seeds are
skipped. The row settings are those of the earlier tables (tab:eavf).

    uv run python -m asd_contextpose.tenfold_runs --workers 6
    uv run python -m asd_contextpose.tenfold_runs --only cls/A --workers 5
    uv run python -m asd_contextpose.tenfold_runs --device cpu --workers 12
"""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from asd_contextpose import curves

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "tenfold"
OUTPUT = ROOT / "checkpoints" / "tenfold"
SEEDS = (1, 2, 3, 4, 5)
THREADS = "2"  # CPU threads per training process, so parallel seeds do not thrash
OBJECTIVES = {"cls": "classes", "reg": "regression"}

BASE = (
    "--num-joints 11 --joint-features 4 --epochs 60 --patience 10 --lr 3e-4 "
    "--width 64 --dropout 0.3 --head-dropout 0.3 --weight-decay 0.05 --augment"
)
ANNOTATION = "--model annotation_attention"  # the context indicators condition
VLM = "--model text_attention --text-dim 384"  # the VLM embedding conditions
FACE = "--face-dim 768 --face-dropout 0.3 --face-targets both"
# Row -> flags. Annotation enters as the conditioning vector (A) or, next to
# the VLM, as the per-event-text offset; `--residual-by joint_order` is the
# constant training-median offset (the manifests have no such column).
ROWS = {
    "A": f"{ANNOTATION} --inputs text --residual-by event_text",
    "V": f"{VLM} --inputs text --residual-by joint_order",
    "F": f"{ANNOTATION} {FACE} --inputs face --residual-by joint_order",
    "AV": f"{VLM} --inputs text --residual-by event_text",
    "AF": f"{ANNOTATION} {FACE} --inputs face --residual-by event_text",
    "VF": f"{VLM} --inputs text {FACE} --residual-by joint_order",
    "AVF": f"{VLM} --inputs text {FACE} --residual-by event_text",
}


def jobs() -> list[dict]:
    return [
        {
            "name": f"{short}/{name}",
            "flags": f"{BASE} {flags} --objective {objective}".split(),
        }
        for short, objective in OBJECTIVES.items()
        for name, flags in ROWS.items()
    ]


def run_seed(job: dict, seed: int, device: str = "cuda") -> str:
    directory = OUTPUT / job["name"]
    out = directory / f"seed{seed}"
    if (out / "cv_report.json").exists():
        return "skip"
    directory.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-m", "asd_contextpose.crossval",
        "--device", device,
        "--output", str(out),
        "--seed", str(seed),
        "--manifests", str(DATA / "pool.csv"),
        "--holdout", str(DATA / "test.csv"),
        "--fold-column", "fold",
        "--test-version", "original",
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
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--only", default="", help="substring of the job names")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--device", default="cuda", help="cpu when the GPU is busy")
    args = parser.parse_args(argv)
    todo = [job for job in jobs() if args.only in job["name"]]
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {
            pool.submit(run_seed, job, seed, args.device): f"{job['name']} seed{seed}"
            for job in todo
            for seed in args.seeds
        }
        for future in as_completed(futures):
            if future.result() != "skip":
                print(f"{futures[future]}: {future.result()}", flush=True)
    for job in todo:  # the curves of all seeds of each row
        curves.plot(OUTPUT / job["name"], title=job["name"])
    print("ALL DONE")


if __name__ == "__main__":
    main()
