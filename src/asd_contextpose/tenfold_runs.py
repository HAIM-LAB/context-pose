"""Train the table rows on the ASBD_Plus_AAD_10Fold dataset (`tenfold`).

Each seed is one 10-fold cross-validation with the dataset's fixed folds
(`crossval --fold-column fold --test-version original`): run k tests the
original clips of the k-th fold from the end, validates on the fold before it
and trains on the other eight, with every fold's augmented copies in training
and validation. Every fold model also scores the held-out `test` clips. Each
row is trained for the classes objective (three valence classes, high
arousal) and for regression, with 5 seeds run in parallel; finished seeds are
skipped. The row settings are those of the earlier tables (tab:eavf).

`--set streams` runs the second stage on the `tenfold --streams` samples:
EmotionCLIP, Video Swin (VST), HOG-HOF, the motion descriptor and the
multi-level Swin + hand-crafted maps, each alone, added to annotation + VLM
and to annotation + face, and all of them together (STREAM_ROWS). The
multi-level rows hold about 20 GB of maps per process, so run them alone
(`--only ML --workers 1`).

`--set full` reruns every row of the new_clips report except the motion
variants (`new_clips_tables.sections`) with the flags recorded in its
new_clips runs, on the stream samples, into `checkpoints/tenfold/*/full/`.

    uv run python -m asd_contextpose.tenfold_runs --workers 6
    uv run python -m asd_contextpose.tenfold_runs --only cls/A --workers 5
    uv run python -m asd_contextpose.tenfold_runs --device cpu --workers 12
    uv run python -m asd_contextpose.tenfold_runs --set streams --device cpu
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from asd_contextpose import curves

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "tenfold"
STREAM_DATA = ROOT / "data" / "tenfold_streams"  # `tenfold --streams`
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
# Second stage. Each new input, as in the earlier video and multi-level tables:
# EmotionCLIP is the subject input; the others are streams the query attends.
NEW = {
    "E": "--subject eclip --eclip-dim 512",
    "S": "--subject none --stream vst:1024",
    "H": "--subject none --stream hoghof:274",
    "M": "--subject none --stream motion:53",
    "ML": "--subject none --multilevel 1,2,3,4 --handcrafted hog,hof,diff,filters,sift",
}
ALONE = f"{ANNOTATION} --inputs pose --residual-by joint_order"
WITH_AV = f"{VLM} --inputs all --residual-by event_text"
WITH_AF = f"{ANNOTATION} {FACE} --inputs all --residual-by event_text"
EVERY = (
    f"{VLM} {FACE} --inputs all --residual-by event_text --subject eclip "
    "--eclip-dim 512 --stream vst:1024 --stream hoghof:274 --stream motion:53 "
    "--multilevel 1,2,3,4 --handcrafted hog,hof,diff,filters,sift"
)
STREAM_ROWS = {
    **{k: f"{ALONE} {v}" for k, v in NEW.items()},
    **{f"{k}_AV": f"{WITH_AV} {v}" for k, v in NEW.items()},
    **{f"{k}_AF": f"{WITH_AF} {v}" for k, v in NEW.items()},
    "ALL_ML": EVERY,
}


NEW_RUNS = ROOT / "checkpoints" / "new"  # the new_clips runs (`new_clips_runs`)
VST, HOGHOF = ["--stream", "vst:1024"], ["--stream", "hoghof:274"]
MOTION, GUIDED = ["--stream", "motion:53"], ["--stream", "vst_motion:1024"]
STAGES = ["--multilevel", "1,2,3,4"]
CRAFTED = [*STAGES, "--handcrafted", "hog,hof,diff,filters,sift"]
# Rows the new_clips runs lack, so every stream meets every context: run ->
# (template run, its stream flags, the replacement). The HOG-HOF twins of VST
# rows (as `new_clips_runs`), the motion and motion-guided VST rows added to
# one stream, and the Swin stage maps added to one stream.
DERIVED = {
    "final/video/E_H": ("final/video/E_VST", VST, HOGHOF),
    "final/video/H_A": ("final/video/VST_A", VST, HOGHOF),
    "final/video/H_F": ("final/video/VST_F", VST, HOGHOF),
    "final/video/H_AVF": ("final/video/VST_AVF", VST, HOGHOF),
    "motion/fin/E_SM": ("motion/fin/E_M", MOTION, GUIDED),
    "motion/fin/E_SM_AF": ("motion/fin/E_M_AF", MOTION, GUIDED),
    "motion/fin/SM_AVF": ("motion/fin/M_AVF", MOTION, GUIDED),
    **{
        f"motion/fin/{new}_{c}": (f"final/video/VST_{c}", VST, stream)
        for new, stream in (("M", MOTION), ("SM", GUIDED))
        for c in "AFV"
    },
    **{
        f"multilevel/{c}_{new}": (template, VST, maps)
        for new, maps in (("ML", STAGES), ("ML_ALL", CRAFTED))
        for c, template in (("E", "final/video/E_VST"), ("A", "final/video/VST_A"),
                            ("F", "final/video/VST_F"), ("V", "final/video/VST_V"))
    },
}  # fmt: skip


def full_runs() -> list[str]:
    """Run folders of the new_clips report's rows, without the motion variants,
    and the DERIVED rows."""
    from asd_contextpose import new_clips_tables

    runs = {}
    for key, _, rows in new_clips_tables.sections():
        if key != "variants":
            runs.update(dict.fromkeys(run for _, _, run in rows))
    return list({**runs, **dict.fromkeys(DERIVED)})


def recorded(short: str, run: str) -> list[str]:
    """Train flags (without the seed) of a new_clips run or a DERIVED row."""
    source, old, new = DERIVED.get(run, (run, None, None))
    report = NEW_RUNS / short / source / "seed1" / "cv_report.json"
    flags = json.loads(report.read_text())["train_args"]
    at = flags.index("--seed")
    flags = flags[:at] + flags[at + 2 :]
    if old:
        at = next(i for i in range(len(flags)) if flags[i : i + len(old)] == old)
        flags = flags[:at] + new + flags[at + len(old) :]
    return flags


def options(flags: list[str]) -> frozenset:
    """A flag list as a set of (option, value), without `--loss` for classes."""
    pairs, i = [], 0
    while i < len(flags):
        value = flags[i + 1] if i + 1 < len(flags) and not flags[i + 1].startswith("--") else None  # fmt: skip
        pairs.append((flags[i], value))
        i += 1 if value is None else 2
    if ("--objective", "classes") in pairs:  # `--loss` only shapes regression
        pairs = [p for p in pairs if p[0] != "--loss"]
    return frozenset(pairs)


def full_folders() -> dict[str, str]:
    """new_clips run -> its 10-fold run folder (under cls/ and reg/).

    A row whose flags equal, for both objectives, those of a core or stream row
    reuses that row's folder; the others get `full/<run>`.
    """
    core = jobs() + jobs(STREAM_ROWS, STREAM_DATA, "streams/")
    have = {options(job["flags"]): job["name"] for job in core}
    out = {}
    for run in full_runs():
        found = {have.get(options(recorded(s, run)), "").partition("/")[2] for s in OBJECTIVES}  # fmt: skip
        out[run] = found.pop() if len(found) == 1 and "" not in found else f"full/{run}"
    return out


def full_jobs() -> list[dict]:
    """Every row of the new_clips report with its recorded flags (`--set full`)."""
    return [
        {
            "name": f"{short}/{folder}",
            "data": STREAM_DATA,
            "flags": recorded(short, run),
        }  # fmt: skip
        for short in OBJECTIVES
        for run, folder in full_folders().items()
    ]


def jobs(rows: dict = ROWS, data: Path = DATA, prefix: str = "") -> list[dict]:
    return [
        {
            "name": f"{short}/{prefix}{name}",
            "data": data,
            "flags": f"{BASE} {flags} --objective {objective}".split(),
        }
        for short, objective in OBJECTIVES.items()
        for name, flags in rows.items()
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
        "--manifests", str(job["data"] / "pool.csv"),
        "--holdout", str(job["data"] / "test.csv"),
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
    parser.add_argument("--skip", help="leave out jobs whose name contains this")
    parser.add_argument(
        "--gpu-memory-gb", type=float, help="cap each process's GPU memory"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--device", default="cuda", help="cpu when the GPU is busy")
    parser.add_argument("--set", choices=("avf", "streams", "full"), default="avf")
    args = parser.parse_args(argv)
    found = {
        "avf": jobs,
        "streams": lambda: jobs(STREAM_ROWS, STREAM_DATA, "streams/"),
        "full": full_jobs,
    }[args.set]()
    todo = [
        {**job, "flags": [*job["flags"], "--gpu-memory-gb", str(args.gpu_memory_gb)]}
        if args.gpu_memory_gb
        else job
        for job in found
        if args.only in job["name"] and not (args.skip and args.skip in job["name"])
    ]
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
