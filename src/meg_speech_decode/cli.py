"""Command-line entry points for the MEG speech study."""

from __future__ import annotations

import argparse
from importlib.resources import files
import json
import os
from pathlib import Path
import subprocess
import sys

from .study import workspace as layout


def local_metrics() -> dict:
    resource = files("meg_speech_decode.study").joinpath("metrics.json")
    return json.loads(resource.read_text(encoding="utf-8"))


def show_results(args) -> int:
    data = local_metrics()
    if args.format == "json":
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return 0

    context = data["phoneme_context"]
    print(f"Phoneme context  ·  {context['phonemes']:,} phonemes, {context['listeners']} listeners")
    for name, row in context["four_recordings"].items():
        effect = row["adjusted"]
        low, high = effect["interval95"]
        print(f"  {name:18} {effect['mean']:+.5f} pp  [95% CI {low:.5f}, {high:.5f}]")

    retrieval = data["fixed_bank_retrieval"]
    print(f"\nFixed-bank retrieval  ·  {retrieval['queries_per_listener']:,} queries per listener")
    for seconds, row in retrieval["by_span_seconds"].items():
        print(f"  {seconds:>4} s  word Top-1 {row['words']['top1']['mean']:6.2f}%"
              f"  exact clip Top-1 {row['clips']['top1']['mean']:6.2f}%")
    shifted = retrieval["displaced_30s"]["top1"]["mean"]
    print(f"    30 s  word Top-1 {shifted:6.2f}% when only the neighbouring MEG was displaced")

    transfer = data["listener_calibration"]
    old, new = transfer["unadapted"], transfer["synchronized"]
    print(f"\nNew listeners  ·  {transfer['listeners']} held out, 60 s of calibration on another recording")
    print(f"  9 s word Top-1: {old['top1']['mean']:.2f}% → {new['top1']['mean']:.2f}%")
    print(f"  9 s word Top-10: {old['top10']['mean']:.2f}% → {new['top10']['mean']:.2f}%")
    return 0


def report_workspace(args, analysis: str) -> bool:
    missing = layout.missing_inputs(args.workspace, analysis, args.model, args.stories, args.whole_word_control)
    if not missing:
        print(f"{analysis}: required files found in {args.workspace}", flush=True)
        return True
    print(f"{analysis}: missing inputs under {args.workspace}", file=sys.stderr)
    for entry in missing:
        print(f"  {entry}", file=sys.stderr)
    return False


def check(args) -> int:
    analyses = layout.ANALYSES if args.analysis == "all" else (args.analysis,)
    ready = [report_workspace(args, name) for name in analyses]
    return 0 if all(ready) else 2


def choose_device(name: str) -> str:
    try:
        import torch
    except ImportError as error:
        raise ValueError("Install the analysis extra with pip install '.[analysis]'.") from error
    available = {"cpu": True, "mps": torch.backends.mps.is_available(), "cuda": torch.cuda.is_available()}
    if name == "auto":
        return next(key for key in ("mps", "cuda", "cpu") if available[key])
    if not available[name]:
        raise ValueError(f"{name} is unavailable in this PyTorch environment.")
    return name


class Worker:
    def __init__(self, workspace: Path, device: str):
        self.workspace = workspace
        self.device = device
        self.environment = {
            **os.environ,
            "MEG_STUDY_WORKSPACE": str(workspace),
            "MEG_STUDY_DEVICE": device,
            "MPLBACKEND": "Agg",
        }

    def run(self, module: str, *arguments: str) -> None:
        entry = Path(__file__).parent / "study" / "workflows" / f"{module}.py"
        print(f"Running {module} on {self.device}", flush=True)
        subprocess.run(
            [sys.executable, "-B", str(entry), *arguments],
            env=self.environment,
            cwd=self.workspace,
            check=True,
        )


def run_encoding(args, worker: Worker) -> None:
    work = args.workspace
    for model in layout.models_needed(args.model):
        reference_only = args.model == "8b" and model == "4b"
        if layout.reference_ready(work, model) and reference_only:
            continue
        key = layout.MODELS[model]
        scoring = (
            "--scale", "--model", key, "--device", worker.device,
            "--batch", str(args.batch), "--context-batch", str(args.context_batch),
        )
        fitting = ("--scale", "--model", key)
        if not layout.phoneme_scores_ready(work, model):
            worker.run("context_complete_words", *scoring)
        worker.run("context_complete_encoding", *fitting)
        if args.whole_word_control and not reference_only:
            if not layout.word_scores_ready(work, model):
                worker.run("context_complete_words", *scoring, "--whole-word-control")
            worker.run("context_complete_encoding", *fitting, "--whole-word-control")
    print(f"Results: {work / layout.CONTEXT}")


def run_analysis(args) -> int:
    if not report_workspace(args, args.command):
        return 2
    if os.name != "posix":
        print("The analysis workers require a POSIX system. Use Linux, macOS, or WSL.", file=sys.stderr)
        return 2
    import fcntl

    try:
        worker = Worker(args.workspace, choose_device(args.device))
        with (args.workspace / f".meg-decode-{args.command}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.command == "encoding":
                run_encoding(args, worker)
                return 0
            dest = args.workspace / "runs" / args.command
            module = {"retrieval": "meg_long_context_retrieval", "transfer": "meg_portable_transfer"}[args.command]
            worker.run(module, "--held", *args.stories, "--output", str(dest))
            if args.command == "transfer":
                worker.run("article_calibration_controls", "--held", *args.stories, "--prior", str(dest),
                           "--output", str(dest / "controls"))
            print(f"Results: {dest}")
            return 0
    except BlockingIOError:
        print(f"Another {args.command} run is using this workspace.", file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as error:
        print(f"{args.command} stopped with exit code {error.returncode}.", file=sys.stderr)
        return error.returncode if error.returncode > 0 else 128 - error.returncode
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 2


def path_option(parser) -> None:
    parser.add_argument("--workspace", type=lambda p: Path(p).expanduser().resolve(),
                        default=os.environ.get("MEG_STUDY_WORKSPACE", "study-workspace"),
                        help="Path to the prepared study workspace")


def encoding_options(parser) -> None:
    parser.add_argument("--model", choices=("4b", "8b", "both"), default="both",
                        help="Qwen3 Base checkpoint (default: both)")
    parser.add_argument("--whole-word-control", action="store_true",
                        help="Also fit the control for the predictability of the spoken word")


def story_option(parser) -> None:
    parser.add_argument("--stories", nargs="+", choices=layout.PRIMARY, default=layout.PRIMARY,
                        help="Held-out recordings (default: all three primary recordings)")


def positive_integer(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="meg-decode", description="Analyse linguistic context and retrieve candidate audio from MEG."
    )
    commands = parser.add_subparsers(required=True, dest="command")
    results = commands.add_parser("results", help="Show the study's aggregate results")
    results.add_argument("--format", choices=("text", "json"), default="text")
    results.set_defaults(handler=show_results)

    inspect = commands.add_parser("check", help="Check the inputs for a prepared workspace")
    inspect.add_argument("analysis", choices=(*layout.ANALYSES, "all"))
    path_option(inspect)
    encoding_options(inspect)
    story_option(inspect)
    inspect.set_defaults(handler=check)

    for analysis, help_text in (
        ("encoding", "Fit phoneme-level temporal response models"),
        ("retrieval", "Rank word forms and exact clips in a fixed audio bank"),
        ("transfer", "Measure adaptation to held-out listeners"),
    ):
        command = commands.add_parser(analysis, help=help_text)
        command.set_defaults(handler=run_analysis, model="both", stories=layout.PRIMARY, whole_word_control=False)
        path_option(command)
        command.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
        if analysis == "encoding":
            encoding_options(command)
            command.add_argument("--batch", type=positive_integer, default=96, help="Word candidate batch size")
            command.add_argument("--context-batch", type=positive_integer, default=16)
        else:
            story_option(command)

    args = parser.parse_args(argv)
    return args.handler(args)
