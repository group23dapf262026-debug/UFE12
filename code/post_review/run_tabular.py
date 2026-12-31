"""Launch the unmodified Kaggle source in a fresh, private directory per model."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "code/post_review/tabular/source"
HASHES = ROOT / "results/post_review/tabular/code_hashes.json"
MODELS = ("lr", "lightgbm", "rf")


def verify_source(folder=SOURCE):
    """Check exactly the files recorded by the original per-model archives."""
    expected = json.loads(HASHES.read_text(encoding="utf-8"))
    files = {p.relative_to(folder).as_posix(): p for p in folder.rglob("*")
             if p.is_file() and p.suffix in {".py", ".txt", ".json"}}
    if len(expected) != 12 or expected.keys() != files.keys():
        raise ValueError(f"Source inventory differs: {sorted(expected.keys() ^ files.keys())}")
    for name, file in files.items():
        if hashlib.sha256(file.read_bytes()).hexdigest() != expected[name]:
            raise ValueError(f"Unexpected content in {name}")
    return files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-env", action="store_true", help="Check pins and imports only")
    parser.add_argument("--graph", type=Path, help="Path to HEIG-Phish processed/data.pt")
    parser.add_argument("--output", type=Path, help="Private output folder outside the checkout")
    parser.add_argument("--model", choices=("all", *MODELS), default="all")
    args = parser.parse_args(argv)
    files = verify_source()
    python = [sys.executable, "-B"]
    if args.check_env:
        probe = (
            "from run_study import preflight\npreflight()\n"
            "from ufe.prepare import prepare\nfrom ufe.fit import run_model\n"
            "from ufe.analysis import summarize"
        )
        subprocess.run([*python, "-c", probe], cwd=SOURCE, check=True)
        return

    if args.graph is None or not args.graph.is_file() or args.output is None:
        parser.error("Supply an existing --graph and a private --output directory.")
    graph, output = args.graph.resolve(), args.output.resolve()
    if output.is_relative_to(ROOT):
        parser.error("Use a private output directory outside the repository.")
    output.mkdir(parents=True, exist_ok=True)
    models = MODELS if args.model == "all" else (args.model,)
    for model in models:
        # run_study.py creates ../results relative to its own file, once per job.
        job = Path(tempfile.mkdtemp(prefix=f"ufe197_{model}_", dir=output))
        source = job / "source"
        for name, original in files.items():
            target = source / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
        verify_source(source)
        print(f"Private outputs for {model} in {job}", flush=True)
        subprocess.run(
            [*python, str(source / "run_study.py"), str(graph), str(job), model],
            cwd=job, check=True,
        )


if __name__ == "__main__":
    main()
