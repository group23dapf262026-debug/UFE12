"""Regression checks for the public runner and aggregate verification."""
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_tabular as runner
import verify_results as audit


def test_repo_hashes_and_aggregates():
    runner.verify_source()
    audit.verify(audit.RESULTS)


def test_tampered_copy_fails_before_launch(tmp_path):
    scratch = tmp_path / "source"
    shutil.copytree(runner.SOURCE, scratch)
    (scratch / "ufe/features.py").write_text("# different", encoding="utf-8")
    with pytest.raises(ValueError, match="features.py"):
        runner.verify_source(scratch)


def test_env_check_never_runs_training(monkeypatch):
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: calls.append((a, kw)))
    runner.main(["--check-env"])
    assert len(calls) == 1
    assert "preflight()" in " ".join(calls[0][0][0])
    assert calls[0][1]["check"]


def test_separate_directories_even_when_repeated(tmp_path, monkeypatch):
    graph = tmp_path / "input with spaces" / "data.pt"
    graph.parent.mkdir()
    graph.touch()
    calls = []

    def fake_fit(command, **kw):
        assert kw["check"]
        script, data, output, model = command[-4:]
        assert Path(script).name == "run_study.py" and Path(data) == graph
        runner.verify_source(Path(script).parent)
        folder = Path(output)
        assert folder == Path(script).parent.parent
        (folder / "results").mkdir(exist_ok=False)
        calls.append((model, folder))

    monkeypatch.setattr(subprocess, "run", fake_fit)
    args = ["--graph", str(graph), "--output", str(tmp_path / "private")]
    runner.main(args)
    runner.main(args + ["--model", "lr"])
    assert [m for m, _ in calls] == [*runner.MODELS, "lr"]
    assert len(set(d for _, d in calls)) == 4


def test_refuse_private_output_in_checkout(tmp_path):
    graph = tmp_path / "data.pt"
    graph.touch()
    with pytest.raises(SystemExit):
        runner.main(["--graph", str(graph), "--output", str(HERE / "private")])


@pytest.mark.parametrize("name,column", [
    ("sensitivity_per_split.csv", "macro_f1"),
    ("holm6_sensitivity.csv", "p_holm6"),
    ("tabular/rf/contrasts_summary.csv", "ci_low"),
])
def test_corrupt_aggregate_fails(tmp_path, name, column):
    private = tmp_path / "results"
    shutil.copytree(audit.RESULTS, private)
    path = private / name
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    rows[0][column] = "0.333333"
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError):
        audit.verify(private)


def test_clean_gnn_notebooks():
    notebooks = sorted((HERE / "gnn").glob("*.ipynb"))
    assert len(notebooks) == 3
    for file in notebooks:
        notebook = json.loads(file.read_text(encoding="utf-8"))
        assert set(notebook["metadata"]) <= {"kernelspec", "language_info"}
        for cell in notebook["cells"]:
            assert not cell.get("outputs")
            assert cell.get("execution_count") is None
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), file.name, "exec")


def test_missing_input_shows_usage():
    with pytest.raises(SystemExit):
        runner.main([])


def test_extra_file_in_snapshot_changes_inventory(tmp_path):
    source = tmp_path / "source"
    shutil.copytree(runner.SOURCE, source)
    (source / "unexpected.py").touch()
    with pytest.raises(ValueError, match="inventory"):
        runner.verify_source(source)


def test_hash_links_for_aggregates():
    import hashlib

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    tables = audit.RESULTS / "tabular"
    for name in audit.TABULAR:
        folder = tables / name
        summary = json.loads((folder / "run_summary.json").read_text(encoding="utf-8"))
        protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
        assert protocol["code_sha256"] == sha(tables / "code_hashes.json")
        for filename in ("protocol.json", "variant_summary.csv", "contrasts_summary.csv",
                         "per_split_metrics.csv"):
            assert summary[Path(filename).stem + "_sha256"] == sha(folder / filename)

    for name in audit.GRAPH:
        folder = audit.RESULTS / "gnn" / name
        summary = json.loads((folder / "final_summary.json").read_text(encoding="utf-8"))
        assert summary["protocol_sha256"] == sha(folder / "protocol.json")
        notebook = HERE / "gnn" / f"sensitivity_exclude_dup_{name}.ipynb"
        assert summary["code_sha256"] in notebook.read_text(encoding="utf-8")
