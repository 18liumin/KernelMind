"""Stage an Ascend C workspace using the patched KDA task loader."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from kernelmind.backends.ascend.codegen import generate
from kernelmind.judge.checks import contract
from kernelmind.tasks import REGISTRY


def export(name, root):
    from kda.tasks import Task

    spec = REGISTRY[name]
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "task.toml").write_text(f'''schema_version = 1
name = "{name}"
pack = "kernelmind_fp32"
languages = ["ascendc"]
gpu_count = 1

[runtime]
default = "kernelmind-ascend:local"

[eval]
runner = "script"
entry = "eval.py"
timeout_s = 900

[size_policy]
axis = "rows"
large_min = 256

[workspace]
baseline = "baseline.py"
judge_only = ["eval.py"]
''')
    (folder / "TASK.md").write_text(
        "# " + name + " · {language.title}\n\n{language.authoring_scope}\n\n"
        "{language.language_rule}\n\nSee contract.json for shapes and tolerances.\n\n"
        + spec.formula.replace("{", "{{").replace("}", "}}")
        + "\n"
    )
    (folder / "contract.json").write_text(json.dumps(contract(name), indent=2) + "\n")
    (folder / "baseline.cpp").write_text(generate(name, spec.baseline))
    (folder / "baseline.py").write_text(
        "from kernelmind.backends.ascend.codegen import generate\n"
        f"def source():\n    return generate({name!r}, {spec.baseline!r})\n"
    )
    (folder / "eval.py").write_text(
        f"from kernelmind.bridge.cell import evaluate\nraise SystemExit(evaluate({name!r}))\n"
    )
    return Task.load(folder.resolve(), language="ascendc")


def evaluate(name):
    from kernelmind.workflows.submit import main as submit

    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--backend", choices=["ascend", "cpu"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    return submit(
        [name, args.candidate, "--backend", args.backend, "--output", args.output]
        + (["--confirm"] if args.confirm else [])
    )


def stage(name, root):
    root.mkdir(parents=True, exist_ok=False)
    task = export(name, root / "tasks")
    task.setup(root)
    repo = root / "repo"
    # Drop CUDA tooling from this newly generated workspace.
    for item in ("pyproject.toml", "uv.lock"):
        (repo / item).unlink()
    shutil.rmtree(repo / "scripts")
    shutil.copyfile(task.task_dir / "baseline.cpp", repo / "solution/kernel.cpp")
    (repo / "AGENTS.md").write_text(
        (root / "TASK.md")
        .read_text()
        .replace("See contract.json", "See dataset/task/contract.json")
        + "\nUse the host KernelMind controller for evaluation. CPU results are simulation only.\n"
    )

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True)

    git("add", "-A")
    git("add", "-f", "solution/kernel.cpp")
    git("commit", "-qm", "Prepare Ascend C solution and instructions")
    (root / "repo_base_sha").write_text(git("rev-parse", "HEAD"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=REGISTRY)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        from kda.tasks import VALID_LANGUAGES
    except ImportError:
        parser.error("Full KDA checkout required. See docs/BRIDGE.md")
    if "ascendc" not in VALID_LANGUAGES:
        parser.error("Apply tools/ascendc.patch first. See docs/BRIDGE.md")
    stage(args.task, args.directory.resolve())
    print(args.directory.resolve() / "repo/solution/kernel.cpp")
