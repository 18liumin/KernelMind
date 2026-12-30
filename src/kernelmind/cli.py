"""One CLI for task discovery, execution, and experiment management."""

import argparse
import json
import sys
from importlib import import_module

COMMANDS = {
    "knowledge": ("knowledge", "Preview matching public knowledge cards"),
    "sandbox": ("workflows.sandbox", "Check proposal correctness in a local CPU container"),
    "propose": ("workflows.propose", "Save an unexecuted Ascend C proposal for review"),
    "loop": ("workflows.loop", "Explore schedules in fresh KDA workspaces"),
    "stage-kda": ("bridge.cell", "Prepare an Ascend C workspace with KDA"),
    "npu-run": ("bridge.runner", "Lease one device and execute a trusted command"),
    "submit": ("workflows.submit", "Evaluate trusted kernel.cpp against a baseline"),
    "inspect-kda": ("inspect_kda", "Read an upstream task.toml without running task code"),
    "doctor": ("backends.doctor", "Check CPU or Ascend prerequisites"),
    "generate": ("workflows.generate", "Generate and verify one program"),
    "run": ("workflows.search", "Search schedules and verify results"),
    "check": ("workflows.check", "Replay all task baselines"),
    "dashboard": ("dashboard", "Rebuild the offline experiment report"),
    "skills": ("evolution.skills", "Validate transfers across tasks"),
    "meta": ("evolution.meta", "Compare or roll back search policies"),
}


def task_command(args):
    from kernelmind.agents.plans import validate
    from kernelmind.judge.checks import contract
    from kernelmind.tasks import REGISTRY

    p = argparse.ArgumentParser(prog="kernelmind tasks")
    p.add_argument("action", choices=("list", "show"))
    p.add_argument("name", nargs="?", choices=list(REGISTRY))
    a = p.parse_args(args)
    if a.action == "show" and not a.name:
        p.error("provide a task name")
    for name, t in REGISTRY.items():
        if a.action == "list" or name == a.name:
            validate(name, t.baseline)
            print(
                f"{name:16} {t.formula}"
                if a.action == "list"
                else json.dumps(dict(contract(name), baseline=t.baseline), indent=2)
            )


def main():
    p = argparse.ArgumentParser(prog="kernelmind", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("tasks", add_help=False, help="List tasks or show their executable contract")
    for name, (_, desc) in COMMANDS.items():
        sub.add_parser(name, add_help=False, help=desc)
    a = p.parse_args(sys.argv[1:2])
    if a.command == "tasks":
        return task_command(sys.argv[2:])
    sys.argv[:2] = ["kernelmind " + a.command]
    return import_module("kernelmind." + COMMANDS[a.command][0]).main()
