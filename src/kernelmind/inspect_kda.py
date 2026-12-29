"""Inspect upstream KDA task metadata without importing its Python code."""

import argparse
import json
from pathlib import Path

from kernelmind.tasks import tomllib


def inspect(path):
    data = tomllib.loads((path / "task.toml").read_text())
    if data.get("schema_version") != 1 or not data.get("name"):
        raise ValueError("expected KDA schema_version=1 and a task name")
    return dict(
        name=data["name"],
        pack=data.get("pack"),
        definition=data.get("definition"),
        languages=data.get("languages", []),
        runtime=data.get("runtime", {}),
        evaluation=data.get("eval", {}),
        workspace=data.get("workspace", {}),
        port_required=[
            "reference and numerical contract",
            "representative inputs",
            "Ascend C implementation",
            "device validation",
        ],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    print(json.dumps(inspect(p.parse_args().directory), indent=2, ensure_ascii=False))
