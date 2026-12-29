"""Check an unreviewed proposal on CPU only. No timing or host fallback."""

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np

from kernelmind.backends.container import InfrastructureError, Rejected, isolated
from kernelmind.judge import checks
from kernelmind.judge.verify import cases
from kernelmind.tasks import REGISTRY
from kernelmind.workflows.propose import digest, read


async def verify(worker, name, x, y):
    output = await worker.run(x, y)
    if len(output) != x.nbytes or not checks.matches(
        name, np.frombuffer(output, dtype="f").reshape(x.shape), x, y
    ):
        raise Rejected("incorrect output")


async def judge(name, code, image):
    stage = "build"
    result = dict(task=name, sha256=digest(code), image=image, backend="cpu", passed=False)
    async with isolated(code, image) as worker:
        try:
            await worker.compile()
            stage = "verify"
            for x, y in cases(42):
                await verify(worker, name, x, y)
            stage = "private"
            for x, y in checks.private_cases():
                await verify(worker, name, x, y)
        except Rejected:
            return dict(result, stage=stage)
    return dict(result, stage="passed", passed=True)


def load_proposal(folder):
    if folder.is_symlink():
        raise ValueError("refusing symlink directory")
    record = json.loads(read(folder / "proposal.json"))
    name = record["task"]
    code = read(folder / "kernel.cpp")
    if (
        name not in REGISTRY
        or record["contract"] != checks.contract(name)
        or record["sha256"] != digest(code)
    ):
        raise ValueError("proposal contract or source mismatch")
    return name, code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proposal", type=Path)
    parser.add_argument(
        "--image", required=True, help="trusted local Docker image ID with g++ and /bin/sleep"
    )
    args = parser.parse_args()
    try:
        name, code = load_proposal(args.proposal)
        result = asyncio.run(asyncio.wait_for(judge(name, code, args.image), 240))
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        InfrastructureError,
        asyncio.TimeoutError,
    ) as exc:
        parser.error(str(exc) or "container operation timed out")
    print(json.dumps(result))
    return 0 if result["passed"] else 1
