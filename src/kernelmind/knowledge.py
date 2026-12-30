"""Select a bounded set of reviewed notes for a source proposal."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

from kernelmind.tasks import REGISTRY

STAGES = ("design", "codegen", "optimize")
FIELDS = {"id", "task", "stage", "soc", "cann", "source", "text"}


def unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("duplicate knowledge key")
    return dict(items)


def select(path, task, stage, soc, cann):
    if task not in REGISTRY or stage not in STAGES or not soc or not cann:
        raise ValueError("specify task, stage, SoC and CANN version")
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected regular knowledge file")
    with path.open("rb") as stream:
        raw = stream.read(262145)
    if len(raw) > 262144:
        raise ValueError("knowledge file exceeds 256 KiB")
    cards = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    if not isinstance(cards, list) or len(cards) > 128:
        raise ValueError("expected up to 128 knowledge cards")
    seen = set()
    hits = []
    for item in cards:
        if not isinstance(item, dict) or set(item) != FIELDS or not all(
            isinstance(v, str) and v.strip() and "\0" not in v for v in item.values()
        ):
            raise ValueError("invalid knowledge card")
        url = urlsplit(item["source"])
        if (
            not re.fullmatch(r"[a-zA-Z0-9._-]{1,64}", item["id"])
            or item["id"] in seen
            or item["task"] not in REGISTRY
            or item["stage"] not in STAGES
            or len(item["text"]) > 600
            or len(item["source"]) > 300
            or url.scheme != "https"
            or not url.hostname
            or url.username is not None
            or url.query
        ):
            raise ValueError("invalid or duplicate knowledge card")
        seen.add(item["id"])
        if (item["task"], item["stage"], item["soc"], item["cann"]) == (task, stage, soc, cann):
            hits.append(item)
    return dict(sha256=hashlib.sha256(raw).hexdigest(), stage=stage, soc=soc, cann=cann,
                cards=hits[:3])


def options(parser):
    parser.add_argument("--knowledge", type=Path, help="reviewed public JSON cards")
    parser.add_argument("--stage", choices=STAGES)
    parser.add_argument("--soc")
    parser.add_argument("--cann")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=REGISTRY)
    options(parser)
    args = parser.parse_args()
    if not args.knowledge:
        parser.error("--knowledge is required")
    try:
        result = select(args.knowledge, args.task, args.stage, args.soc, args.cann)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))
