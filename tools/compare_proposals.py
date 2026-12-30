"""Pair-audit two local source proposals: first knowledge-disabled, second knowledge-enabled.

Read-only. Verifies what can be recomputed (raw-byte source digests, public contract,
baseline digest from the registry) and labels everything else (model, feedback, parent
digest, knowledge file digest) as self-reported metadata that is NOT verified here:
without the original card library supplied, the knowledge digest cannot be re-derived
and no claim is made that it was verified. Output is a sanitized JSON summary only: no
file paths, no source text, no prompts, no card bodies. A different source does not
imply quality.

Exit codes: 0 comparable; 1 conditions not met; 2 malformed, tampered or unsafe input.
Bad JSON, non-UTF-8 data, wrong types and read errors all exit 2 with a fixed,
sanitized message — never a traceback.

With the optional --knowledge FILE, the original card library is recomputed via
knowledge.select (enabled side's task/stage/soc/cann) and the file digest and the
full ordered hit list are compared field by field against the proposal's record.
Library consistency is stated separately and never presented as proof that the
model used the cards or improved performance.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kernelmind.judge.checks import contract  # noqa: E402
from kernelmind.backends.ascend.codegen import generate  # noqa: E402
from kernelmind.tasks import REGISTRY  # noqa: E402
from kernelmind.knowledge import STAGES, select as select_knowledge  # noqa: E402

LIMIT = 512 * 1024
REQUIRED = ("task", "contract", "method", "sha256", "parent_sha256",
            "baseline_sha256", "model", "feedback")
HEX64 = re.compile(r"[0-9a-f]{64}")
CARD_ID = re.compile(r"[a-zA-Z0-9._-]{1,64}")


class Malformed(Exception):
    """Unsafe or malformed input: exit 2."""


class NotComparable(Exception):
    """Pairing conditions not met: exit 1 with reason."""


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise Malformed("duplicate proposal key")
    return dict(pairs)


def read_bytes(folder, name):
    path = folder / name
    if path.is_symlink() or not path.is_file() or path.stat().st_size > LIMIT:
        raise Malformed("expected regular proposal files up to 512 KiB")
    raw = path.read_bytes()
    try:
        return raw, raw.decode("utf-8")
    except UnicodeDecodeError:
        raise Malformed("proposal file is not valid UTF-8") from None


def read_record(folder):
    if folder.is_symlink() or not folder.is_dir():
        raise Malformed("expected a regular proposal directory")
    meta_raw, _ = read_bytes(folder, "proposal.json")
    source_raw, _ = read_bytes(folder, "kernel.cpp")
    try:
        record = json.loads(meta_raw, object_pairs_hook=unique)
    except (ValueError, RecursionError, UnicodeDecodeError):
        raise Malformed("proposal is not valid JSON") from None
    if not isinstance(record, dict):
        raise Malformed("expected a proposal object")
    missing = [k for k in REQUIRED if k not in record]
    if missing:
        raise Malformed("missing proposal field")
    if not isinstance(record["task"], str) or record["task"] not in REGISTRY:
        raise Malformed("unknown task")
    # recomputable fact: digest over the raw file bytes, never over normalized text
    if not isinstance(record["sha256"], str) or not HEX64.fullmatch(record["sha256"]):
        raise Malformed("invalid source digest")
    if hashlib.sha256(source_raw).hexdigest() != record["sha256"]:
        raise Malformed("stored source digest mismatch")
    for field in ("parent_sha256", "baseline_sha256"):
        if not isinstance(record[field], str) or not HEX64.fullmatch(record[field]):
            raise Malformed(f"invalid {field.replace('_sha256', '')} digest")
    return record


def load(folder, expect_knowledge, task_expected=None, knowledge_path=None):
    record = read_record(folder)
    task = record["task"]
    if task_expected is not None and task != task_expected:
        raise NotComparable("task differs between proposals")
    # recomputable facts: public contract and baseline digest come from the registry
    if record["contract"] != contract(task):
        raise NotComparable("contract does not match the public contract for its task")
    if record["baseline_sha256"] != hashlib.sha256(
            generate(task, REGISTRY[task].baseline).encode()).hexdigest():
        raise NotComparable("baseline digest does not match the registry baseline")
    if record["method"] != "codex":
        raise NotComparable("proposal method is not codex")
    model = record["model"]
    if not isinstance(model, str) or not model.strip():
        raise NotComparable("proposal model identifier missing")
    has_knowledge = "knowledge" in record
    if has_knowledge != expect_knowledge:
        if expect_knowledge:
            raise NotComparable("enabled proposal records no knowledge")
        raise NotComparable("first proposal must be knowledge-disabled")
    matched = []
    knowledge_verified = False
    if expect_knowledge:
        context = record["knowledge"]
        if not isinstance(context, dict):
            raise Malformed("expected a knowledge context object")
        for key in ("sha256", "stage", "soc", "cann", "cards"):
            if key not in context:
                raise Malformed("missing knowledge context field")
        if not isinstance(context["sha256"], str) or not HEX64.fullmatch(context["sha256"]):
            raise Malformed("invalid knowledge file digest")
        if context["stage"] not in STAGES:
            raise Malformed("unknown knowledge stage")
        for key in ("soc", "cann"):
            if not isinstance(context[key], str) or not context[key].strip():
                raise Malformed("invalid knowledge environment")
        cards = context["cards"]
        if not isinstance(cards, list) or not cards:
            raise NotComparable("enabled proposal has no matching knowledge cards")
        env = dict(stage=context["stage"], soc=context["soc"], cann=context["cann"])
        seen = set()
        for card in cards:
            if not isinstance(card, dict):
                raise Malformed("expected knowledge card objects")
            cid = card.get("id")
            if not isinstance(cid, str) or not CARD_ID.fullmatch(cid) or cid in seen:
                raise Malformed("invalid or duplicate knowledge card id")
            seen.add(cid)
            # a hit must match task and the full environment (stage, soc, cann);
            # missing keys or wrong types simply do not count
            if all(card.get(k) == v for k, v in ((("task", task),) + tuple(env.items()))):
                matched.append(cid)
        if not matched:
            raise NotComparable("no knowledge card matches the task and environment")
        if knowledge_path is not None:
            # optional: recompute the card library with knowledge.select and compare
            # the digest and the full ordered hit list field by field
            try:
                recomputed = select_knowledge(knowledge_path, task,
                                              context["stage"], context["soc"],
                                              context["cann"])
            except (OSError, ValueError, RecursionError):
                raise Malformed("invalid knowledge library") from None
            if recomputed["sha256"] != context["sha256"]:
                raise NotComparable("knowledge file digest mismatch")
            hits = recomputed["cards"]
            if not hits:
                raise NotComparable("knowledge library has no matching cards")
            proposed = context["cards"]
            if [c["id"] for c in hits] != [c.get("id") for c in proposed]:
                raise NotComparable("matched card selection or order mismatch")
            for expected, actual in zip(hits, proposed):
                # compare the complete card dicts: extra or renamed fields in the
                # proposal are rejected, matching knowledge.select's strict schema
                if expected != actual:
                    raise NotComparable("knowledge card content mismatch")
            knowledge_verified = True
    return dict(record=record, card_ids=matched, task=task,
                knowledge_verified=knowledge_verified)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    knowledge_path = None
    positional = []
    i = 0
    while i < len(args):
        if args[i] == "--knowledge":
            if knowledge_path is not None or i + 1 >= len(args):
                print(json.dumps({"comparable": False,
                                  "error": "usage: compare_proposals.py [--knowledge FILE] DISABLED ENABLED"}))
                return 2
            knowledge_path = Path(args[i + 1])
            i += 2
        else:
            positional.append(args[i])
            i += 1
    if len(positional) != 2:
        print(json.dumps({"comparable": False,
                          "error": "usage: compare_proposals.py [--knowledge FILE] DISABLED ENABLED"}))
        return 2
    try:
        disabled = load(Path(positional[0]), expect_knowledge=False)
        enabled = load(Path(positional[1]), expect_knowledge=True,
                       task_expected=disabled["task"], knowledge_path=knowledge_path)
        d, e = disabled["record"], enabled["record"]
        for field, reason in (("model", "model identifiers differ"),
                              ("feedback", "feedback differs"),
                              ("parent_sha256", "parent source digests differ"),
                              ("contract", "contracts differ"),
                              ("baseline_sha256", "baseline digests differ")):
            if d[field] != e[field]:
                raise NotComparable(reason)
        if enabled["knowledge_verified"]:
            knowledge_sha256 = "verified against the supplied card library"
            self_reported = ["model", "feedback", "parent_sha256"]
            extra = ("; card library consistency does not prove the model used the "
                     "cards or improved performance")
        else:
            knowledge_sha256 = ("self-reported, not verified: original card library "
                                "not supplied")
            self_reported = ["model", "feedback", "parent_sha256", "knowledge_sha256"]
            extra = ""
        result = dict(
            comparable=True,
            reason="same task, public contract, baseline, parent and feedback; codex "
                   "method both; enabled side has matching knowledge cards",
            task=disabled["task"],
            card_ids=enabled["card_ids"],
            source_changed=d["sha256"] != e["sha256"],
            verified=dict(source_digests=True, public_contract=True, baseline_digest=True,
                          knowledge_digest=enabled["knowledge_verified"]),
            self_reported_only=self_reported,
            knowledge_sha256=knowledge_sha256,
            note="a different source is not evidence of quality improvement" + extra,
        )
        code = 0
    except NotComparable as exc:
        result = dict(comparable=False, reason=str(exc))
        code = 1
    except Malformed as exc:
        result = dict(comparable=False, error=str(exc))
        code = 2
    except OSError:
        result = dict(comparable=False, error="cannot read proposal files")
        code = 2
    print(json.dumps(result, ensure_ascii=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
