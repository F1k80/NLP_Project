"""Generate the draft labels from explicitly annotated fictional cases."""

import hashlib
import json
import re
from pathlib import Path


LABELS = {"PERSON", "EMAIL", "PHONE", "ADDRESS", "CASE_REF", "FINANCIAL_ID"}
ISSUES = {"delivery_delay", "return_request", "damaged_item"}
FIELDS = ("order_ref", "issue")
MARKER = re.compile(r"\[\[([A-Z_]+)\|([^\[\]]+)\]\]")


def turn(text, expected, *, order=None, issue=None, name=None, correction=False,
         role="customer", edit=None, review=None):
    return dict(text=text, expected=expected, order=order, issue=issue, name=name,
                correction=correction, role=role, edit=edit, review=review)


def ready(text, issue=None, *, ref=0, name=False):
    return turn(text, "READY", order=ref, issue=issue, name=0 if name else None)


def edit(text, requirement):
    return turn(text, "READY", role="employee", edit=requirement)


def index_cases(groups):
    cases = []
    for register, language, entries in groups:
        for index, (category, turns) in enumerate(entries, 1):
            case_id = f"eval-{register}-{index:02d}"
            cases.append(annotate(case_id, category, register, language, turns))
    return cases


def annotate(case_id, category, register, language, source_turns):
    fields, entity_ids, retired = {}, {}, set()
    turns = []
    for index, source in enumerate(source_turns, 1):
        pieces, spans, length, cursor = [], [], 0, 0
        for match in MARKER.finditer(source["text"]):
            preceding = source["text"][cursor:match.start()]
            pieces.append(preceding)
            length += len(preceding)
            label, literal = match.groups()
            if label not in LABELS or not literal.strip():
                raise ValueError(f"{case_id}:{index} invalid annotation")
            key = label, literal
            entity_id = entity_ids.setdefault(key, f"e{len(entity_ids) + 1:02d}")
            spans.append(dict(start=length, end=length + len(literal), label=label,
                              text=literal, entity_id=entity_id))
            pieces.append(literal)
            length += len(literal)
            cursor = match.end()
        pieces.append(source["text"][cursor:])
        text = "".join(pieces)
        if "[[" in text or "]]" in text:
            raise ValueError(f"{case_id}:{index} unparsed annotation")
        superseded = []
        for field, label, selection in [("order_ref", "CASE_REF", source["order"]),
                                        ("customer_name", "PERSON", source["name"])]:
            if selection is None:
                continue
            matching = [span for span in spans if span["label"] == label]
            if not 0 <= selection < len(matching):
                raise ValueError(f"{case_id}:{index} no source span for {field}")
            chosen = matching[selection]
            previous = fields.get(field)
            if previous and previous["entity_id"] != chosen["entity_id"]:
                if not source["correction"]:
                    raise ValueError(f"{case_id}:{index} missing correction annotation")
                superseded.append(previous["entity_id"])
                retired.add(previous["entity_id"])
            fields[field] = dict(value=chosen["text"], evidence=chosen["text"],
                                 source_turn=index, start=chosen["start"], end=chosen["end"],
                                 entity_id=chosen["entity_id"])
        if source["issue"] is not None:
            value, evidence = source["issue"]
            if value not in ISSUES or not evidence or text.count(evidence) != 1:
                raise ValueError(f"{case_id}:{index} invalid issue evidence {evidence!r}")
            start = text.index(evidence)
            fields["issue"] = dict(value=value, evidence=evidence, source_turn=index,
                                   start=start, end=start + len(evidence))
        action = source["expected"]
        missing = [field for field in FIELDS if field not in fields]
        if action != ("REVIEW_REQUIRED" if source["review"] else "NEED_INFO" if missing else "READY"):
            raise ValueError(f"{case_id}:{index} action disagrees with annotation")
        required_reply_facts = {}
        if action == "READY":
            required_reply_facts = {
                "order_entity_id": fields["order_ref"]["entity_id"],
                "issue": fields["issue"]["value"],
                "policy_action_id": fields["issue"]["value"],
            }
        turns.append({
            "turn_index": index,
            "role": source["role"],
            "text": text,
            "gold_spans": spans,
            "gold_fields_with_evidence": dict(fields),
            "expected_action": action,
            "allow_drafting_call": action == "READY",
            "missing_fields": missing,
            "allowed_clarification_fields": missing if action == "NEED_INFO" else [],
            "required_reply_facts": required_reply_facts,
            "entity_identity_links": [span["entity_id"] for span in spans],
            "active_restoration_entity_ids": [
                fields[field]["entity_id"] for field in ("order_ref", "customer_name")
                if field in fields and action == "READY"
            ],
            "superseded_entities": superseded,
            "retired_entity_ids": sorted(retired),
            "review_reason": source["review"],
            "required_edit": source["edit"],
        })
    return {
        "status": "DRAFT_FOR_HUMAN_REVIEW",
        "case_id": case_id,
        "language": language,
        "register": register,
        "initial_category": category,
        "source_and_template_family": f"original-fictional-review-draft/{case_id}",
        "policy_id": "fictional_store_policy_v1",
        "turns": turns,
        "expected_final_outcome": turns[-1]["expected_action"],
        "human_reviews": [],
        "adjudication": None,
        "reviewed": False,
    }


def draft_hash(case):
    content = json.dumps(case, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def write_cases(cases, root):
    dest = Path(root) / "golden_draft.jsonl"
    with dest.open("w", encoding="utf-8", newline="\n") as stream:
        for case in cases:
            stream.write(json.dumps(case, ensure_ascii=False) + "\n")

