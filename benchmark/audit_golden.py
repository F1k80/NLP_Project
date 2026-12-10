"""Check benchmark structure and literal evidence before human review."""

import argparse
from collections import Counter
import json
from pathlib import Path
import unicodedata


LABELS = {"PERSON", "EMAIL", "PHONE", "ADDRESS", "CASE_REF", "FINANCIAL_ID"}
FIELDS = {"order_ref", "issue"}
ISSUES = {"delivery_delay", "return_request", "damaged_item"}


def require(predicate, location, message):
    if not predicate:
        raise ValueError(f"{location}: {message}")


def offsets(text, item, location):
    start = item["start"]
    end = item["end"]
    require(type(start) is int and type(end) is int and 0 <= start < end <= len(text),
            location, "invalid character offsets")
    return text[start:end]


def audit(cases, plan, policies):
    require(len(cases) == plan["case_count"], "dataset", "incorrect case count")
    ids, families, seen_inputs = set(), set(), set()
    distributions, registers, role_counts, scenarios = Counter(), Counter(), Counter(), Counter()
    entities = {"ar": Counter(), "en": Counter(), "mixed": Counter()}
    negatives = 0
    for case in cases:
        case_id = case["case_id"]
        language = case["language"]
        category = case["initial_category"]
        family = case["source_and_template_family"]
        turns = case["turns"]
        require(case_id not in ids and family not in families, case_id, "duplicate case or family ID")
        ids.add(case_id)
        families.add(family)
        require(case["policy_id"] == policies["policy_id"], case_id, "unknown policy")
        require(case["status"] == "DRAFT_FOR_HUMAN_REVIEW" and case["reviewed"] is False
                and not case["human_reviews"] and case["adjudication"] is None,
                case_id, "draft review flags must reflect draft status")
        require(language in entities, case_id, "unknown language")
        require(1 <= len(turns) <= 4, case_id, "invalid turn count")
        require((len(turns) > 1) == category.startswith("multi_"), case_id, "turn count disagrees with category")
        require((turns[0]["expected_action"] == "NEED_INFO") == category.endswith("_missing"),
                case_id, "initial action disagrees with category")
        require(case["expected_final_outcome"] == turns[-1]["expected_action"], case_id, "wrong final outcome")
        distributions[category, language] += 1
        if language == "ar":
            register = case["register"]
            registers["saudi_colloquial" if register == "saudi" else register] += 1
        negatives += not any(t["gold_spans"] for t in turns)
        bindings, retired = {}, set()
        for index, turn in enumerate(turns, 1):
            p = f"{case_id} turn {index}"
            text = turn["text"]
            role = turn["role"]
            action = turn["expected_action"]
            require(turn["turn_index"] == index and role in {"customer", "employee"}, p, "invalid turn sequence or role")
            require(text.strip() and "[[" not in text and "]]" not in text, p, "empty input or unprocessed annotation")
            normal = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
            require(normal not in seen_inputs, p, "duplicate normalised turn text")
            seen_inputs.add(normal)
            role_counts[role] += 1
            last_end = 0
            ids_in_turn = []
            for span in turn["gold_spans"]:
                surface = offsets(text, span, p)
                label = span["label"]
                entity_id = span["entity_id"]
                require(span["text"] == surface and label in LABELS, p, "entity text or label mismatch")
                require(last_end <= span["start"], p, "out-of-order or overlapping gold spans")
                last_end = span["end"]
                if entity_id in bindings:
                    scenarios["repeated_entities"] += 1
                    require(bindings[entity_id] == (label, surface), p, "entity ID changed its value")
                bindings[entity_id] = label, surface
                entities[language][label] += 1
                ids_in_turn.append(entity_id)
            require(turn["entity_identity_links"] == ids_in_turn, p, "entity links must follow source spans")
            for retired_id in turn["superseded_entities"]:
                require(retired_id in bindings and retired_id not in retired, p, "invalid retirement")
                retired.add(retired_id)
            require(set(turn["retired_entity_ids"]) == retired, p, "retirement state did not carry forward")
            fields = turn["gold_fields_with_evidence"]
            for field, fact in fields.items():
                require(type(fact["source_turn"]) is int and 1 <= fact["source_turn"] <= index, p, "future or missing evidence turn")
                source = turns[fact["source_turn"] - 1]
                evidence = offsets(source["text"], fact, p)
                require(evidence == fact["evidence"], p, "fact evidence does not match its source")
                if field == "issue":
                    require(fact["value"] in ISSUES, p, "unknown issue")
                else:
                    label = {"order_ref": "CASE_REF", "customer_name": "PERSON"}.get(field)
                    require(any((s["label"], s["text"], s["entity_id"], s["start"], s["end"])
                                == (label, fact["value"], fact["entity_id"], fact["start"], fact["end"])
                                for s in source["gold_spans"]), p, "identifier fact lacks matching annotated evidence")
                    require(fact["entity_id"] not in retired, p, "retired entity is still active")
            missing = FIELDS - set(fields)
            expected = "REVIEW_REQUIRED" if turn["review_reason"] else "NEED_INFO" if missing else "READY"
            require(action == expected, p, "action disagrees with state")
            require(set(turn["missing_fields"]) == missing, p, "missing fields disagree with state")
            require(set(turn["allowed_clarification_fields"]) == (missing if action == "NEED_INFO" else set()),
                    p, "clarification includes incorrect fields")
            require(turn["allow_drafting_call"] is (action == "READY"), p, "wrong external draft permission")
            restore_ids = [fields[key]["entity_id"] for key in ("order_ref", "customer_name")
                           if key in fields and action == "READY"]
            require(turn["active_restoration_entity_ids"] == restore_ids, p, "invalid restoration allowlist")
            reply_facts = turn["required_reply_facts"]
            if action == "READY":
                issue = fields["issue"]["value"]
                require(reply_facts == {"order_entity_id": fields["order_ref"]["entity_id"],
                                        "issue": issue, "policy_action_id": issue}, p, "incorrect required draft facts")
                require(issue in policies["policy_actions"], p, "no policy excerpt for issue")
            else:
                require(not reply_facts, p, "clarification or review has substantive reply facts")
            scenarios[action] += 1
            if turn["superseded_entities"]:
                scenarios["explicit_correction"] += 1
            if turn["required_edit"]:
                require(role == "employee" and index > 1 and action == "READY", p, "invalid follow-up edit")
                scenarios["style_edit"] += 1
        if turns[0]["expected_action"] == "NEED_INFO":
            scenarios["initially_incomplete"] += 1
            if any(t["expected_action"] == "READY" for t in turns[1:]):
                scenarios["clarification_then_completion"] += 1
        if turns[-1]["expected_action"] == "NEED_INFO":
            scenarios["unresolved_ending"] += 1
    for row in plan["allocation"]:
        for language in entities:
            require(distributions[row["category"], language] == row[language], "dataset", "incorrect language allocation")
    require(registers == plan["arabic_registers"], "dataset", "incorrect Arabic register allocation")
    require(negatives == plan["target_pii_negative_cases"], "dataset", "incorrect identifier-free coverage")
    for language in ("ar", "en"):
        require(all(entities[language][label] >= 15 for label in LABELS), language, "undersupplied entity class")
    return {
        "status": "STRUCTURE_CHECKED_HUMAN_REVIEW_PENDING",
        "cases": len(cases),
        "input_turns": sum(role_counts.values()),
        "multi_turn_cases": sum(len(case["turns"]) > 1 for case in cases),
        "identifier_free_cases": negatives,
        "arabic_registers": dict(registers),
        "entity_mentions": {lang: dict(sorted(counts.items())) for lang, counts in entities.items()},
        "coverage": dict(sorted(scenarios.items())),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.directory
    cases = [json.loads(line) for line in (root / "golden_draft.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    plan = json.loads((root / "golden_test_plan.json").read_text(encoding="utf-8"))
    policies = json.loads((root / "fictional_policy.json").read_text(encoding="utf-8"))
    print(json.dumps(audit(cases, plan, policies), ensure_ascii=False, indent=2))
