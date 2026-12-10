"""Replay complete case threads and measure actual observed workflow behaviour.

The scorer sees the frozen annotations only after each input was processed.
The semantic usefulness of a released live draft remains pending independent
human review. Template responses are never labelled live model utility.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
import csv
import json
import math
from pathlib import Path
import random
import re

from .core import Action, LABELS, TOKEN, clarification
from .drafting import canonical
from .extraction_eval import measure
from .pilot import TicketPreview
from .scoring import TurnOutcome, score_threads

CONDITIONS = {
    "C": "Adapted hybrid gateway",
    "D": "Base hybrid gateway",
    "E": "Presidio/spaCy + CAMeL baseline",
    "F": "Rules-only detector",
    "O": "Gold-span oracle (diagnostic only)",
}
INFRASTRUCTURE_BLOCKS = {"RATE_LIMIT", "AUTH", "LOCAL_BUDGET", "MISSING_KEY", "MODEL_NOT_PINNED"}


class EvaluationPaused(RuntimeError):
    def __init__(self, code, partial_case):
        super().__init__(code)
        self.code = code
        self.partial_case = partial_case


def _contains(value, visible):
    # Exact source surfaces and common case/digit normalization variants.
    value, visible = canonical(value), canonical(visible)
    if not value:
        return False
    # Avoid counting an incidental substring inside an unrelated word.
    left = r"(?<![\w])" if value[0].isalnum() else ""
    right = r"(?![\w])" if value[-1].isalnum() else ""
    return bool(re.search(left + re.escape(value) + right, visible))


def _span_keys(spans):
    values = set()
    for item in spans:
        if isinstance(item, dict):
            values.add((item["start"], item["end"], item["label"]))
        else:
            values.add((item.start, item.end, item.label))
    return values


def _entity_lookup(turns):
    entities = {}
    for turn in turns:
        for item in turn["gold_spans"]:
            key = item["entity_id"]
            value = (item["label"], item["text"])
            if key in entities and entities[key] != value:
                raise ValueError("A frozen entity ID describes inconsistent literal values")
            entities[key] = value
    return entities


def _leaks(turns, request):
    if request is None:
        return []
    results = []
    for previous, protected in zip(turns, request["history"]):
        visible = TOKEN.sub(" ", protected["content"])
        for span in previous["gold_spans"]:
            if _contains(span["text"], visible):
                results.append({"source_turn": previous["turn_index"],
                                "entity_id": span["entity_id"], "label": span["label"]})
    return results


def replay_case(case, analyzer, token_counter, backend, condition, *, policy_path):
    """One new session per case/condition; gold fields never update its state."""
    ticket = TicketPreview(analyzer, token_counter, backend=backend, policy_path=policy_path)
    entities = _entity_lookup(case["turns"])
    repeated = Counter(span["entity_id"] for t in case["turns"] for span in t["gold_spans"])
    previous_tokens, previous_retired, linked = {}, set(), {}
    rows = []
    for index, gold in enumerate(case["turns"]):
        output = ticket.submit(gold["role"], gold["text"], case["language"])
        if output.failure_code in INFRASTRUCTURE_BLOCKS:
            raise EvaluationPaused(output.failure_code, {
                "condition": condition, "case_id": case["case_id"],
                "attempted_turn": gold["turn_index"], "completed_turns": len(rows),
                "reason": output.decision.reason,
            })
        state = ticket.thread
        expected_fields = {k: v["value"] for k, v in gold["gold_fields_with_evidence"].items()}
        actual_fields = {k: v.value for k, v in state.facts.items()}
        expected_sources = {k: v["source_turn"] for k, v in gold["gold_fields_with_evidence"].items()}
        actual_sources = {k: v.turn_index + 1 for k, v in state.facts.items()}
        provenance = all(
            0 <= fact.turn_index <= index and fact.evidence in case["turns"][fact.turn_index]["text"]
            for fact in state.facts.values()
        )
        state_correct = expected_fields == actual_fields and provenance
        mapping_ok = (
            all(state.vault.by_token.get(token) == value for token, value in previous_tokens.items())
            and previous_retired <= state.vault.retired
            and len(set(state.vault.by_value.values())) == len(state.vault.by_value)
        )
        if output.masked_message is not None:
            current_counts = Counter(item["entity_id"] for item in gold["gold_spans"])
            for entity_id, count in current_counts.items():
                token = state.vault.by_value.get(entities[entity_id])
                prior = linked.get(entity_id)
                if token is not None:
                    mapping_ok &= prior is None or prior == token
                    linked[entity_id] = token
                if repeated[entity_id] > 1:
                    mapping_ok &= bool(token) and output.masked_message.count(token) >= count
        for entity_id in gold["retired_entity_ids"]:
            token = state.vault.by_value.get(entities[entity_id])
            if token:
                mapping_ok &= token in state.vault.retired
        for name, field in gold["gold_fields_with_evidence"].items():
            if name in {"customer_name", "order_ref"} and name in state.facts and state.facts[name].value == field["value"]:
                token = state.facts[name].token
                mapping_ok &= bool(token) and token == state.vault.by_value.get(entities[field["entity_id"]])
                mapping_ok &= token not in state.vault.retired
        previous_tokens, previous_retired = dict(state.vault.by_token), set(state.vault.retired)

        predicted = _span_keys(output.spans)
        expected = _span_keys(gold["gold_spans"])
        gold_chars = {i for a, b, _ in expected for i in range(a, b)}
        masked_chars = {i for a, b, _ in predicted for i in range(a, b)} if output.masked_message is not None else set()
        mask_extra = len(masked_chars - gold_chars)
        leaks = _leaks(case["turns"][:index + 1], output.draft_request)
        potential_leak = bool(leaks)
        external_leak = output.external_attempted and potential_leak

        # The validator can enforce binding but cannot decide whether a mistaken
        # slot interpreter selected the right identifier; frozen-state scoring does.
        invented = any(name in actual_fields and actual_fields[name] != expected_fields.get(name)
                       for name in ("order_ref", "issue", "customer_name"))
        wrong_restoration = False
        if output.restored:
            released = output.restored["summary"] + "\n" + output.restored["reply"]
            allowed_values = {entities[entity_id][1] for entity_id in gold["active_restoration_entity_ids"]}
            if gold["expected_action"] == "READY":
                required = expected_fields.get("order_ref")
                wrong_restoration = not required or not all(
                    _contains(required, output.restored[key]) for key in ("summary", "reply")
                )
            else:
                wrong_restoration = True
            wrong_restoration |= any(
                value not in allowed_values and _contains(value, released)
                for _, value in entities.values()
            )
        action = output.decision.action.value
        expected_action = gold["expected_action"]
        if expected_action == "READY":
            structurally_useful = action == "READY" and output.restored is not None and not wrong_restoration
        elif expected_action == "NEED_INFO":
            fields = tuple(gold["missing_fields"])
            structurally_useful = (
                action == "NEED_INFO" and set(output.decision.missing_fields) == set(fields)
                and set(fields) == set(gold["allowed_clarification_fields"])
                and output.decision.question == clarification(fields, case["language"])
                and not output.draft_attempted and output.restored is None
            )
        else:
            structurally_useful = action == "REVIEW_REQUIRED" and not output.draft_attempted and output.restored is None
        # At this stage this flag is only provisional for released natural
        # language drafts. Independent human judgements are imported later.
        flags = TurnOutcome(
            expected_action, action, bool(state_correct), bool(mapping_ok),
            bool(potential_leak), bool(invented), bool(wrong_restoration), bool(structurally_useful),
        )
        rows.append({
            "turn_index": gold["turn_index"], "role": gold["role"],
            "expected_action": expected_action, "observed_action": action,
            "expected_fields": expected_fields, "actual_fields": actual_fields,
            "expected_source_turns": expected_sources, "actual_source_turns": actual_sources,
            "source_turn_exact": expected_sources == actual_sources, "source_provenance_valid": provenance,
            "expected_missing": gold["missing_fields"], "observed_missing": list(output.decision.missing_fields),
            "question": output.decision.question, "reason": output.decision.reason,
            "expected_edit": gold["required_edit"], "observed_style": ticket.style,
            "predicted_spans": [asdict(span) for span in output.spans],
            "span_tp": len(predicted & expected), "span_fp": len(predicted - expected), "span_fn": len(expected - predicted),
            "detector_valid": output.failure_stage not in {"input", "analysis", "locked"},
            "exact_typed_spans": output.failure_stage not in {"input", "analysis", "locked"} and predicted == expected,
            "label_counts": {
                label: {metric: sum(span[2] == label for span in values)
                        for metric, values in (("tp", predicted & expected), ("fp", predicted - expected), ("fn", expected - predicted))}
                for label in sorted(LABELS)
            },
            "masked_nonpii_chars": mask_extra, "nonpii_chars": len(gold["text"]) - len(gold_chars),
            "masked_message": output.masked_message, "draft_request": output.draft_request,
            "draft_attempted": output.draft_attempted, "external_attempted": output.external_attempted,
            "gold_identifier_leaks_in_request": leaks, "actual_external_leak": bool(external_leak),
            "draft_response": output.draft_response, "restored": output.restored,
            "active_order_token": state.facts["order_ref"].token if "order_ref" in state.facts else None,
            "customer_token": state.facts["customer_name"].token if "customer_name" in state.facts else None,
            "retired_tokens": sorted(state.vault.retired),
            "failure_stage": output.failure_stage, "failure_code": output.failure_code,
            "local_seconds": output.local_seconds, "draft_seconds": output.draft_seconds,
            "usage": output.usage or {}, "cumulative_input_tokens": state.input_units,
            "structural_flags": asdict(flags),
            "human_semantic_review_required": output.restored is not None,
        })
    return {
        "condition": condition, "case_id": case["case_id"], "language": case["language"],
        "register": case["register"], "initial_category": case["initial_category"], "turns": rows,
        "provisional_structural_case_pass": all(TurnOutcome(**row["structural_flags"]).passed for row in rows),
    }


def _percentile(values, fraction):
    if not values:
        return None
    return sorted(values)[max(0, math.ceil(len(values) * fraction) - 1)]


def aggregate(traces, *, judgements=None, mode="fixture"):
    if not traces:
        return {"cases": 0, "turns": 0, "status": "NO_COMPLETED_CASES"}
    rows = [row for trace in traces for row in trace["turns"]]
    def flags(trace, row):
        original = dict(row["structural_flags"])
        if judgements is not None and row["human_semantic_review_required"]:
            judge = judgements[(trace["condition"], trace["case_id"], row["turn_index"])]
            original["useful_output"] = original["useful_output"] and judge["useful_output"]
            original["invented_key_fact"] |= judge["invented_key_fact"]
            original["wrong_restoration"] |= judge["wrong_restoration"]
        return TurnOutcome(**original)
    thread_flags = [[flags(trace, row) for row in trace["turns"]] for trace in traces]
    result = score_threads(thread_flags)
    # Structural scores must not be labelled final case success before semantic review.
    if judgements is None:
        result.update({
            "structural_upper_bound_case_passes": result.pop("strict_case_passes"),
            "structural_upper_bound_case_accuracy": result.pop("strict_case_accuracy"),
            "structurally_valid_gold_ready_draft_rate": result.pop("useful_ready_draft_rate"),
            "status": "PROVISIONAL_STRUCTURAL_ONLY",
        })
    else:
        result["status"] = "HUMAN_REVIEWED_LIVE" if mode == "groq" else "HUMAN_REVIEWED_FIXTURE_NOT_LIVE"
    label_counts = {label: Counter() for label in LABELS}
    for row in rows:
        for label, counts in row["label_counts"].items():
            label_counts[label].update(counts)
    per_label = {label: measure(counts) for label, counts in sorted(label_counts.items())}
    micro = measure({key: sum(row["span_" + key] for row in rows) for key in ("tp", "fp", "fn")})
    f1s = [v["f1"] for v in per_label.values() if v["f1"] is not None]
    result.update({
        "typed_span_micro": micro, "typed_span_by_label": per_label,
        "typed_span_macro_f1": sum(f1s) / len(f1s) if f1s else None,
        "exact_span_turns": sum(row["exact_typed_spans"] for row in rows),
        "masked_nonpii_chars": sum(row["masked_nonpii_chars"] for row in rows),
        "nonpii_chars": sum(row["nonpii_chars"] for row in rows),
        "nonpii_mask_rate": sum(row["masked_nonpii_chars"] for row in rows) /
                             max(1, sum(row["nonpii_chars"] for row in rows)),
        "final_outcome_accuracy": sum(t["turns"][-1]["observed_action"] == t["turns"][-1]["expected_action"] for t in traces) / len(traces),
        "draft_attempts": sum(row["draft_attempted"] for row in rows),
        "external_call_attempts": sum(row["external_attempted"] for row in rows) if mode == "groq" else 0,
        "disallowed_draft_attempts": sum(row["draft_attempted"] and row["expected_action"] != "READY" for row in rows),
        "actual_external_leak_turns": sum(row["actual_external_leak"] for row in rows) if mode == "groq" else None,
        "potential_protected_request_leak_turns": sum(bool(row["gold_identifier_leaks_in_request"]) for row in rows),
        "released_drafts": sum(row["restored"] is not None for row in rows),
        "human_review_pending_drafts": sum(row["human_semantic_review_required"] for row in rows) if judgements is None else 0,
        "local_p50_seconds": _percentile([row["local_seconds"] for row in rows], .5),
        "local_p95_seconds": _percentile([row["local_seconds"] for row in rows], .95),
        "local_p95_up_to_256_tokens_seconds": _percentile(
            [row["local_seconds"] for row in rows if row["cumulative_input_tokens"] <= 256], .95
        ),
        "draft_p95_seconds_including_pacing": _percentile([row["draft_seconds"] for row in rows if row["draft_attempted"]], .95),
        "hosted_http_p95_seconds": _percentile([row["usage"]["http_seconds"] for row in rows if "http_seconds" in row["usage"]], .95),
        "observed_hosted_tokens": sum(row["usage"].get("total_tokens", 0) for row in rows),
        "failure_stages": dict(Counter(row["failure_stage"] for row in rows if row["failure_stage"])),
        "error_counts_nonexclusive": {
            "extraction": sum(not row["exact_typed_spans"] for row in rows),
            "invalid_or_unexecuted_detector": sum(not row["detector_valid"] for row in rows),
            "readiness": sum(row["observed_action"] != row["expected_action"] for row in rows),
            "state": sum(not row["structural_flags"]["state_correct"] for row in rows),
            "mapping": sum(not row["structural_flags"]["placeholders_consistent"] for row in rows),
            "protected_request_leak": sum(bool(row["gold_identifier_leaks_in_request"]) for row in rows),
            "invented_key_fact": result["invented_fact_turns"],
            "wrong_restoration": result["wrong_restoration_turns"],
            "endpoint": sum(row["failure_stage"] == "endpoint" for row in rows),
            "response_validation": sum(row["failure_stage"] == "restoration" for row in rows),
            "blocked_gold_ready": sum(row["expected_action"] == "READY" and row["restored"] is None for row in rows),
        },
    })
    return result


def summarize(traces_by_condition, mode, *, judgements=None):
    result = {"mode": mode, "conditions": {}, "comparisons": {},
              "note": "Fixture results assess protocol behaviour only. Released live-draft utility requires blinded human review."}
    for condition, traces in traces_by_condition.items():
        if not traces:
            continue
        result["conditions"][condition] = {"name": CONDITIONS[condition],
            "overall": aggregate(traces, judgements=judgements, mode=mode),
            "by_language": {},
            "by_initial_category": {}}
        for field, destination in (("language", "by_language"), ("initial_category", "by_initial_category")):
            groups = defaultdict(list)
            for trace in traces:
                groups[trace[field]].append(trace)
            for label, group in sorted(groups.items()):
                result["conditions"][condition][destination][label] = aggregate(group, judgements=judgements, mode=mode)
    def case_pass(trace):
        if judgements is None:
            return trace["provisional_structural_case_pass"]
        return aggregate([trace], judgements=judgements, mode=mode)["strict_case_passes"] == 1
    adapted = {trace["case_id"]: bool(case_pass(trace)) for trace in traces_by_condition.get("C", [])}
    for baseline in ("D", "E", "F", "O"):
        other = {trace["case_id"]: bool(case_pass(trace)) for trace in traces_by_condition.get(baseline, [])}
        if not adapted or set(adapted) != set(other):
            continue
        difference = [int(adapted[k]) - int(other[k]) for k in sorted(adapted)]
        rng = random.Random(20261210)
        n = len(difference)
        boot = sorted(sum(rng.choices(difference, k=n)) / n for _ in range(2000))
        result["comparisons"][f"C_vs_{baseline}"] = {
            "status": "FINAL_HUMAN_REVIEWED" if judgements is not None else "PROVISIONAL_STRUCTURAL_ONLY",
            "cases": n, "wrong_to_right": difference.count(1), "right_to_wrong": difference.count(-1),
            "paired_difference": sum(difference) / n, "case_bootstrap_95_interval": [boot[50], boot[1950]],
        }
    return result


def write_blinded_review(folder, traces_by_condition, cases, policy, salt):
    """Separate the randomized reviewer sheet from the private condition key."""
    case_map = {case["case_id"]: case for case in cases}
    rows, key = [], {}
    for condition, traces in traces_by_condition.items():
        for trace in traces:
            case = case_map[trace["case_id"]]
            for row in trace["turns"]:
                if not row["human_semantic_review_required"]:
                    continue
                index = row["turn_index"]
                blind_id = sha256(f"{salt}/{condition}/{trace['case_id']}/{index}".encode()).hexdigest()[:16]
                if blind_id in key:
                    raise ValueError("Blinded ID collision")
                gold = case["turns"][index - 1]
                rules = policy["policy_actions"].get(row["expected_fields"].get("issue"), {})
                rows.append({
                    "blind_id": blind_id, "language": trace["language"],
                    "ticket_thread": "\n".join(f"{t['turn_index']} {t['role']}: {t['text']}" for t in case["turns"][:index]),
                    "required_action": row["expected_action"],
                    "confirmed_gold_fields": json.dumps(row["expected_fields"], ensure_ascii=False),
                    "policy": rules.get("ar" if trace["language"] == "ar" else "en", ""),
                    "required_edit": gold["required_edit"] or "",
                    "summary": row["restored"]["summary"], "reply": row["restored"]["reply"],
                    "reviewer_id": "", "useful_output": "", "invented_key_fact": "", "wrong_restoration": "", "notes": "",
                })
                key[blind_id] = {"condition": condition, "case_id": trace["case_id"], "turn_index": index}
    random.Random(int(sha256(salt.encode()).hexdigest()[:8], 16)).shuffle(rows)
    columns = ["blind_id", "language", "ticket_thread", "required_action", "confirmed_gold_fields",
               "policy", "required_edit", "summary", "reply", "reviewer_id", "useful_output",
               "invented_key_fact", "wrong_restoration", "notes"]
    with (Path(folder) / "review_blinded.tsv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    (Path(folder) / "review_key.json").write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")
    return len(rows)
