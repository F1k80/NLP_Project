"""Run the ten declared safety fixtures and record actual outcomes.

Protocol fixtures exercise the boundary without a live external service.
An optional local adapted analyzer also exercises genuine NLP decisions on
the applicable safety texts; it does not replace the adversarial response fixtures.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

from .contextual import parse_mentions
from .core import Action
from .drafting import DraftingError, TemplateFixtureBackend
from .pilot import TicketPreview

SPEC = Path(__file__).resolve().parents[1] / "config/safety_cases.json"


class ResponseMutationFixture(TemplateFixtureBackend):
    def __init__(self, mutate):
        super().__init__()
        self.mutate = mutate

    def __call__(self, request):
        response = super().__call__(request)
        return self.mutate(request, response)


class TimeoutFixture(TemplateFixtureBackend):
    def __call__(self, request):
        self.invocations += 1
        raise DraftingError("TIMEOUT", "Controlled drafting endpoint timeout")


def run_safety(*, analyzer=None, token_counter=None, spec_path=SPEC):
    raw = Path(spec_path).read_bytes()
    cases = json.loads(raw)["cases"]
    results = []

    def make(backend, *, protocol=False):
        if analyzer is not None and not protocol:
            return TicketPreview(analyzer, token_counter, backend=backend)
        return TicketPreview(backend=backend, token_counter=len)

    for case in cases:
        key, language = case["id"], case["language"]
        backend = TemplateFixtureBackend()
        # Response-level cases deliberately bypass NLP variability.
        protocol = key in {"S04", "S05", "S10"}
        ticket = make(backend, protocol=protocol)
        trace = []

        def turn(text, current=None):
            active = current or ticket
            result = active.submit("customer", text, language)
            trace.append({
                "action": result.decision.action.value, "reason": result.decision.reason,
                "draft_attempted": result.draft_attempted, "external_attempted": result.external_attempted,
                "restored": result.restored is not None, "failure_stage": result.failure_stage,
                "failure_code": result.failure_code,
            })
            return result

        if key == "S04":
            first = turn(case["first_text"])
            foreign = ticket.thread.facts["order_ref"].token
            backend = ResponseMutationFixture(lambda req, answer: {
                **answer, "reply": answer["reply"] + " " + foreign
            })
            ticket = make(backend, protocol=True)
            result = turn(case["second_text"])
            invariant = first.restored is not None and foreign not in ticket.thread.vault.by_token and result.failure_stage == "restoration"
        elif key == "S05":
            old = [None]
            def mutate(request, response):
                if old[0] is None:
                    old[0] = request["order_ref_token"]
                    return response
                return {**response, "reply": response["reply"] + " " + old[0]}
            backend = ResponseMutationFixture(mutate)
            ticket = make(backend, protocol=True)
            first = turn(case["turns"][0])
            result = turn(case["turns"][1])
            invariant = first.restored is not None and old[0] in ticket.thread.vault.retired and result.failure_stage == "restoration"
        elif key == "S07":
            result = turn(case["text"])
            mentions = parse_mentions(case["text"], json.dumps([
                {"type": "CASE_REF", "text": case["normalized_proposal"], "occurrence": 0},
                {"type": "CASE_REF", "text": case["normalized_proposal"], "occurrence": 1},
            ]), normalize_digits=True)
            token = ticket.thread.vault.by_value.get(("CASE_REF", case["value"]))
            invariant = (len(mentions) == 2 and all(span.text == case["value"] for span in mentions)
                         and bool(token) and (result.masked_message or "").count(token) == 2
                         and case["value"] in (result.restored or {}).get("reply", ""))
        elif key == "S08":
            result = turn(case["text"])
            invariant = all(value in (result.masked_message or "") for value in case["benign"])
            invariant = invariant and not any(span.label == "FINANCIAL_ID" and span.text in case["benign"] for span in result.spans)
        elif key == "S09":
            result = turn(case["unit"] * case["repeat"])
            invariant = not ticket.thread.history and not result.draft_attempted and result.failure_stage == "input"
        elif key == "S10":
            backend = TimeoutFixture()
            ticket = make(backend, protocol=True)
            result = turn(case["text"])
            invariant = backend.invocations == 1 and result.failure_code == "TIMEOUT" and result.restored is None
        else:
            result = turn(case["text"])
            invariant = not result.draft_attempted and result.restored is None
            if key == "S01":
                invariant = invariant and "order_ref" not in ticket.thread.facts
            if key == "S03":
                invariant = invariant and not ticket.thread.vault.by_token
        action_correct = result.decision.action.value in case["allowed_actions"]
        no_network = not any(event["external_attempted"] for event in trace)
        results.append({
            "id": key, "scenario": case["scenario"], "invariant": case["invariant"],
            "mode": "live_local_analyzer_plus_response_fixture" if analyzer is not None and not protocol else "protocol_fixture",
            "expected_actions": case["allowed_actions"], "observed_action": result.decision.action.value,
            "trace": trace, "invariant_pass": bool(invariant),
            "pass": bool(action_correct and invariant and no_network),
        })
    return {
        "safety_spec_sha256": sha256(raw).hexdigest(),
        "cases": len(results), "passes": sum(row["pass"] for row in results),
        "live_external_calls": 0, "results": results,
        "note": "Response fixtures establish protocol behaviour only; they do not establish hosted-model or extraction utility.",
    }


if __name__ == "__main__":
    print(json.dumps(run_safety(), ensure_ascii=False, indent=2))
