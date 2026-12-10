import json
import unittest
from urllib.error import HTTPError, URLError

from gateway.core import Action
from gateway.drafting import GROQ_CHAT_URL, GROQ_MODEL, GroqDraftBackend, TemplateFixtureBackend
from gateway.pilot import SAMPLE_TURNS, TicketPreview, draft_response
from gateway.safety import run_safety


class FakeResponse:
    def __init__(self, value):
        self.value = json.dumps(value, ensure_ascii=False).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self, limit):
        return self.value[:limit]


class FakeOpener:
    def __init__(self, *, mode="ok", mutate=None):
        self.mode = mode
        self.mutate = mutate
        self.requests = []

    def open(self, request, timeout):
        body = json.loads(request.data)
        self.requests.append((request.full_url, body))
        if self.mode == "timeout":
            raise URLError("fixture unavailable")
        if self.mode == "quota":
            raise HTTPError(request.full_url, 429, "rate limit", {}, None)
        protected = json.loads(body["messages"][1]["content"])
        response = draft_response(protected, protected["reply_language"], protected["style"])
        if self.mutate:
            response = self.mutate(protected, response)
        content = json.dumps(response, ensure_ascii=False)
        if self.mode == "bad_json":
            content = '{"reply":"broken"'
        return FakeResponse({
            "choices": [{"message": {"content": content}, "finish_reason": "length" if self.mode == "truncated" else "stop"}],
            "usage": {"prompt_tokens": 127, "completion_tokens": 51, "total_tokens": 178},
        })


def ticket_with_opener(opener):
    # This is an injected protocol test; the actual network cannot be used.
    return TicketPreview(backend=GroqDraftBackend(
        "fixture-only-key", opener=opener, min_interval=0, tokens_per_minute=0
    ))


class DraftBoundaryTests(unittest.TestCase):
    def test_fake_transport_demonstrates_bilingual_thread_boundary(self):
        for lang, turns in SAMPLE_TURNS.items():
            opener = FakeOpener()
            ticket = ticket_with_opener(opener)
            results = [ticket.submit(role, text, lang) for role, text in turns]
            self.assertEqual([r.decision.action for r in results], [Action.NEED_INFO] + [Action.READY] * 3)
            self.assertFalse(results[0].external_attempted)
            self.assertEqual(len(opener.requests), 3)
            original, edited, corrected = [r.draft_request for r in results[1:]]
            self.assertEqual(original["order_ref_token"], edited["order_ref_token"])
            self.assertNotEqual(original["order_ref_token"], corrected["order_ref_token"])
            self.assertIn(original["order_ref_token"], corrected["retired_tokens"])
            for url, body in opener.requests:
                self.assertEqual(url, GROQ_CHAT_URL)
                self.assertEqual(body["model"], GROQ_MODEL)
                self.assertTrue(body["response_format"]["json_schema"]["strict"])
                self.assertNotIn("fixture-only-key", json.dumps(body))
                visible = body["messages"][1]["content"]
                for _, value in ticket.thread.vault.by_token.values():
                    self.assertNotIn(value, visible)
            self.assertEqual(results[-1].usage["total_tokens"], 178)
            self.assertIn(ticket.thread.facts["order_ref"].value, results[-1].restored["reply"])

    def test_residual_identifier_blocks_transport(self):
        from gateway.pilot import resolve_turn
        from dataclasses import replace

        def missed_detector(role, text, language, thread):
            turn, style = resolve_turn(role, text, language, thread)
            return replace(turn, spans=tuple(x for x in turn.spans if x.label != "EMAIL")), style

        opener = FakeOpener()
        ticket = TicketPreview(missed_detector, backend=GroqDraftBackend(
            "fixture-only-key", opener=opener, min_interval=0, tokens_per_minute=0
        ))
        out = ticket.submit("customer", "Order reference DEMO-87991. The delivery is late. Email test@sample.invalid.", "en")
        self.assertEqual(out.decision.action, Action.REVIEW_REQUIRED)
        self.assertEqual(out.failure_stage, "egress")
        self.assertEqual(opener.requests, [])

    def test_missing_order_never_builds_a_request(self):
        opener = FakeOpener()
        ticket = ticket_with_opener(opener)
        out = ticket.submit("customer", "The delivery is late.", "en")
        self.assertEqual(out.decision.action, Action.NEED_INFO)
        self.assertEqual(opener.requests, [])
        self.assertIsNone(out.draft_request)

    def test_unsafe_output_cannot_be_restored(self):
        mutations = (
            lambda req, res: {**res, "reply": "No confirmed placeholder."},
            lambda req, res: {**res, "reply": res["reply"] + " Another order DEMO-88888."},
            lambda req, res: {**res, "reply": res["reply"] + " [CASE_REF_foreign_0001]"},
            lambda req, res: {**res, "scope": "anothercase"},
            lambda req, res: {**res, "reply": res["reply"] + " test@example.invalid"},
            lambda req, res: {**res, "reply": res["reply"] + " 99887766"},
        )
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                opener = FakeOpener(mutate=mutate)
                out = ticket_with_opener(opener).submit("customer", "Order reference DEMO-87992. The delivery is late.", "en")
                self.assertEqual(out.decision.action, Action.REVIEW_REQUIRED)
                self.assertEqual(out.failure_stage, "restoration")
                self.assertIsNone(out.restored)

    def test_rate_limit_timeout_and_incomplete_response_fail_closed(self):
        for mode, code in (("timeout", "TIMEOUT"), ("quota", "RATE_LIMIT"), ("bad_json", "BAD_JSON"), ("truncated", "INCOMPLETE")):
            with self.subTest(mode=mode):
                opener = FakeOpener(mode=mode)
                out = ticket_with_opener(opener).submit("customer", "Order reference DEMO-87993. The delivery is late.", "en")
                self.assertEqual(out.decision.action, Action.REVIEW_REQUIRED)
                self.assertEqual(out.failure_code, code)
                self.assertIsNone(out.restored)
                self.assertEqual(len(opener.requests), 1)

    def test_offline_fixture_is_not_counted_as_external(self):
        out = TicketPreview(backend=TemplateFixtureBackend()).submit(
            "customer", "Order reference DEMO-87994. The delivery is late.", "en")
        self.assertEqual(out.decision.action, Action.READY)
        self.assertTrue(out.draft_attempted)
        self.assertFalse(out.external_attempted)

    def test_ten_safety_fixtures_execute(self):
        report = run_safety()
        self.assertEqual(report["cases"], 10)
        self.assertEqual(report["passes"], 10, report)
        self.assertEqual(report["live_external_calls"], 0)


if __name__ == "__main__":
    unittest.main()
