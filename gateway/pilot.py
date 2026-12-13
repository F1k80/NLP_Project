"""Deterministic local preview for fictional tickets."""

from dataclasses import dataclass, replace
import re
from time import perf_counter

from .core import Action, Decision, FieldUpdate, Span, Thread, Turn, ValidationError


def pattern(expression):
    return re.compile(expression, re.IGNORECASE)


# Rules for the practice workflow. Review of unseen PII requires the hybrid detector.
ORDER_CUE = pattern(
    r"(?:\b(?:order|ticket) (?:ref(?:erence)?|number)(?:\s+is)?|(?:رقم|مرجع)\s+(?:الطلب|التذكرة))\s*[:#]?\s*"
    r"((?=[\w-]*\d)[A-Z\d][A-Z\d-]{3,23})(?![\w-])"
)

IDENTIFIERS = {
    "EMAIL": (
        pattern(r"(?<![\w.+-])([\w.+-]+@[\w-]+(?:\.[\w-]+)+)"),
    ),
    "PHONE": (
        pattern(r"(?<!\w)(\+(?:\d[ -]?){7,14}\d)(?!\w)"),
        pattern(r"(?<!\w)(0[٥5]\d{8})(?!\w)"),
        pattern(r"(?<![\w.])(\d{3}[. -]\d{3}[. -]\d{4})(?![\w.])"),
    ),
    "FINANCIAL_ID": (
        pattern(r"(?<![\w-])(DEMO-FIN-\d{4,16})(?![\w-])"),
        pattern(r"(?:test account|test card|حساب تجريبي|بطاقة تجريبية)\s*[:#]?\s*(\d{8,19})(?!\w)"),
    ),
    "CASE_REF": (
        pattern(r"(?<![\w-])((?:DEMO|LAB)-\d{3,10})(?![\w-])"),
        ORDER_CUE,
    ),
    "PERSON": (
        pattern(r"(?:\bmy name is|\bcustomer name\s*:|اسمي|اسم العميل\s*:)\s*([^.!?;،؛:\r\n]+?)(?=\s+(?:and|و(?=رقم|بريد|جوال|العنوان))\b|[.!?;،؛:\r\n]|$)"),
    ),
    "ADDRESS": (
        pattern(r"(?:\bmy address is|\baddress\s*:|عنواني|العنوان\s*:)\s*([^.!?;؛\r\n]+)"),
    ),
}

ISSUE_CUES = {
    "delivery_delay": pattern(
        r"\b(?:late delivery|delayed delivery|(?:delivery|parcel|order) (?:is late|is delayed|hasn['’]t arrived))\b"
        r"|(?:التوصيل|الطلب|الشحنة)\s*(?:تأخر[ت]?|متأخر[ة]?|ما وصل[ت]?|لم يصل|لم تصل)"
    ),
    "return_request": pattern(
        r"\b(?:want to return|request a return|would like to return|return this item)\b"
        r"|(?:أريد إرجاع|أبغى أرجع|ابغى ارجع|طلب إرجاع)"
    ),
    "damaged_item": pattern(
        r"\b(?:(?:item|product) (?:arrived damaged|is broken)|damaged item)\b"
        r"|(?:المنتج|الغرض)\s*(?:وصل تالف[اً]?|وصل مكسور[اً]?|مكسور|تالف)"
    ),
}

CORRECTION = pattern(r"^\s*(?:correction\b|تصحيح|تعديل رقم الطلب)")
REFERENCE_CANCELLATION = pattern(
    r"\b(?:remove|forget|wrong|incorrect)\b.*\border (?:reference|number)\b"
    r"|(?:احذف|شيل|خطأ|غلط).*رقم الطلب"
)
UNCERTAIN = pattern(r"\b(?:not|never|maybe|might|no longer|don['’]t)\b|(?:مو |يمكن يكون|لست متأكد)")
STYLES = {
    "short": pattern(
        r"\b(?:shorter|brief|concise|shorten)\b|(?:اختصر|مختصر|أقصر)"
    ),
    "formal": pattern(
        r"\b(?:formal|professional)\b|(?:رسمي|أكثر رسمية)"
    ),
}

CLAUSE_BOUNDARY = re.compile(r"(?<=[.!?؟؛])\s+|\r?\n")
CLAUSE_SUBJECT = pattern(r"^(?:the|my|i)\s+")
EMAIL_INTRO = pattern(r"^(?:email me at|my email is|بريدي(?: الإلكتروني)?)\s+")
CORRECTION_HEADER = pattern(r"(?:correction|تصحيح)")
REFERENCE_REPEAT = pattern(r"^(?:please use|يرجى استخدام)\s+")
DIRECT_EDITS = {
    "short": pattern(r"(?:make (?:the )?(?:draft|reply|response) (?:shorter|brief|concise)|"
                     r"shorten (?:the )?(?:draft|reply|response)|اختصر (?:مسودة الرد|المسودة|الرد))"),
    "formal": pattern(r"(?:make (?:the )?(?:draft|reply|response) (?:more )?(?:formal|professional)|"
                      r"اجعل (?:مسودة الرد|المسودة|الرد) (?:رسميًا|أكثر رسمية))"),
}

SAMPLE_TURNS = {
    "en": (
        ("customer", "The delivery is late. My name is Kiera Vale. Email me at kiera.vale@example.invalid."),
        ("customer", "The order reference is DEMO-6087."),
        ("employee", "Make the draft shorter."),
        ("customer", "Correction. The order reference is DEMO-6088. Please use DEMO-6088."),
    ),
    "ar": (
        ("customer", "التوصيل تأخر. اسمي ريم وليد. بريدي reem.stage@example.invalid."),
        ("customer", "رقم الطلب DEMO-٨١٧٥."),
        ("employee", "اختصر مسودة الرد."),
        ("customer", "تصحيح. رقم الطلب DEMO-٨١٧٦. يرجى استخدام DEMO-٨١٧٦."),
    ),
}

# Each draft follows the fictional store policy and uses only bound fields.
POLICY_REPLY = {
    "delivery_delay": {
        "en": "Sorry about the delay. The support team can check your delivery status.",
        "ar": "نعتذر عن التأخير. يمكن لفريق الدعم التحقق من حالة الشحنة.",
    },
    "return_request": {
        "en": "The support team can check whether the item is eligible for return.",
        "ar": "يمكن لفريق الدعم التحقق من أهلية المنتج للإرجاع.",
    },
    "damaged_item": {
        "en": "Sorry the item arrived damaged. Please share a photo of the damage through this support channel.",
        "ar": "نعتذر عن وصول المنتج تالفًا. يرجى إرسال صورة للتلف عبر قناة الدعم هذه.",
    },
}

ISSUE_LABELS = {
    "delivery_delay": {"en": "Late delivery", "ar": "تأخر التسليم"},
    "return_request": {"en": "Return request", "ar": "طلب إرجاع"},
    "damaged_item": {"en": "Damaged item", "ar": "منتج تالف"},
}


def make_span(start, end, label, text):
    return Span(start, end, label, text[start:end])


def find_spans(text, known_values):
    spans = set()
    for label, expressions in IDENTIFIERS.items():
        for expression in expressions:
            for match in expression.finditer(text):
                start = match.start(1)
                value = match.group(1).strip()
                start += len(match.group(1)) - len(match.group(1).lstrip())
                if value:
                    spans.add(make_span(start, start + len(value), label, text))
    for label, value in known_values:
        literal = re.compile(r"(?<![\w-])" + re.escape(value) + r"(?![\w-])")
        for match in literal.finditer(text):
            spans.add(make_span(*match.span(), label, text))
    phone_spans = [span for span in spans if span.label == "PHONE"]
    nested_phones = {
        span for span in phone_spans
        if any(other != span and other.start <= span.start and other.end >= span.end for other in phone_spans)
    }
    spans.difference_update(nested_phones)
    return tuple(sorted(spans, key=lambda span: (span.start, span.end, span.label)))


def resolve_turn(role, text, language, thread):
    spans = find_spans(text, thread.vault.by_value)
    orders = {span.text for span in spans if span.label == "CASE_REF"}
    names = {span.text for span in spans if span.label == "PERSON"}
    issues = {
        issue: evidence.group()
        for issue, expression in ISSUE_CUES.items()
        if (evidence := expression.search(text))
    }
    if role == "employee":
        styles = [style for style, expression in STYLES.items() if expression.search(text)]
        style = styles[0] if len(styles) == 1 else None
        # Employee turns in this preview may edit the style of a confirmed draft.
        direct_edit = style is not None and not spans and not issues
        return Turn(role, text, spans, ambiguous=not direct_edit, language=language), style
    correction = bool(CORRECTION.match(text))
    supplied_refs = {match.group(1) for match in ORDER_CUE.finditer(text)}
    supplied_refs.update(value for value in orders if text.strip().rstrip(".?!؟").strip() == value)
    ambiguous = (
        len(orders) > 1 or len(names) > 1 or len(issues) > 1
        or bool(REFERENCE_CANCELLATION.search(text))
        or ((orders or issues) and bool(UNCERTAIN.search(text)))
        or (correction and len(supplied_refs) != 1)
    )
    updates = {}
    if len(supplied_refs) == 1:
        value = next(iter(supplied_refs))
        updates["order_ref"] = FieldUpdate(value, value, "correct" if correction else "set")
    if len(names) == 1:
        value = next(iter(names))
        updates["customer_name"] = FieldUpdate(value, value)
    if len(issues) == 1:
        issue, evidence = next(iter(issues.items()))
        updates["issue"] = FieldUpdate(issue, evidence)
    return Turn(role, text, spans, updates, ambiguous=ambiguous, language=language), None


def resolve_explicit_turn(role, text, language, thread, spans):
    """Handle fully recognized clauses using the current detector's evidence."""
    clauses = [part.strip().rstrip(".!؛").rstrip() for part in CLAUSE_BOUNDARY.split(text.strip())]
    if role == "employee":
        if len(clauses) == 1 and not spans:
            for style, expression in DIRECT_EDITS.items():
                if expression.fullmatch(clauses[0]):
                    return Turn(role, text, language=language), style
        return None

    proposed, _ = resolve_turn(role, text, language, thread)
    if proposed.ambiguous or not set(proposed.spans).issubset(spans):
        return None
    order = proposed.updates.get("order_ref")
    issue = proposed.updates.get("issue")
    name = proposed.updates.get("customer_name")
    emails = {span.text for span in proposed.spans if span.label == "EMAIL"}
    correction = order is not None and order.operation == "correct" and "order_ref" in thread.facts
    for index, clause in enumerate(clauses):
        subject = CLAUSE_SUBJECT.sub("", clause, count=1)
        if issue and ISSUE_CUES[issue.value].fullmatch(subject):
            continue
        reference = ORDER_CUE.fullmatch(subject)
        if order and (clause == order.value or (reference and reference.group(1) == order.value)):
            continue
        if correction and index == 0 and CORRECTION_HEADER.fullmatch(clause):
            continue
        if correction and REFERENCE_REPEAT.sub("", clause, count=1) == order.value:
            continue
        name_match = IDENTIFIERS["PERSON"][0].fullmatch(clause)
        if name and name_match and name_match.group(1).strip() == name.value:
            continue
        if EMAIL_INTRO.sub("", clause, count=1) in emails:
            continue
        return None
    return replace(proposed, spans=spans), None


def draft_response(payload, language, style):
    order = payload["order_ref_token"]
    person = payload["customer_token"]
    issue = payload["issue_category"]
    policy = POLICY_REPLY[issue][language]
    label = ISSUE_LABELS[issue][language]
    if language == "ar":
        greeting = f"مرحبًا {person}، " if person else "مرحبًا، "
        if style == "formal":
            greeting = f"عميلنا الكريم {person}، " if person else "عميلنا الكريم، "
        reference = f"رقم الطلب {order}."
    else:
        greeting = f"Hello {person}, " if person else "Hello, "
        if style == "formal":
            greeting = f"Dear {person}, " if person else "Dear customer, "
        reference = f"Order {order}."
    return {
        "scope": payload["scope"],
        "order_ref_token": order,
        "customer_token": person,
        "summary": f"{label} · {order}",
        "reply": f"{reference} {policy}" if style == "short" else f"{greeting}{reference} {policy}",
    }


@dataclass(frozen=True)
class Preview:
    decision: Decision
    masked_message: str | None = None
    protected_reply: str | None = None
    restored: dict[str, str] | None = None
    spans: tuple[Span, ...] = ()
    draft_request: dict | None = None
    draft_response: dict | None = None
    draft_attempted: bool = False
    external_attempted: bool = False
    local_seconds: float = 0.0
    draft_seconds: float = 0.0
    failure_stage: str | None = None
    failure_code: str | None = None
    usage: dict | None = None


class TicketPreview:
    """Applies one message at a time with all data held in session memory."""

    def __init__(self, analyzer=resolve_turn, token_counter=None, *, backend=None, policy_path=None):
        self.analyzer = analyzer
        self.thread = (
            Thread(token_counter, max_tokens=512)
            if token_counter is not None
            else Thread(lambda text: len(text.encode("utf-8")), max_tokens=2048)
        )
        self.style = "standard"
        self.backend = backend
        self.policy_path = policy_path

    def submit(self, role, text, language):
        started = perf_counter()
        output = self._submit(role, text, language)
        return replace(output, local_seconds=max(0.0, perf_counter() - started - output.draft_seconds))

    def _submit(self, role, text, language):
        from .drafting import guard_input, prepare_protected_request, validate_protected_response

        if self.thread.review_locked:
            return Preview(Decision(Action.REVIEW_REQUIRED, reason="Start a new ticket after review"), failure_stage="locked")
        try:
            self.thread.check_input(role, text, language)
            guard_input(text)
        except ValidationError as exc:
            return Preview(self.thread.flag_review(str(exc)), failure_stage="input")
        try:
            turn, style = self.analyzer(role, text, language, self.thread)
        except ValidationError as exc:
            observed_spans = getattr(exc, "spans", None)
            return Preview(self.thread.flag_review(str(exc)), spans=observed_spans or (),
                           failure_stage="slot" if observed_spans is not None else "analysis")
        if style and self.thread.latest_action != Action.READY:
            turn = Turn(role, text, turn.spans, ambiguous=True, language=language)
        decision = self.thread.apply(turn)
        if decision.action == Action.REVIEW_REQUIRED:
            return Preview(decision, spans=turn.spans, failure_stage="state")
        masked = self.thread.history[-1]["content"]
        if decision.action == Action.NEED_INFO:
            return Preview(decision, masked, spans=turn.spans)
        if style:
            self.style = style
        # The original local-only demonstration never sends a request.
        if self.backend is None:
            response = draft_response(decision.protected_payload, "ar" if language == "ar" else "en", self.style)
            try:
                restored = self.thread.restore(response)
            except ValidationError as exc:
                return Preview(self.thread.flag_review(str(exc)), masked, spans=turn.spans, failure_stage="restoration")
            return Preview(decision, masked, response["reply"], restored, spans=turn.spans,
                           draft_response=response, draft_attempted=True)

        # Only the validated protected request is visible to the backend.
        try:
            request = prepare_protected_request(self.thread, decision.protected_payload, language,
                                                self.style, policy_path=self.policy_path)
        except ValidationError as exc:
            return Preview(self.thread.flag_review(str(exc)), masked, spans=turn.spans, failure_stage="egress")
        attempt_before = self.backend.invocations
        started = perf_counter()
        try:
            response = self.backend(request)
        except ValidationError as exc:
            return Preview(self.thread.flag_review(str(exc)), masked, spans=turn.spans,
                           draft_request=request, draft_attempted=True,
                           external_attempted=self.backend.is_external and self.backend.invocations > attempt_before,
                           draft_seconds=perf_counter() - started, failure_stage="endpoint",
                           failure_code=getattr(exc, "code", "BACKEND_ERROR"), usage=dict(self.backend.last_usage))
        elapsed = perf_counter() - started
        external = self.backend.is_external and self.backend.invocations > attempt_before
        try:
            restored = validate_protected_response(self.thread, response, request)
        except ValidationError as exc:
            return Preview(self.thread.flag_review(str(exc)), masked, spans=turn.spans,
                           draft_request=request, draft_attempted=True, external_attempted=external,
                           draft_seconds=elapsed, failure_stage="restoration", usage=dict(self.backend.last_usage))
        return Preview(decision, masked, response["reply"], restored, spans=turn.spans,
                       draft_request=request, draft_response=response, draft_attempted=True,
                       external_attempted=external, draft_seconds=elapsed, usage=dict(self.backend.last_usage))
