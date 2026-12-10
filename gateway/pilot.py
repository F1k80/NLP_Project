"""Deterministic local preview for fictional tickets."""

from dataclasses import dataclass
import re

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


class TicketPreview:
    """Applies one message at a time with all data held in session memory."""

    def __init__(self, analyzer=resolve_turn, token_counter=None):
        self.analyzer = analyzer
        self.thread = (
            Thread(token_counter, max_tokens=512)
            if token_counter is not None
            else Thread(lambda text: len(text.encode("utf-8")), max_tokens=2048)
        )
        self.style = "standard"

    def submit(self, role, text, language):
        if self.thread.review_locked:
            return Preview(Decision(Action.REVIEW_REQUIRED, reason="Start a new ticket after review"))
        try:
            self.thread.check_input(role, text, language)
            turn, style = self.analyzer(role, text, language, self.thread)
        except ValidationError as exc:
            return Preview(self.thread.flag_review(str(exc)))
        if style and self.thread.latest_action != Action.READY:
            turn = Turn(role, text, turn.spans, ambiguous=True, language=language)
        decision = self.thread.apply(turn)
        if decision.action == Action.REVIEW_REQUIRED:
            return Preview(decision)
        masked = self.thread.history[-1]["content"]
        if decision.action == Action.NEED_INFO:
            return Preview(decision, masked)
        if style:
            self.style = style
        response = draft_response(decision.protected_payload, "ar" if language == "ar" else "en", self.style)
        try:
            restored = self.thread.restore(response)
        except ValidationError as exc:
            return Preview(self.thread.flag_review(str(exc)), masked)
        return Preview(decision, masked, response["reply"], restored)
