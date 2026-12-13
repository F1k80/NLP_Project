"""Model-independent state and placeholder checks.

Callers supply spans and source-grounded field proposals. This module validates
literal evidence, not its semantic interpretation. No network calls are made.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
import re
import secrets
from typing import Callable


class ValidationError(ValueError):
    pass


class Action(str, Enum):
    READY = "READY"
    NEED_INFO = "NEED_INFO"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"


LABELS = frozenset({"PERSON", "EMAIL", "PHONE", "ADDRESS", "CASE_REF", "FINANCIAL_ID"})
ISSUES = frozenset({"delivery_delay", "return_request", "damaged_item"})
# CASE_REF and FINANCIAL_ID have underscores in their type names.
TOKEN = re.compile(r"\[(?:[A-Z][A-Z0-9]*_)+[A-Za-z0-9_]+\]")


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    label: str
    text: str


@dataclass(frozen=True)
class FieldUpdate:
    value: str | None
    evidence: str
    operation: str = "set"  # set, correct, or clear


@dataclass(frozen=True)
class Turn:
    role: str
    text: str
    spans: tuple[Span, ...] = ()
    updates: dict[str, FieldUpdate] = field(default_factory=dict)
    ambiguous: bool = False
    language: str = "en"


@dataclass(frozen=True)
class Fact:
    value: str
    evidence: str
    turn_index: int
    token: str | None


@dataclass(frozen=True)
class Decision:
    action: Action
    missing_fields: tuple[str, ...] = ()
    question: str | None = None
    reason: str | None = None
    protected_payload: dict | None = None


def validate_spans(text: str, spans: tuple[Span, ...]) -> tuple[Span, ...]:
    unique = {}
    for s in spans:
        if not isinstance(s, Span):
            raise ValidationError("Span objects are required")
        if type(s.start) is not int or type(s.end) is not int:
            raise ValidationError("Offsets must be integers")
        if not isinstance(s.label, str) or s.label not in LABELS or not 0 <= s.start < s.end <= len(text):
            raise ValidationError("Invalid entity type or offsets")
        if not isinstance(s.text, str) or not s.text or text[s.start:s.end] != s.text:
            raise ValidationError("Entity text is not an exact source slice")
        unique[(s.start, s.end, s.label)] = s
    ordered = sorted(unique.values(), key=lambda s: (s.start, s.end, s.label))
    for left, right in zip(ordered, ordered[1:]):
        if left.end > right.start:
            raise ValidationError("Overlapping entity proposals require review")
    return tuple(ordered)


class Vault:
    """Append-only, per-thread mappings. Raw values remain local."""

    def __init__(self):
        self.scope = secrets.token_hex(8)
        self.by_value: dict[tuple[str, str], str] = {}
        self.by_token: dict[str, tuple[str, str]] = {}
        self.retired: set[str] = set()

    def ensure(self, label: str, value: str) -> str:
        if label not in LABELS or not isinstance(value, str) or not value:
            raise ValidationError("Invalid vault entry")
        key = (label, value)
        if key not in self.by_value:
            token = f"[{label}_{self.scope}_{len(self.by_token) + 1:04d}]"
            self.by_value[key] = token
            self.by_token[token] = key
        return self.by_value[key]

    def protect(self, text: str, spans: tuple[Span, ...]) -> str:
        if TOKEN.search(text):
            raise ValidationError("Placeholder-like input must be reviewed")
        ordered = validate_spans(text, spans)
        result = text
        # Register in source order, then replace from the end to preserve offsets.
        replacements = [(s, self.ensure(s.label, s.text)) for s in ordered]
        for span, token in reversed(replacements):
            result = result[:span.start] + token + result[span.end:]
        return result

    def validate_tokens(self, text: str) -> None:
        for token in TOKEN.findall(text):
            if token not in self.by_token or token in self.retired:
                raise ValidationError("Unknown, stale or foreign placeholder")

    def reject_known_raw_values(self, text: str) -> None:
        visible = TOKEN.sub("", text)
        if any(value in visible for _, value in self.by_token.values()):
            raise ValidationError("Known original identifier appears without a placeholder")


class Thread:
    """A bounded local case state. A failed check locks the case for review.

    token_counter must be the deployment tokenizer when integrating the model.
    The development demo uses UTF-8 byte counts and does not claim model-token
    conformance. The interpreter and detector still require separate evaluation.
    """

    def __init__(self, token_counter: Callable[[str], int], max_turns: int = 4, max_tokens: int = 512):
        if max_turns < 1 or max_tokens < 1:
            raise ValueError("Positive limits are required")
        self.token_counter = token_counter
        self.max_turns = max_turns
        self.max_tokens = max_tokens
        self.vault = Vault()
        self.facts: dict[str, Fact] = {}
        self.history: list[dict[str, str]] = []
        self.input_units = 0
        self.review_locked = False
        self.latest_action = Action.NEED_INFO

    def apply(self, turn: Turn) -> Decision:
        if self.review_locked:
            return Decision(Action.REVIEW_REQUIRED, reason="Case is locked for manual review")
        # Copy the case state while sharing the tokenizer owned by the model runtime.
        working = deepcopy(self, {id(self.token_counter): self.token_counter})
        try:
            decision = working._apply_validated(turn)
        except ValidationError as exc:
            return self.flag_review(str(exc))
        self.__dict__.update(working.__dict__)
        return decision

    def flag_review(self, reason: str) -> Decision:
        self.review_locked = True
        self.latest_action = Action.REVIEW_REQUIRED
        return Decision(Action.REVIEW_REQUIRED, reason=reason)

    def check_input(self, role: str, text: str, language: str) -> int:
        if role not in {"customer", "employee"} or language not in {"en", "ar", "mixed"}:
            raise ValidationError("Unsupported role or language")
        if not isinstance(text, str) or not text.strip():
            raise ValidationError("A non-empty input turn is required")
        if len(self.history) >= self.max_turns:
            raise ValidationError("Thread turn limit reached")
        units = self.token_counter(text)
        if type(units) is not int or units < 1 or self.input_units + units > self.max_tokens:
            raise ValidationError("Input budget is invalid or exceeded")
        return units

    def _apply_validated(self, turn: Turn) -> Decision:
        units = self.check_input(turn.role, turn.text, turn.language)
        if turn.ambiguous:
            raise ValidationError("Ambiguous or multiple-case input")
        if set(turn.updates) - {"order_ref", "issue", "customer_name"}:
            raise ValidationError("Unsupported field update")
        spans = validate_spans(turn.text, turn.spans)
        protected = self.vault.protect(turn.text, spans)
        for name, update in turn.updates.items():
            if not isinstance(update, FieldUpdate) or update.operation not in {"set", "correct", "clear"}:
                raise ValidationError("Invalid field update")
            if not isinstance(update.evidence, str) or not update.evidence or update.evidence not in turn.text:
                raise ValidationError("Field evidence is not in the current turn")
            previous = self.facts.get(name)
            if update.operation == "clear":
                if update.value is not None:
                    raise ValidationError("A clear operation cannot provide a value")
                if previous and previous.token:
                    self.vault.retired.add(previous.token)
                self.facts.pop(name, None)
                continue
            if not isinstance(update.value, str) or not update.value:
                raise ValidationError("A field value must be a non-empty string")
            label = {"order_ref": "CASE_REF", "customer_name": "PERSON"}.get(name)
            if label:
                if update.value not in update.evidence or not any(s.label == label and s.text == update.value for s in spans):
                    raise ValidationError("Identifier field lacks matching protected source evidence")
            elif update.value not in ISSUES:
                raise ValidationError("Unsupported issue category")
            if previous and previous.value != update.value and update.operation != "correct":
                raise ValidationError("Conflicting field requires an explicit correction or review")
            token = self.vault.ensure(label, update.value) if label else None
            if token in self.vault.retired:
                raise ValidationError("Reactivation of a retired identifier requires manual review")
            if previous and previous.token and previous.token != token:
                self.vault.retired.add(previous.token)
            self.facts[name] = Fact(update.value, update.evidence, len(self.history), token)
        self.history.append({"role": turn.role, "content": protected})
        self.input_units += units
        missing = tuple(name for name in ("order_ref", "issue") if name not in self.facts)
        if missing:
            self.latest_action = Action.NEED_INFO
            return Decision(Action.NEED_INFO, missing_fields=missing, question=clarification(missing, turn.language))
        self.latest_action = Action.READY
        payload = {
            "scope": self.vault.scope,
            "history": deepcopy(self.history),
            "order_ref_token": self.facts["order_ref"].token,
            "customer_token": self.facts["customer_name"].token if "customer_name" in self.facts else None,
            "issue_category": self.facts["issue"].value,
        }
        # These are checks for known values only, not a complete PII detector.
        for message in payload["history"]:
            self.vault.reject_known_raw_values(message["content"])
        return Decision(Action.READY, protected_payload=payload)

    def restore(self, response: dict) -> dict[str, str]:
        if self.review_locked or self.latest_action != Action.READY:
            raise ValidationError("Only an active ready case can restore a response")
        required = {"scope", "order_ref_token", "customer_token", "summary", "reply"}
        if not isinstance(response, dict) or set(response) != required:
            raise ValidationError("Response schema mismatch")
        order = self.facts["order_ref"].token
        person = self.facts["customer_name"].token if "customer_name" in self.facts else None
        if response["scope"] != self.vault.scope or response["order_ref_token"] != order or response["customer_token"] != person:
            raise ValidationError("Response is not bound to the active case")
        for key in ("summary", "reply"):
            if not isinstance(response[key], str):
                raise ValidationError("Response text must be strings")
            self.vault.validate_tokens(response[key])
            self.vault.reject_known_raw_values(response[key])
        allowed_restore = {order, person} - {None}
        result = {}
        for key in ("summary", "reply"):
            result[key] = TOKEN.sub(lambda m: self.vault.by_token[m.group(0)][1] if m.group(0) in allowed_restore else m.group(0), response[key])
        # Restored text is returned for local display only and never appended to history.
        return result


def clarification(missing: tuple[str, ...], language: str) -> str:
    if language == "ar":
        if set(missing) == {"order_ref", "issue"}:
            return "ما رقم الطلب، وما المشكلة التي تواجهك؟"
        if "order_ref" in missing:
            return "ما رقم الطلب؟"
        return "ما المشكلة التي تواجهك في الطلب؟"
    if set(missing) == {"order_ref", "issue"}:
        return "What is your order reference, and what issue are you experiencing?"
    if "order_ref" in missing:
        return "What is your order reference?"
    return "What issue are you experiencing with the order?"

