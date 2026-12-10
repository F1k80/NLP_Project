"""Synthetic engineering demo. No model, customer service or external API."""
import json
from gateway.core import Thread, Turn, Span, FieldUpdate


def span(text, value, label):
    index = text.index(value)
    return Span(index, index + len(value), label, value)


def run():
    # Byte units are a development-only stand-in. Production must use Qwen's tokenizer.
    thread = Thread(token_counter=lambda text: len(text.encode("utf-8")), max_tokens=512)
    turns = [
        Turn("customer", "My order is late.", updates={"issue": FieldUpdate("delivery_delay", "My order is late.")}),
    ]
    text = "My name is Lina and the order is DEMO-041."
    turns.append(Turn("customer", text, (span(text, "Lina", "PERSON"), span(text, "DEMO-041", "CASE_REF")),
                      {"customer_name": FieldUpdate("Lina", "My name is Lina"), "order_ref": FieldUpdate("DEMO-041", "the order is DEMO-041")}))
    turns.append(Turn("employee", "Make the draft shorter."))
    text = "Correction: the order is DEMO-042."
    turns.append(Turn("customer", text, (span(text, "DEMO-042", "CASE_REF"),), {"order_ref": FieldUpdate("DEMO-042", text, "correct")}))
    print("SYNTHETIC ENGINEERING DEMO — not model evaluation")
    for i, turn in enumerate(turns, 1):
        decision = thread.apply(turn)
        print(json.dumps({"turn": i, "action": decision.action.value, "missing_fields": decision.missing_fields, "question": decision.question}, ensure_ascii=False))
        if decision.protected_payload:
            payload = decision.protected_payload
            print("Protected active reference:", payload["order_ref_token"])
    print("External calls made: 0")


if __name__ == "__main__":
    run()
