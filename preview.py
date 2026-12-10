"""Replay a fictional ticket through the same application logic as Streamlit."""

import argparse
import json
import sys

from gateway.pilot import SAMPLE_TURNS, TicketPreview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", choices=SAMPLE_TURNS, default="en")
    parser.add_argument("--model-dir", help="On-disk Qwen3 base model")
    parser.add_argument("--adapter-dir", help="Optional on-disk PEFT adapter")
    args = parser.parse_args()
    if args.adapter_dir and not args.model_dir:
        parser.error("--adapter-dir requires --model-dir")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.model_dir:
        from gateway.contextual import ContextualAnalyzer, LocalQwen

        model = LocalQwen(args.model_dir, args.adapter_dir)
        ticket = TicketPreview(ContextualAnalyzer(model.generate), model.token_count)
        print("Local Qwen hybrid preview | Template replies | Fictional inputs")
    else:
        ticket = TicketPreview()
        print("Offline rules preview | Fictional inputs")
    for role, text in SAMPLE_TURNS[args.language]:
        result = ticket.submit(role, text, args.language)
        decision = result.decision
        print(json.dumps({
            "role": role,
            "input": text,
            "action": decision.action.value,
            "question": decision.question,
            "reason": decision.reason,
            "active_placeholder": (decision.protected_payload or {}).get("order_ref_token"),
            "protected_message": result.masked_message,
            "protected_reply": result.protected_reply,
            "local_reply": result.restored["reply"] if result.restored else None,
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
