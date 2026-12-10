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
    parser.add_argument("--draft-mode", choices=("offline", "groq"), default="offline",
                        help="Use the real hosted drafting service; requires GROQ_API_KEY and --model-dir")
    args = parser.parse_args()
    if args.adapter_dir and not args.model_dir:
        parser.error("--adapter-dir requires --model-dir")
    if args.draft_mode == "groq" and not args.model_dir:
        parser.error("Live hosted drafting requires the local contextual model")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.model_dir:
        from gateway.contextual import ContextualAnalyzer, LocalQwen

        model = LocalQwen(args.model_dir, args.adapter_dir)
        if args.draft_mode == "groq":
            from gateway.drafting import GroqDraftBackend
            backend = GroqDraftBackend()
        else:
            backend = None
        ticket = TicketPreview(ContextualAnalyzer(model.generate), model.token_count, backend=backend)
        print(f"Local Qwen hybrid | {'Live hosted drafting' if backend else 'Offline template replies'} | Fictional inputs")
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
            "external_attempted": result.external_attempted,
            "protected_request": result.draft_request,
            "protected_reply": result.protected_reply,
            "local_seconds": round(result.local_seconds, 3),
            "draft_seconds": round(result.draft_seconds, 3),
            "local_reply": result.restored["reply"] if result.restored else None,
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
