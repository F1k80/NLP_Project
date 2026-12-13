"""Run the live integration smoke or resumable full-system replay on Kaggle/local GPU."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import secrets
import subprocess
import sys
import time
import venv
from zipfile import ZipFile, ZIP_DEFLATED

from gateway.baselines import PrecomputedBaseline
from gateway.contextual import ContextualAnalyzer
from gateway.core import Span
from gateway.drafting import GROQ_MODEL, GroqDraftBackend, TemplateFixtureBackend
from gateway.freeze import FILES as FROZEN_FILES
from gateway.pilot import SAMPLE_TURNS, TicketPreview, find_spans, resolve_turn
from gateway.safety import run_safety
from gateway.system_eval import CONDITIONS, EvaluationPaused, replay_case, summarize, write_blinded_review

ROOT = Path(__file__).resolve().parent
RECEIPT = ROOT / "verification/freeze_receipt.json"
SAFETY_SPEC = ROOT / "config/safety_cases.json"
DEV_RECORD = ROOT / "data/readiness_dev.json"
CODE_FILES = (
    "gateway/__init__.py", "gateway/core.py", "gateway/pilot.py", "gateway/contextual.py", "gateway/drafting.py",
    "gateway/baselines.py", "gateway/system_eval.py", "gateway/safety.py", "gateway/scoring.py",
    "gateway/extraction_eval.py", "gateway/freeze.py", "evaluate_system.py", "extract_baseline.py",
    "requirements-model.txt", "requirements-baseline.txt", "config/safety_cases.json", "config/experiment_protocol.json",
    "data/readiness_dev.json", "verification/freeze_receipt.json",
)


def write_json(file, obj):
    file = Path(file)
    temporary = file.with_suffix(file.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(file)


def digest_file(path):
    digest = sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_trained_archive(training_zip, target):
    """Extract only verified frozen inputs and the trained adapter, not code/pickles."""
    expected = json.loads(RECEIPT.read_text(encoding="utf-8"))
    dev = json.loads(DEV_RECORD.read_text(encoding="utf-8"))
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    with ZipFile(training_zip) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names):
            raise ValueError("Duplicate archive member")
        report = json.loads(archive.read("training_report.json"))
        freeze = json.loads(archive.read("freeze_receipt.json"))
        if report.get("status") != "TRAINED" or int(report.get("training_steps", 0)) < 1:
            raise ValueError("A successfully trained adapter with optimizer updates is required")
        if (freeze["commit"] != expected["commit"] or freeze["files_sha256"] != expected["files_sha256"]
                or report["config"]["base_model"] != dev["model_id"]
                or report["config"]["base_revision"] != dev["model_revision"]):
            raise ValueError("The training archive does not match the verified freeze or base revision")
        allowed_adapter = {"adapter_model.safetensors", "adapter_config.json", "tokenizer.json",
                           "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
                           "chat_template.jinja", "vocab.json", "merges.txt", "README.md"}
        required = {"adapter/adapter_model.safetensors", "adapter/adapter_config.json",
                    *("frozen/" + name for name in FROZEN_FILES)}
        selected = required | {name for name in names if name.startswith("adapter/") and name.split("/")[-1] in allowed_adapter}
        if not required <= set(names):
            raise ValueError("Trained archive is missing an adapter or frozen benchmark file")
        for filename in sorted(selected):
            path = PurePosixPath(filename)
            if path.is_absolute() or ".." in path.parts or "\\" in filename:
                raise ValueError("Unsafe archive pathname")
            item = archive.getinfo(filename)
            if item.file_size > 300_000_000 or item.is_dir():
                raise ValueError("Unexpected archive member size/type")
            destination = target / filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            # Extraction writes a regular file even if archive metadata is unusual.
            with archive.open(item) as source, destination.open("wb") as output:
                import shutil
                shutil.copyfileobj(source, output)
    for filename, digest in expected["files_sha256"].items():
        if digest_file(target / "frozen" / filename) != digest:
            raise ValueError("Frozen training archive checksum mismatch: " + filename)
    return report, target / "adapter", target / "frozen"


def baseline_isolated(frozen, run_dir):
    output = Path(run_dir) / "condition_E_predictions.json"
    if output.exists():
        return output
    # Separate dependencies protect the pinned Qwen/PEFT installation.
    env_dir = Path(run_dir).parent / "nlp_gateway_baseline_env"
    python = env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.exists():
        venv.EnvBuilder(with_pip=True, system_site_packages=True).create(env_dir)
    env = {k: v for k, v in os.environ.items() if k not in
           {"GROQ_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "KAGGLE_KEY"}}
    env["CAMELTOOLS_DATA"] = str(env_dir / "camel_data")
    env["TOKENIZERS_PARALLELISM"] = "false"
    camel = env_dir / ("Scripts/camel_data.exe" if os.name == "nt" else "bin/camel_data")
    commands = [
        [str(python), "-m", "pip", "install", "-q", "-r", str(ROOT / "requirements-baseline.txt")],
        [str(python), "-m", "spacy", "download", "en_core_web_sm-3.8.0", "--direct"],
        [str(camel), "-i", "ner-arabert"],
        [str(python), str(ROOT / "extract_baseline.py"), "--golden", str(frozen / "benchmark/golden_draft.jsonl"),
         "--expected-sha", digest_file(frozen / "benchmark/golden_draft.jsonl"), "--output", str(output)],
    ]
    log = Path(run_dir) / "baseline_setup.log"
    for command in commands:
        proc = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=2400)
        # The baseline sees only publicly released fictional texts, no credentials.
        with log.open("a", encoding="utf-8") as file:
            file.write(f"Step returncode={proc.returncode}\n{proc.stdout[-6000:]}\n{proc.stderr[-6000:]}\n")
        if proc.returncode:
            raise RuntimeError("Condition E setup or prediction failed; see baseline_setup.log")
    if not output.exists():
        raise RuntimeError("Condition E did not produce predictions")
    return output


def backend_for(mode, api_key=None):
    if mode == "groq":
        return GroqDraftBackend(api_key)
    if mode == "fixture":
        return TemplateFixtureBackend()
    raise ValueError("Mode must be groq or fixture")


def analyzer_for(model, condition, language, baseline=None, case=None):
    def generator(system, payload, *, extraction):
        return model.generate(system, payload, extraction=extraction,
                              use_adapter=condition == "C" and extraction)
    if condition in {"C", "D"}:
        return ContextualAnalyzer(generator)
    if condition == "F":
        return ContextualAnalyzer(generator, detector=find_spans)
    if condition == "E":
        if baseline is None:
            raise ValueError("Condition E requires actual measured recognizer predictions")
        return ContextualAnalyzer(generator, detector=baseline.detector(language))
    if condition == "O":
        if case is None:
            raise ValueError("Named oracle requires a frozen case")
        by_text = {t["text"]: tuple(Span(item["start"], item["end"], item["label"], item["text"])
                                      for item in t["gold_spans"]) for t in case["turns"]}
        return ContextualAnalyzer(generator, detector=lambda text, known: by_text[text])
    raise ValueError("Unknown condition")


def smoke(model, backend, policy_path, mode, *, connector_probes=True):
    """Development examples only; no golden test outcomes used for tuning."""
    traces = []
    # Prioritize both end-to-end workflows when the hosted quota is limited.
    paths = ("adapted_hybrid", "connector_probe_rules") if connector_probes else ("adapted_hybrid",)
    for path in paths:
        for language, turns in SAMPLE_TURNS.items():
            ticket = TicketPreview(
                analyzer_for(model, "C", language) if path == "adapted_hybrid" else
                resolve_turn,
                model.token_count, backend=backend, policy_path=policy_path,
            )
            observations = []
            for index, (role, text) in enumerate(turns):
                result = ticket.submit(role, text, language)
                decision = result.decision
                observations.append({
                    "turn_index": index + 1, "role": role, "input": text,
                    "expected_action": "NEED_INFO" if index == 0 else "READY",
                    "observed_action": decision.action.value, "reason": decision.reason,
                    "question": decision.question, "protected_message": result.masked_message,
                    "detected_spans": [{"start": span.start, "end": span.end, "label": span.label}
                                       for span in result.spans],
                    "draft_request": result.draft_request, "protected_reply": result.protected_reply,
                    "restored": result.restored, "external_attempted": result.external_attempted,
                    "failure_stage": result.failure_stage, "failure_code": result.failure_code,
                    "local_seconds": result.local_seconds, "draft_seconds": result.draft_seconds,
                    "usage": result.usage or {},
                })
                if result.failure_code in {"AUTH", "RATE_LIMIT", "MISSING_KEY", "LOCAL_BUDGET"}:
                    break
            passes = sum(t["expected_action"] == t["observed_action"] and
                         (t["observed_action"] != "READY" or t["restored"] is not None) for t in observations)
            traces.append({"language": language, "path": path, "turns": observations,
                           "expected_turns": len(turns), "passing_turns": passes,
                           "thread_pass": passes == len(turns) and len(observations) == len(turns)})
            if observations and observations[-1].get("failure_code") in {"AUTH", "RATE_LIMIT", "MISSING_KEY"}:
                return {"status": "BLOCKED_ENDPOINT", "mode": mode, "traces": traces}
    return {"status": "COMPLETED", "mode": mode, "traces": traces,
            "note": "Only development examples were used."}


def load_traces(folder, cases):
    expected = {case["case_id"]: len(case["turns"]) for case in cases}
    results = {}
    for condition in CONDITIONS:
        path = Path(folder) / f"trace_{condition}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []
        ids = [row["case_id"] for row in rows]
        if len(set(ids)) != len(ids) or any(case_id not in expected for case_id in ids):
            raise ValueError("Invalid or duplicate completed case in checkpoint")
        if any(row["condition"] != condition or len(row["turns"]) != expected[row["case_id"]] for row in rows):
            raise ValueError("Partial case in completed trace checkpoint")
        results[condition] = rows
    return results


def write_progress(run_dir, status, traces, cases, mode, policy, salt):
    summary = summarize(traces, mode)
    summary["total_expected_cases_per_condition"] = len(cases)
    summary["completed_cases"] = {key: len(value) for key, value in traces.items() if value}
    summary["requested_stage"] = status.get("stage")
    write_json(run_dir / "comparison_summary.json", summary)
    status["completed_cases"] = summary["completed_cases"]
    if mode == "groq" and any(traces.values()):
        status["blinded_review_rows"] = write_blinded_review(run_dir, traces, cases, policy, salt)
    write_json(run_dir / "run_status.json", status)


def package_output(run_dir):
    run_dir = Path(run_dir)
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    filename = run_dir.parent / ("nlp_gateway_system_" + tag + ".zip")
    with ZipFile(filename, "w", compression=ZIP_DEFLATED) as archive:
        for file in sorted(run_dir.rglob("*")):
            if file.is_file() and file.suffix in {".json", ".jsonl", ".tsv", ".log", ".txt"}:
                archive.write(file, file.relative_to(run_dir))
    print("Download", filename, flush=True)
    return filename


def evaluate_workflow(training_zip, run_dir, *, stage="smoke", mode="groq", api_key=None,
                      conditions=("C", "D", "F", "E"), baseline_path=None, prepare_e=True,
                      hosted_token_budget=170_000, max_cases=None):
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    status = {"status": "STARTED", "stage": stage, "mode": mode, "requested_conditions": list(conditions)}
    write_json(run_dir / "run_status.json", status)
    try:
        if stage not in {"smoke", "full"}:
            raise ValueError("Stage must be smoke or full")
        if not conditions or len(set(conditions)) != len(conditions) or any(c not in CONDITIONS for c in conditions):
            raise ValueError("Select distinct declared evaluation conditions")
        if hosted_token_budget <= 0 or (max_cases is not None and max_cases <= 0):
            raise ValueError("Token and case limits must be positive")
        report, adapter, frozen = prepare_trained_archive(training_zip, run_dir.parent / "nlp_gateway_eval_input")
        config = {
            "benchmark_commit": json.loads(RECEIPT.read_text())["commit"],
            "golden_sha256": digest_file(frozen / "benchmark/golden_draft.jsonl"),
            "policy_sha256": digest_file(frozen / "benchmark/fictional_policy.json"),
            "adapter_sha256": digest_file(adapter / "adapter_model.safetensors"),
            "base_model": report["config"]["base_model"],
            "base_revision": report["config"]["base_revision"],
            "mode": mode, "hosted_model": GROQ_MODEL if mode == "groq" else None,
            "code_sha256": {f: digest_file(ROOT / f) for f in CODE_FILES},
            "safety_spec_sha256": digest_file(SAFETY_SPEC),
        }
        config_path = run_dir / "run_config.json"
        if config_path.exists():
            previous = json.loads(config_path.read_text(encoding="utf-8"))
            salt = previous.pop("blinding_salt")
            if previous != config:
                raise ValueError("Cannot resume using changed model, policy, endpoint, benchmark or code")
        else:
            salt = secrets.token_hex(16)
            write_json(config_path, {**config, "blinding_salt": salt})
        cases = [json.loads(line) for line in (frozen / "benchmark/golden_draft.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        policy_path = frozen / "benchmark/fictional_policy.json"
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        backend = backend_for(mode, api_key)

        # Baseline E is isolated from the main model packages and is only run
        # for the requested full replay. A missing E model is reported, never substituted.
        baseline = None
        blocked = {}
        if stage == "full" and "E" in conditions:
            try:
                path = Path(baseline_path) if baseline_path else (
                    baseline_isolated(frozen, run_dir) if prepare_e else run_dir / "condition_E_predictions.json"
                )
                baseline = PrecomputedBaseline(path, cases, config["golden_sha256"])
                write_json(run_dir / "condition_E_recognizers.json", baseline.info)
            except Exception as exc:
                blocked["E"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        from huggingface_hub import snapshot_download
        from gateway.contextual import LocalQwen
        import torch
        directory = snapshot_download(
            repo_id=config["base_model"], revision=config["base_revision"], token=False,
            allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "*.model"],
        )
        model = LocalQwen(directory, adapter)
        status["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(0)
        development_path = run_dir / "development_smoke.json"
        development = json.loads(development_path.read_text(encoding="utf-8")) if development_path.exists() else {}
        if stage == "smoke" or development.get("status") != "COMPLETED":
            development = smoke(model, backend, policy_path, mode, connector_probes=(stage == "smoke"))
            write_json(development_path, development)
        status["development_status"] = development["status"]
        status["development_threads"] = [{"language": t["language"], "path": t["path"], "thread_pass": t["thread_pass"]}
                                           for t in development["traces"]]
        if stage == "smoke" or development["status"] == "BLOCKED_ENDPOINT":
            status["status"] = development["status"]
            status["golden_cases_evaluated"] = 0
        else:
            traces = load_traces(run_dir, cases)
            status["blocked_conditions"] = blocked
            if not (run_dir / "safety_report.json").exists():
                write_json(run_dir / "safety_report.json", run_safety(
                    analyzer=analyzer_for(model, "C", "en"), token_counter=model.token_count,
                ))
            paused = False
            for condition in conditions:
                if condition in blocked:
                    continue
                done = {trace["case_id"] for trace in traces[condition]}
                remaining = [case for case in cases if case["case_id"] not in done]
                if max_cases is not None:
                    remaining = remaining[:max_cases]
                for case in remaining:
                    if mode == "groq" and backend.total_tokens >= hosted_token_budget:
                        status["status"] = "PAUSED_FREE_TIER_BUDGET"
                        paused = True
                        break
                    try:
                        trace = replay_case(
                            case, analyzer_for(model, condition, case["language"], baseline, case),
                            model.token_count, backend, condition, policy_path=policy_path,
                        )
                    except EvaluationPaused as exc:
                        status["status"] = "PAUSED_ENDPOINT_" + exc.code
                        write_json(run_dir / "interrupted_case.json", exc.partial_case)
                        paused = True
                        break
                    path = run_dir / f"trace_{condition}.jsonl"
                    with path.open("a", encoding="utf-8") as file:
                        file.write(json.dumps(trace, ensure_ascii=False, separators=(",", ":")) + "\n")
                        file.flush()
                        os.fsync(file.fileno())
                    traces[condition].append(trace)
                    print(f"{condition}: {len(traces[condition])}/{len(cases)} complete cases", flush=True)
                    # Durable per-case traces permit exact resume after interruption.
                    if len(traces[condition]) % 10 == 0:
                        write_progress(run_dir, status, traces, cases, mode, policy, salt)
                if paused:
                    break
            if not paused:
                complete = all(len(traces[c]) == len(cases) for c in conditions)
                status["status"] = ("REPLAY_COMPLETE_REVIEW_PENDING" if mode == "groq" else "FIXTURE_REPLAY_COMPLETE") if complete else "PARTIAL_REPLAY"
            write_progress(run_dir, status, traces, cases, mode, policy, salt)
        status["backend_attempts_this_run"] = backend.invocations if mode == "groq" else 0
        status["hosted_tokens_this_run"] = getattr(backend, "total_tokens", 0) if mode == "groq" else 0
        if status["status"] in {"BLOCKED_ENDPOINT", "PAUSED_ENDPOINT_RATE_LIMIT"} and "retry_after_seconds" in backend.last_usage:
            status["retry_after_seconds"] = backend.last_usage["retry_after_seconds"]
        status["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated(0) / 2**30, 3) if torch.cuda.is_available() else None
        if sys.platform.startswith("linux"):
            import resource
            status["peak_process_ram_gib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 3)
    except KeyboardInterrupt:
        status["status"] = "PAUSED_MANUAL"
    except Exception as exc:
        # Errors from the connector are intentionally sanitized. Do not display
        # locals, raw traceback data, or credential-bearing requests.
        status["status"] = "BLOCKED"
        status["error"] = f"{type(exc).__name__}: {str(exc)[:600]}"
    finally:
        status["elapsed_seconds"] = round(time.perf_counter() - started, 2)
        write_json(run_dir / "run_status.json", status)
        return package_output(run_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-zip", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--stage", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--mode", choices=("groq", "fixture"), default="groq")
    parser.add_argument("--conditions", nargs="+", choices=tuple(CONDITIONS), default=["C", "D", "F", "E"])
    parser.add_argument("--baseline-predictions")
    parser.add_argument("--no-prepare-e", action="store_true")
    parser.add_argument("--hosted-token-budget", type=int, default=170_000)
    parser.add_argument("--max-cases", type=int)
    args = parser.parse_args()
    evaluate_workflow(
        args.training_zip, args.run_dir, stage=args.stage, mode=args.mode,
        conditions=tuple(args.conditions), baseline_path=args.baseline_predictions,
        prepare_e=not args.no_prepare_e, hosted_token_budget=args.hosted_token_budget,
        max_cases=args.max_cases,
    )


if __name__ == "__main__":
    main()
