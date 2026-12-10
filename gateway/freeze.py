"""Read and verify the actual GitHub annotation commit before optimization."""

import base64
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


FILES = (
    "benchmark/golden_draft.jsonl", "benchmark/golden_test_plan.json",
    "benchmark/fictional_policy.json", "benchmark/review_log.tsv",
    "benchmark/review_protocol.json", "benchmark/review_revisions.json", "gateway/scoring.py",
)


def get_github(path, token):
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
               "User-Agent": "nlp-gateway-course-project"}
    if token:
        headers["Authorization"] = "Bearer " + token
    request = Request("https://api.github.com/" + path, headers=headers)
    with urlopen(request, timeout=45) as response:
        return json.load(response)


def verify_remote(repository, commit, directory, token=None):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository or ""):
        raise ValueError("Specify the GitHub repository as owner/name")
    if not re.fullmatch(r"[0-9a-f]{40}", commit or ""):
        raise ValueError("Specify the full GitHub revision for the reviewed benchmark")
    if any(part in {".", ".."} for part in repository.split("/")):
        raise ValueError("Invalid repository")
    prefix = "repos/" + repository
    meta = get_github(prefix + "/commits/" + commit, token)
    if meta.get("sha") != commit:
        raise ValueError("GitHub returned a different commit")
    directory = Path(directory)
    digest = {}
    for filename in FILES:
        path = prefix + "/contents/" + quote(filename) + "?" + urlencode({"ref": commit})
        data = get_github(path, token)
        if data.get("encoding") != "base64" or data.get("type") != "file":
            raise ValueError("Expected a committed regular file: " + filename)
        content = base64.b64decode(data["content"])
        file = directory / filename
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(content)
        digest[filename] = hashlib.sha256(content).hexdigest()

    # Use the checked evaluator's local audit and fingerprint verifier.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark"))
    from review_status import load_review
    report, accepted, pending = load_review(directory / "benchmark")
    if pending or accepted != report["cases"]:
        raise ValueError(f"Golden benchmark reviews incomplete: {accepted}/{report['cases']}")
    cases = [json.loads(line) for line in (directory / FILES[0]).read_bytes().splitlines() if line.strip()]
    return cases, {
        "repository": repository, "commit": commit,
        "commit_url": "https://github.com/" + repository + "/commit/" + commit,
        "github_committer_date": meta["commit"]["committer"]["date"],
        "accepted_cases": accepted, "cases": report["cases"], "input_turns": report["input_turns"],
        "minimum_reviewers_before_training": report["minimum_reviewers_before_training"],
        "planned_team_reviewers": report["planned_team_reviewers"],
        "second_review_status": report["second_review_status"],
        "files_sha256": digest,
    }
