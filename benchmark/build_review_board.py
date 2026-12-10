"""Create an offline human-review page with the exact draft fingerprints."""
import hashlib
import json
from pathlib import Path
import sys

from authoring import draft_hash

ROOT = Path(__file__).resolve().parent


def render():
    dataset = (ROOT / "golden_draft.jsonl").read_bytes()
    cases = [json.loads(line) for line in dataset.splitlines() if line.strip()]
    payload = {
        "sha256": hashlib.sha256(dataset).hexdigest(),
        "cases": [{**case, "fingerprint": draft_hash(case)} for case in cases],
    }
    serialized = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
    return (ROOT / "review_board_template.html").read_text(encoding="utf-8").replace("__DATA__", serialized)


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(render(), encoding="utf-8")
