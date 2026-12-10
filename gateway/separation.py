"""Check held-out separation without using benchmark labels as training targets."""

from collections import defaultdict
import re
import unicodedata

from .training_data import normalized


def words(text):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold(), flags=re.UNICODE)


def trigrams(text):
    tokens = words(text)
    if len(tokens) < 8:
        return set()
    return set(zip(tokens, tokens[1:], tokens[2:]))


class TextIndex:
    def __init__(self, items):
        self.exact = defaultdict(list)
        self.features = {}
        self.postings = defaultdict(set)
        for item_id, text in items:
            self.exact[normalized(text)].append(item_id)
            features = trigrams(text)
            self.features[item_id] = features
            for feature in features:
                self.postings[feature].add(item_id)

    def match(self, text, cutoff=0.85):
        identical = self.exact.get(normalized(text))
        if identical:
            return identical[0], "exact"
        features = trigrams(text)
        if not features:
            return None
        candidates = set().union(*(self.postings.get(feature, set()) for feature in features))
        for item_id in sorted(candidates):
            target = self.features[item_id]
            union = len(features | target)
            if union and len(features & target) / union >= cutoff:
                return item_id, "near"
        return None


def separate(rows, golden_cases, development_texts):
    held_out = [
        (f"{case['case_id']}/T{turn['turn_index']}", turn["text"])
        for case in golden_cases for turn in case["turns"]
    ]
    test_index = TextIndex(held_out)
    development_index = TextIndex(development_texts)
    excluded = {}
    matches = []
    for row in rows:
        match = test_index.match(row["text"])
        source = "golden"
        if match is None:
            match = development_index.match(row["text"])
            source = "development_fixture"
        if match:
            excluded[row["source_family"]] = source
            matches.append({"item": row["id"], "match": match[0], "kind": match[1], "against": source})
    remaining = [row for row in rows if row["source_family"] not in excluded]
    dev_index = TextIndex([(r["id"], r["text"]) for r in remaining if r["split"] == "dev"])
    for row in remaining:
        if row["split"] != "train":
            continue
        match = dev_index.match(row["text"])
        if match:
            excluded[row["source_family"]] = "development_partition"
            matches.append({"item": row["id"], "match": match[0], "kind": match[1], "against": "development_partition"})
    retained = [row for row in remaining if row["source_family"] not in excluded]
    return retained, {
        "algorithm": "Normalized exact match and word-trigram Jaccard >= 0.85 for texts of at least eight words",
        "items_before": len(rows), "items_after": len(retained),
        "excluded_families": len(excluded), "matches": matches,
    }
