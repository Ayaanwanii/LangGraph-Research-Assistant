"""Search metadata first, then open a passage to obtain citable evidence."""
import json
import re
from pathlib import Path

CATALOG = Path(__file__).resolve().parents[1] / "data" / "sources.json"


STOP_WORDS = frozenset("a an and are as at be by for from how in is it of on or that the to which with".split())


def tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.casefold())) - STOP_WORDS


class Catalog:
    def __init__(self, path=CATALOG):
        records = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(records, list):
            raise ValueError("The source catalog must be a JSON list.")
        # Validate before retrieval so a bad record cannot break a later turn.
        for number, record in enumerate(records, 1):
            if not isinstance(record, dict):
                raise ValueError(f"Source {number} must be a JSON object.")
            for key in ("id", "title", "section", "url", "keywords", "passage"):
                value = record.get(key)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"Source {number} needs a nonempty {key} string.")
        self.records = {record["id"]: record for record in records}
        if len(self.records) != len(records):
            raise ValueError("Each passage must have a unique ID.")

    def search_sources(self, query, limit=3):
        terms = tokens(query)
        ranked = []
        for item in self.records.values():
            score = len(terms & tokens(item["keywords"]))
            score += len(terms & tokens(item["title"] + " " + item["section"]))
            if score:
                ranked.append((-score, item["id"]))
        # A single shared product name should not swamp a specific subject match.
        best_score = -min(ranked)[0] if ranked else 0
        relevant = sorted(pair for pair in ranked if -pair[0] * 2 >= best_score)
        return [
            {key: self.records[pid][key] for key in ("id", "title", "section")}
            for _, pid in relevant[:limit]
        ]

    def read_passage(self, passage_id):
        if passage_id not in self.records:
            return {"error": "unknown_passage"}
        return {"record": self.records[passage_id]}
