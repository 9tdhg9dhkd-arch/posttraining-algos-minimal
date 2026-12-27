"""Two-Stage Train-Eval Decontamination (Token n-gram Recall + LCS Verification).

Stage 1 (Fast Recall): Builds an inverted index of token n-grams (e.g. 24-gram) over
benchmark / evaluation items to recall suspicious training samples in O(L) time.

Stage 2 (Exact Confirmation): Runs exact Longest Common Substring (token-level LCS)
between each recalled training sample and its candidate eval matches to suppress
boilerplate false positives and measure true overlap.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]")


def tokenize(text: str) -> list[str]:
    """Whitespace-insensitive identifier/operator tokenizer suitable for code & technical text."""
    return _TOKEN_RE.findall(text.lower())


def longest_common_contiguous_tokens(seq_a: list[str], seq_b: list[str]) -> int:
    """Return length of the longest contiguous matching token span between seq_a and seq_b."""
    if not seq_a or not seq_b:
        return 0
    # Keep DP array over the shorter sequence for O(min(M, N)) memory
    if len(seq_a) < len(seq_b):
        short, long = seq_a, seq_b
    else:
        short, long = seq_b, seq_a

    prev = [0] * (len(short) + 1)
    best = 0
    for tok_l in long:
        curr = [0] * (len(short) + 1)
        for j, tok_s in enumerate(short, start=1):
            if tok_l == tok_s:
                val = prev[j - 1] + 1
                curr[j] = val
                if val > best:
                    best = val
        prev = curr
    return best


def _ngram_digest(tokens: list[str], start: int, n: int) -> bytes:
    joined = "\x1f".join(tokens[start : start + n]).encode("utf-8")
    return hashlib.blake2b(joined, digest_size=8).digest()


@dataclass
class ContaminationHit:
    train_id: str
    eval_id: str
    matched_ngrams: int
    lcs_tokens: int


class TwoStageDecontaminator:
    """Inverted n-gram index + exact token LCS verifier."""

    def __init__(self, ngram_size: int = 24, min_lcs_tokens: int = 24) -> None:
        if ngram_size < 1 or min_lcs_tokens < 1:
            raise ValueError("ngram_size and min_lcs_tokens must be >= 1")
        self.ngram_size = ngram_size
        self.min_lcs_tokens = min_lcs_tokens
        self._eval_tokens: dict[str, list[str]] = {}
        self._index: dict[bytes, set[str]] = defaultdict(set)

    def index_eval_corpus(self, eval_docs: dict[str, str]) -> int:
        """Index benchmark documents and return total indexed n-gram keys."""
        for doc_id, text in eval_docs.items():
            toks = tokenize(text)
            self._eval_tokens[doc_id] = toks
            n = self.ngram_size
            for i in range(max(0, len(toks) - n + 1)):
                self._index[_ngram_digest(toks, i, n)].add(doc_id)
        return len(self._index)

    def check_sample(self, train_id: str, text: str) -> list[ContaminationHit]:
        """Return confirmed contamination hits for a single training sample."""
        toks = tokenize(text)
        n = self.ngram_size
        candidate_counts: dict[str, int] = defaultdict(int)
        for i in range(max(0, len(toks) - n + 1)):
            digest = _ngram_digest(toks, i, n)
            if digest in self._index:
                for eval_id in self._index[digest]:
                    candidate_counts[eval_id] += 1

        hits: list[ContaminationHit] = []
        for eval_id, count in candidate_counts.items():
            lcs_len = longest_common_contiguous_tokens(toks, self._eval_tokens[eval_id])
            if lcs_len >= self.min_lcs_tokens:
                hits.append(ContaminationHit(train_id, eval_id, count, lcs_len))
        hits.sort(key=lambda h: h.lcs_tokens, reverse=True)
        return hits

    def scan_training_corpus(self, train_docs: dict[str, str]) -> dict:
        """Scan a training dictionary and summarize contamination metrics."""
        contaminated_ids: list[str] = []
        all_hits: list[ContaminationHit] = []
        for tid, text in train_docs.items():
            hits = self.check_sample(tid, text)
            if hits:
                contaminated_ids.append(tid)
                all_hits.extend(hits)
        total = max(len(train_docs), 1)
        return {
            "total_train_samples": len(train_docs),
            "contaminated_count": len(contaminated_ids),
            "contamination_rate": len(contaminated_ids) / total,
            "contaminated_ids": contaminated_ids,
            "hits": all_hits,
        }
