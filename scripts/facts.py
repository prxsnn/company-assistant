"""Small measures that several scripts share. None of them asks a language model."""

from math import comb

from company_assistant.lexical import Lexical
from company_assistant.text import terms

ENOUGH = 0.7


def in_view(index: Lexical, question: str, facts: list[str], text: str) -> list[bool]:
    """For each fact of an answer: do enough of its words stand in the text?

    Rare words count more, and words of the question do not count. 70% of the weight is enough. A fact
    that is worded very differently is missed, so this is a careful count.
    """
    asked, there, out = terms(question), terms(text), []
    for fact in facts:
        worth = {t: index.rarity(t) for t in terms(fact) if t not in asked}
        if worth:  # a fact that only repeats the question says nothing
            out.append(
                sum(v for t, v in worth.items() if t in there) >= ENOUGH * sum(worth.values())
            )
    return out


def sign_test(better: int, worse: int) -> float:
    """McNemar's exact test: how likely is a split at least this uneven if the change did nothing?"""
    n, k = better + worse, min(better, worse)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
