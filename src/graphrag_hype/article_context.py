import math
from collections import Counter

from graphrag_hype.context import WORD, PackedContext, assemble_compact_context
from graphrag_hype.dataset import Article
from graphrag_hype.retrieval import SearchHit

REPEATED_TERM_WEIGHT = 0.2
BOUNDARY_BONUS = 0.01


def tokenize_words(words: list[str]) -> list[list[str]]:
    return [WORD.findall(word.casefold()) for word in words]


def select_window(words: list[str], tokens: list[list[str]], weights: dict[str, float], budget: int) -> str:
    if len(words) <= budget:
        return " ".join(words)

    counts: Counter[str] = Counter()
    score = 0.0
    best_score = -1.0
    best_start = 0
    for end, current in enumerate(tokens):
        for term in current:
            if term in weights:
                counts[term] += 1
                if counts[term] == 1:
                    score += weights[term]
                elif counts[term] == 2:
                    score += weights[term] * REPEATED_TERM_WEIGHT
        start = end - budget + 1
        if start < 0:
            continue
        if start > 0:
            for term in tokens[start - 1]:
                if term in weights:
                    counts[term] -= 1
                    if counts[term] == 0:
                        score -= weights[term]
                    elif counts[term] == 1:
                        score -= weights[term] * REPEATED_TERM_WEIGHT
        at_boundary = start == 0 or words[start - 1].endswith((".", "!", "?"))
        window_score = score + BOUNDARY_BONUS * at_boundary
        if window_score > best_score + 0.000001:
            best_score = window_score
            best_start = start
    return " ".join(words[best_start:best_start + budget])


class ArticleWindows:
    def __init__(self, articles: list[Article]) -> None:
        from spacy.lang.en.stop_words import STOP_WORDS

        self.stop_words = STOP_WORDS
        self.articles = {}
        self.document_frequency: Counter[str] = Counter()
        for article in articles:
            words = article.body.split()
            tokens = tokenize_words(words)
            self.articles[article.url] = (words, tokens)
            self.document_frequency.update({term for word_terms in tokens for term in word_terms})

    def assemble(self, question: str, hits: list[SearchHit], budget: int) -> PackedContext:
        terms = set(WORD.findall(question.casefold())) - self.stop_words
        weights = {
            term: 1 + math.log((len(self.articles) + 1) / (self.document_frequency[term] + 1))
            for term in terms
        }

        def find_excerpt(hit: SearchHit, allowance: int) -> str:
            words, tokens = self.articles[hit.chunk.url]
            return select_window(words, tokens, weights, allowance)

        return assemble_compact_context(hits, budget, find_excerpt)
