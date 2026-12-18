"""Corpus indexing and document retrieval for MultiHopRAG."""

import math
import re
from collections import Counter
from urllib.parse import urlsplit

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

WORD = re.compile(r"[a-z0-9]+", re.I)
ENTITY = re.compile(r"\b[A-Z][\w'-]+(?:[ -][A-Z][\w'-]+){0,3}\b")
STOP_ENTITIES = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "by",
    "for",
    "from",
    "he",
    "how",
    "i",
    "in",
    "it",
    "its",
    "of",
    "on",
    "or",
    "she",
    "that",
    "the",
    "their",
    "they",
    "this",
    "to",
    "we",
    "what",
    "when",
    "where",
    "which",
    "who",
    "with",
    "you",
}


def url_key(url):
    parsed = urlsplit(url)
    return parsed.netloc.lower().removeprefix("www.") + parsed.path.rstrip("/")


def terms(text):
    return [word.lower() for word in WORD.findall(text)]


def entity_mentions(text):
    for match in ENTITY.finditer(text):
        words = terms(match.group())
        while words and words[0] in STOP_ENTITIES:
            words.pop(0)
        if words and words[-1] not in STOP_ENTITIES:
            yield " ".join(words)


class Retriever:
    def __init__(self, articles):
        self.articles = articles
        self.ids = {url_key(row["url"]): i for i, row in enumerate(articles)}
        if len(self.ids) != len(articles):
            raise ValueError("Corpus contains duplicate canonical URLs")

        self.passages = []
        owners = []
        for i, row in enumerate(articles):
            words = row["body"].split()
            for offset in range(0, max(1, len(words) - 30), 120):
                self.passages.append(" ".join(words[offset : offset + 160]))
                owners.append(i)
        self.owners = np.asarray(owners)
        self.starts = np.searchsorted(self.owners, np.arange(len(articles)))
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, stop_words="english", sublinear_tf=True
        )
        self.vectors = self.vectorizer.fit_transform(
            self.articles[i]["title"] + "\n" + passage
            for i, passage in zip(owners, self.passages, strict=False)
        )

        candidate_sets = []
        for row in articles:
            title = list(entity_mentions(row["title"]))
            body = list(entity_mentions(row["body"]))
            mentions = Counter(body)
            entities = set(title) | {
                e for e, count in mentions.items() if count > 1 or " " in e
            }
            candidate_sets.append(entities)
        frequencies = Counter(e for doc in candidate_sets for e in doc)
        self.entities = sorted(
            e for e, count in frequencies.items() if 2 <= count <= 45
        )
        self.entity_ids = {name: i for i, name in enumerate(self.entities)}
        self.entity_docs = [[] for _ in self.entities]
        rows, cols, weights = [], [], []
        for i, entities in enumerate(candidate_sets):
            selected = sorted(
                entities & self.entity_ids.keys(),
                key=lambda e: (frequencies[e], -" ".join(e.split()).count(" "), e),
            )[:48]
            for e in selected:
                j = self.entity_ids[e]
                self.entity_docs[j].append(i)
                rows.append(i)
                cols.append(j)
                weights.append(1 / math.sqrt(frequencies[e]))
        self.incidence = csr_matrix(
            (weights, (rows, cols)), shape=(len(articles), len(self.entities))
        )

    def lexical(self, question):
        query = self.vectorizer.transform([question])
        passage_scores = (self.vectors @ query.T).toarray().ravel()
        scores = np.maximum.reduceat(passage_scores, self.starts)
        candidates = np.flatnonzero(passage_scores == scores[self.owners])
        best = candidates[np.unique(self.owners[candidates], return_index=True)[1]]
        return scores, best

    def graph_signal(self, question, scores):
        words = terms(question)
        anchors = np.zeros(len(self.entities))
        for i in range(len(words)):
            for size in range(1, min(5, len(words) - i + 1)):
                entity = self.entity_ids.get(" ".join(words[i : i + size]))
                if entity is not None:
                    anchors[entity] = max(anchors[entity], math.sqrt(size))
        seeds = np.argsort(-scores, kind="stable")[:8]
        prior = np.zeros(len(scores))
        prior[seeds] = scores[seeds]
        edge_support = np.asarray(self.incidence.T @ prior).ravel()
        expansion = np.asarray(self.incidence @ edge_support).ravel()
        mentions = np.asarray(self.incidence @ anchors).ravel()
        # The graph uses only corpus entities and the text of the question.
        return (
            expansion / max(1e-9, expansion.max())
            + mentions / max(1e-9, mentions.max())
        ) / 2

    def rank(self, question, weight=0.0):
        scores, best = self.lexical(question)
        if weight and scores.max() > 0:
            scores += weight * scores.max() * self.graph_signal(question, scores)
        return scores, best

    def as_graph(self):
        return {
            "articles": [
                {
                    "id": i,
                    "url": row["url"],
                    "title": row["title"],
                    "published_at": row.get("published_at"),
                }
                for i, row in enumerate(self.articles)
            ],
            "entities": [
                {"name": name, "mentioned_in": docs}
                for name, docs in zip(self.entities, self.entity_docs, strict=False)
                if docs
            ],
        }
