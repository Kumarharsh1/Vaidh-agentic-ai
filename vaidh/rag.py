"""Retrieval over the two saved embedding profiles (plain and metadata-enriched).

Priority:
1. saved query vectors (rag/query_embeddings.npy) when the query id matches an example;
2. optional BAAI/bge-m3 encoder when sentence-transformers and cached weights exist;
3. lexical BM25-style fallback over chunk text (metadata profile also indexes its context prefix).
"""
import json
import math
import os
import re
import threading

import numpy as np

from . import config
from .data import STORE, load_jsonl

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOP = set("the a an and or of to in on for is are was were be by with that this it as from at not no but if any all its their there which who whom whose what when where how than then so such may might can could should would shall will do does did have has had been being into under over after before between during without within about against upon per".split())


def tokenize(text):
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOP and len(t) > 1]


class Retriever:
    def __init__(self, profile="plain"):
        if profile not in ("plain", "metadata"):
            raise ValueError("profile must be plain or metadata")
        self.profile = profile
        self._chunks = None
        self._vectors = None
        self._df = None
        self._lock = threading.Lock()

    @property
    def chunks(self):
        if self._chunks is None:
            with self._lock:
                if self._chunks is None:
                    self._chunks = load_jsonl(config.DATA / f"rag/{self.profile}/chunks.jsonl")
        return self._chunks

    @property
    def vectors(self):
        if self._vectors is None:
            with self._lock:
                if self._vectors is None:
                    self._vectors = np.load(config.DATA / f"rag/{self.profile}/embeddings.npy", allow_pickle=False)
        return self._vectors

    # ---- vector search ----
    def vector_search(self, query_vector, k=8):
        v = np.asarray(query_vector, dtype=np.float32)
        mat = self.vectors
        denom = (np.linalg.norm(mat, axis=1) * np.linalg.norm(v)) + 1e-12
        scores = (mat @ v) / denom
        idx = np.argsort(-scores)[:k]
        return [self._row(int(i), float(scores[i])) for i in idx]

    def saved_query_vector(self, query_id):
        qs = load_jsonl(config.DATA / "rag/query_examples.jsonl")
        for i, q in enumerate(qs):
            if q["query_id"] == query_id or q["query"] == query_id:
                vecs = np.load(config.DATA / "rag/query_embeddings.npy", allow_pickle=False)
                return vecs[i]
        return None

    def encode_query(self, text):
        if os.environ.get("VAIDH_ENABLE_ENCODER", "0") != "1":
            return None
        try:
            from sentence_transformers import SentenceTransformer  # optional dependency
            settings = json.loads((config.DATA / "rag/encoder.json").read_text())
            enc = SentenceTransformer(settings["model_id"], revision=settings.get("compatible_query_encoder_revision"), device="cpu")
            return enc.encode(text, normalize_embeddings=True, convert_to_numpy=True)
        except Exception:
            return None

    # ---- lexical fallback ----
    def _index(self):
        if self._df is None:
            df = {}
            docs = []
            for ch in self.chunks:
                hay = ch["text"] if self.profile == "plain" else ((ch.get("context_text") or "") + " " + ch["text"])
                toks = tokenize(hay)
                docs.append(toks)
                for t in set(toks):
                    df[t] = df.get(t, 0) + 1
            self._df = df
            self._docs = docs
        return self._df, self._docs

    def lexical_search(self, query, k=8):
        df, docs = self._index()
        q = tokenize(query)
        if not q:
            return []
        n = len(docs)
        idf = {t: math.log((n - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5) + 1) for t in set(q)}
        scored = []
        for i, toks in enumerate(docs):
            if not toks:
                continue
            tf = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            s = 0.0
            for t in set(q):
                if t in tf:
                    s += idf[t] * (tf[t] / (tf[t] + 1.2))
            if s > 0:
                scored.append((s / (len(toks) ** 0.25), i))
        scored.sort(reverse=True)
        top = scored[:k]
        mx = top[0][0] if top else 1.0
        return [self._row(i, round(s / mx, 4)) for s, i in top]

    def _row(self, row_index, score):
        ch = self.chunks[row_index]
        return {
            "chunk_id": ch["chunk_id"],
            "document_id": ch["document_id"],
            "source_version": ch["source_version"],
            "row_index": ch["row_index"],
            "score": score,
            "text": ch["text"],
            "source_start": ch["source_start"],
            "source_end": ch["source_end"],
            "source_text_sha256": ch["source_text_sha256"],
            "context_text": ch.get("context_text"),
            "profile": self.profile,
        }

    def search(self, query=None, query_id=None, k=8):
        if query_id:
            vec = self.saved_query_vector(query_id)
            if vec is not None:
                return self.vector_search(vec, k)
        if query:
            vec = self.encode_query(query)
            if vec is not None:
                return self.vector_search(vec, k)
            return self.lexical_search(query, k)
        return []


_RETRIEVERS = {}


def retriever(profile):
    if profile not in _RETRIEVERS:
        _RETRIEVERS[profile] = Retriever(profile)
    return _RETRIEVERS[profile]


def search(query=None, query_id=None, profile="plain", k=8):
    return retriever(profile).search(query=query, query_id=query_id, k=k)


def search_both(query=None, query_id=None, k=8):
    return {p: search(query=query, query_id=query_id, profile=p, k=k) for p in ("plain", "metadata")}


def doc_title(doc_id):
    j = STORE.judgments.get(doc_id)
    return j["title"] if j else doc_id
