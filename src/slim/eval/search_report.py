"""The `search` tool (D20, D49): per-filing hybrid search, then a reranker.

First stage, exactly as scored in `search_test` ("hybrid+ctx"): BM25 with Hebrew prefix
stripping and BGE-M3 dense cosine over page text with its context line (each list 100 deep),
fused by RRF (c=60), top 50. Second stage: a Qwen3 reranker (seq-cls) scores those 50 with
the same prompt as the Kaggle runs; D50's fine-tuned 0.6B is a LoRA adapter on top of the 0.6B base.

Page vectors come from the Kaggle BGE-M3 run (`data/processed/search_test/bgem3`), so only
filings embedded there are searchable. The query embedder and reranker load lazily and need
the `search` extra (torch); a GPU is expected for the reranker.

    s = Search()                                   # 4B reranker, no adapter
    s = Search(RERANK_06B, adapter="path/adapter") # D50 fine-tune
    s("phoenix_2025_FY", "מה היה הרווח הכולל ...", k=5) -> [(page_id, score), ...]
"""

import json

import bm25s
import numpy as np

from slim.eval.search_test import PROC, load_pages, tokens

RERANK_4B = "tomaarsen/Qwen3-Reranker-4B-seq-cls"
RERANK_06B = "tomaarsen/Qwen3-Reranker-0.6B-seq-cls"
EMBED = "BAAI/bge-m3"
FIRST_K, DEPTH, RRF_C, MAX_LEN = 50, 100, 60, 2048  # top 50 fused; 2,048 tokens as trained (D52)
TASK = (
    "Given a question about a Hebrew financial report, retrieve the report page that "
    "contains the figures needed to answer it"
)
PRE = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the "
    'Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
)
SUF = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class Search:
    def __init__(
        self,
        reranker: str | None = RERANK_4B,
        adapter: str | None = None,
        rerank_url: str | None = None,  # a vLLM server with the (merged) reranker; local if None
    ):
        self.pages = load_pages(True)
        self.text = {pid: t for v in self.pages.values() for pid, t in v}
        d = PROC / "search_test" / "bgem3"
        self.vec_ids = json.loads((d / "ids.json").read_text())
        self.vecs = np.load(d / "pages_ctx.npy").astype(np.float32)
        self.reranker, self.adapter, self.rerank_url = reranker, adapter, rerank_url
        self._bm25, self._emb, self._rr, self._cuts = {}, None, None, {}

    # --- first stage ------------------------------------------------------------------------

    def bm25(self, filing: str, query: str) -> list[str]:
        ids = [pid for pid, _ in self.pages[filing]]
        if filing not in self._bm25:
            r = bm25s.BM25()
            r.index([tokens(t) for _, t in self.pages[filing]], show_progress=False)
            self._bm25[filing] = r
        res, _ = self._bm25[filing].retrieve(
            [tokens(query)], k=min(DEPTH, len(ids)), show_progress=False
        )
        return [ids[i] for i in np.asarray(res)[0]]

    def embed(self, query: str) -> np.ndarray:
        if self._emb is None:
            from sentence_transformers import SentenceTransformer

            self._emb = SentenceTransformer(EMBED)
        return self._emb.encode([query], normalize_embeddings=True)[0].astype(np.float32)

    def dense(self, filing: str, qvec: np.ndarray) -> list[str]:
        rows = [i for i, pid in enumerate(self.vec_ids) if pid.rsplit("_p", 1)[0] == filing]
        sims = self.vecs[rows] @ qvec
        return [self.vec_ids[rows[j]] for j in np.argsort(-sims)[:DEPTH]]

    def first_stage(self, filing: str, query: str, qvec: np.ndarray | None = None) -> list[str]:
        if filing not in self.pages:
            raise KeyError(f"unknown filing {filing}")
        lists = [
            self.bm25(filing, query),
            self.dense(filing, self.embed(query) if qvec is None else qvec),
        ]
        s: dict[str, float] = {}
        for lst in lists:
            for rank, pid in enumerate(lst):
                s[pid] = s.get(pid, 0.0) + 1 / (RRF_C + rank + 1)
        return sorted(s, key=s.get, reverse=True)[:FIRST_K]

    # --- reranker ---------------------------------------------------------------------------

    def _load_reranker(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(self.reranker, padding_side="left")
        if self.rerank_url:  # served by vLLM; only the tokenizer is local
            self._rr = (tok, None, None)
            return
        m = AutoModelForSequenceClassification.from_pretrained(
            self.reranker, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32
        )
        m.config.pad_token_id = tok.pad_token_id
        if self.adapter:
            from peft import PeftModel

            m = PeftModel.from_pretrained(m, self.adapter).merge_and_unload()  # no LoRA overhead
        self._rr = (tok, m.to(dev).eval(), dev)

    def rerank(self, query: str, pids: list[str], bs: int = 8) -> list[tuple[str, float]]:
        import torch

        if self._rr is None:
            self._load_reranker()
        tok, m, dev = self._rr

        texts = [
            f"{PRE}<Instruct>: {TASK}\n<Query>: {query}\n<Document>: {self.cut(p)}{SUF}"
            for p in pids
        ]
        if m is None:
            return sorted(zip(pids, self._classify(texts), strict=True), key=lambda z: -z[1])
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # less padding per batch
        texts, pids = [texts[i] for i in order], [pids[i] for i in order]
        scores: list[float] = []
        with torch.no_grad():
            for i in range(0, len(texts), bs):
                x = tok(
                    texts[i : i + bs],
                    padding=True,
                    truncation=True,
                    max_length=MAX_LEN,
                    return_tensors="pt",
                ).to(dev)
                scores += m(**x).logits.float().view(-1).tolist()
        return sorted(zip(pids, scores, strict=True), key=lambda z: -z[1])

    def cut(self, pid: str) -> str:  # cached; keep the suffix: trim the page, never the prompt end
        if pid not in self._cuts:
            if self._rr is None:
                self._load_reranker()
            tok, d = self._rr[0], self.text[pid]
            ids = tok(d, add_special_tokens=False)["input_ids"]
            self._cuts[pid] = d if len(ids) <= MAX_LEN - 256 else tok.decode(ids[: MAX_LEN - 256])
        return self._cuts[pid]

    def _classify(self, texts: list[str]) -> list[float]:
        import urllib.request

        body = json.dumps({"model": "reranker", "input": texts}).encode()
        req = urllib.request.Request(
            f"{self.rerank_url}/classify", body, {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=600) as r:
            data = json.load(r)["data"]
        return [d["probs"][0] for d in sorted(data, key=lambda d: d["index"])]

    def __call__(self, filing: str, query: str, k: int = 5) -> list[tuple[str, float]]:
        cands = self.first_stage(filing, query)
        if self.reranker is None:
            return [(p, 0.0) for p in cands[:k]]
        return self.rerank(query, cands)[:k]
