"""The `search` tool (D20, D49): per-filing hybrid search, then a reranker.

First stage, exactly as scored in `search_test` ("hybrid+ctx"): BM25 with Hebrew prefix
stripping and BGE-M3 dense cosine over page text with its context line (each list 100 deep),
fused by RRF (c=60), top 20 (D67; 50 before). Second stage: a Qwen3 reranker (seq-cls) scores
those with the same prompt as the Kaggle runs; D50's fine-tuned 0.6B is a LoRA adapter on the 0.6B.

Dense embedder (D67, 2026-11-24): BGE-M3 fine-tuned by D65 (run b, seed 13), the pre-declared
pick; page vectors from that run's dev encoding (`search_test/embed_out/ft-b/dev`), the model in
`embed_model/ft-b/model`. `Search(embed="bgem3")` gives the off-the-shelf BGE-M3 used up to
D66's first sweep. Only filings embedded there are searchable. The query embedder and
reranker load lazily and need the `search` extra (torch); a GPU is expected for the reranker.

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
EMBEDDERS = {  # name -> (query model, page-vector dir)
    "ft-b": (str(PROC / "embed_model/ft-b/model"), PROC / "search_test/embed_out/ft-b/dev"),
    "bgem3": ("BAAI/bge-m3", PROC / "search_test/bgem3"),
    # D73 commercial arm: page vectors from Gemini's API (slim.eval.industry embed_dev), query live
    "gemini": ("api:gemini-embedding-2", PROC / "search_test/embed_out/gemini-embedding-2/dev"),
}
SEALED_VECS = {  # sealed page vectors: open embedders by embed_pages, Gemini by sealed_run api
    "ft-b": PROC / "test/sealed_run/agent_vectors/ft-b",
    "bgem3": PROC / "test/sealed_run/agent_vectors/bgem3",
    "gemini": PROC / "test/sealed_run/vectors/gemini-embedding-2",
}
COHERE = "cohere:rerank-v5.0-pro"  # D73 commercial arm: Cohere's API reranks the top 20
FIRST_K, DEPTH, RRF_C, MAX_LEN = 20, 100, 60, 2048  # top 20 fused (D67; was 50); 2,048 as trained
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
        embed: str = "ft-b",
        first_k: int = FIRST_K,  # pages the reranker reads
        sealed: bool = False,  # D75/D77: the sealed test reports and their own page vectors
        root=None,  # another load_pages root (the SFT teacher's train reports), with...
        vec_dir=None,  # ...its own page vectors (slim.eval.embed_pages)
    ):
        self.pages = load_pages(True, root or (PROC / "test" if sealed else PROC))
        self.text = {pid: t for v in self.pages.values() for pid, t in v}
        self.embed_model, d = EMBEDDERS[embed]
        d = vec_dir or (SEALED_VECS[embed] if sealed else d)
        self.first_k = first_k
        self.vec_ids = json.loads((d / "ids.json").read_text())
        f = d / "pages_ctx.npy"
        self.vecs = np.load(f if f.exists() else d / "pages.npy").astype(np.float32)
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
        if self.embed_model.startswith("api:"):  # Gemini, RETRIEVAL_QUERY (as in D65's benchmark)
            from slim.eval.industry import _gemini

            v = np.array(_gemini(self.embed_model[4:], [query], True)[0], dtype=np.float32)
            return v / np.linalg.norm(v)
        if self._emb is None:
            from sentence_transformers import SentenceTransformer

            self._emb = SentenceTransformer(self.embed_model)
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
        return sorted(s, key=s.get, reverse=True)[: self.first_k]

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

    def rerank(
        self, query: str, pids: list[str], bs: int = 8, docs: dict[str, str] | None = None
    ) -> list[tuple[str, float]]:
        """`docs`: page texts that replace the stored ones (edited pages in the cell-edit test)."""
        if self.reranker == COHERE:
            return self._cohere(query, pids, docs or {})
        import torch

        if self._rr is None:
            self._load_reranker()
        tok, m, dev = self._rr
        docs = docs or {}

        head = f"{PRE}<Instruct>: {TASK}\n<Query>: {query}\n<Document>: "
        texts = [f"{head}{self.cut(p, docs.get(p))}{SUF}" for p in pids]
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

    def _cohere(self, query: str, pids: list[str], docs: dict) -> list[tuple[str, float]]:
        """Full page text, Cohere truncates; same call as D65's industry benchmark."""
        import os

        from slim.eval.industry import _post

        key = {"Authorization": f"Bearer {os.environ['COHERE_API_PROD_KEY']}"}
        body = {"model": COHERE.split(":", 1)[1], "query": query, "top_n": len(pids),
                "documents": [docs.get(p, self.text[p]) for p in pids]}  # fmt: skip
        res = _post("https://api.cohere.com/v2/rerank", body, key)["results"]
        return [(pids[r["index"]], r["relevance_score"]) for r in res]

    def cut(self, pid: str, text: str | None = None) -> str:
        """Trim the page, never the prompt end. Cached for stored pages; `text` overrides."""
        if text is None and pid in self._cuts:
            return self._cuts[pid]
        if self._rr is None:
            self._load_reranker()
        tok, d = self._rr[0], self.text[pid] if text is None else text
        ids = tok(d, add_special_tokens=False)["input_ids"]
        out = d if len(ids) <= MAX_LEN - 256 else tok.decode(ids[: MAX_LEN - 256])
        if text is None:
            self._cuts[pid] = out
        return out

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
