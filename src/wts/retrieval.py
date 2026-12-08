"""Retrievers over Wikipedia (Dec-2018 DPR 100-word passages, ~21M passages).

Backends
--------
* ``E5FaissRetriever``   - e5-base-v2 dense retrieval. This is what most RL search
  agents were trained with (Search-R1, StepSearch, HiPRAG, ReSearch, ASearcher), so
  it is the *default* retriever for E1. Because the exact flat index needs ~64 GB
  RAM, we build a compressed IVF-PQ index on Colab (see notebook 01). That is a
  disclosed deviation from the agents' training retriever.
* ``PyseriniBM25``      - Lucene BM25 over the prebuilt ``wikipedia-dpr-100w`` index
  (11 GB download, Java 21). Used in E3.
* ``BM25sRetriever``     - pure-python BM25 (bm25s) for small corpora, tests, smoke runs.
* Wrappers: ``HybridRerank`` (BM25 top-N reranked by e5), ``Degraded`` (noisy
  retriever, E3), ``GoldRemoved`` (evidence ablation, E5), ``Cached`` (sqlite cache).

All retrievers return, per query, a list of ``{"id","title","text"}`` dicts.
"""
from __future__ import annotations

import json
import os
import random
import sqlite3
import threading
from typing import Sequence

import numpy as np

from .utils import normalize_answer

Doc = dict


def parse_contents(contents: str) -> tuple[str, str]:
    """wiki-18 / DPR store ``"Title"\\ntext``; split it and strip the quotes."""
    if "\n" in contents:
        title, text = contents.split("\n", 1)
    else:
        title, text = "", contents
    return title.strip().strip('"'), text.strip()


class Retriever:
    name = "base"

    def search(self, queries: Sequence[str], k: int, examples=None) -> list[list[Doc]]:
        raise NotImplementedError


# ------------------------------------------------------------------ BM25s ---
class BM25sRetriever(Retriever):
    """In-memory BM25 via the ``bm25s`` package. Fine up to a few million passages."""

    def __init__(self, docs: list[Doc], name: str = "bm25s"):
        import bm25s

        self.name = name
        self.docs = docs
        self._bm25s = bm25s
        texts = [f"{d.get('title', '')} {d['text']}" for d in docs]
        self.model = bm25s.BM25()
        self.model.index(bm25s.tokenize(texts, stopwords="en", show_progress=False), show_progress=False)

    @classmethod
    def from_jsonl(cls, path: str, max_docs: int | None = None, name: str = "bm25s"):
        docs = []
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if max_docs and i >= max_docs:
                    break
                r = json.loads(line)
                if "contents" in r:
                    t, x = parse_contents(r["contents"])
                else:
                    t, x = r.get("title", ""), r["text"]
                docs.append({"id": str(r.get("id", i)), "title": t, "text": x})
        return cls(docs, name=name)

    def search(self, queries, k, examples=None):
        if not queries:
            return []
        k_eff = min(k, len(self.docs))
        toks = self._bm25s.tokenize(list(queries), stopwords="en", show_progress=False)
        idx, scores = self.model.retrieve(toks, k=k_eff, show_progress=False)
        out = []
        for row, srow in zip(idx, scores):
            out.append([self.docs[int(i)] for i, s in zip(row, srow) if s > 0] or [self.docs[int(row[0])]])
        return out


# ---------------------------------------------------------------- Pyserini ---
class PyseriniBM25(Retriever):
    def __init__(self, prebuilt: str = "wikipedia-dpr-100w", threads: int = 8, name: str = "bm25"):
        from pyserini.search.lucene import LuceneSearcher

        self.name = name
        self.searcher = LuceneSearcher.from_prebuilt_index(prebuilt)
        self.threads = threads

    def _doc(self, hit) -> Doc:
        raw = json.loads(hit.lucene_document.get("raw") or self.searcher.doc(hit.docid).raw())
        contents = raw.get("contents") or raw.get("text", "")
        title, text = parse_contents(contents) if "title" not in raw else (raw["title"], raw.get("text", contents))
        return {"id": str(hit.docid), "title": title, "text": text}

    def search(self, queries, k, examples=None):
        qids = [str(i) for i in range(len(queries))]
        res = self.searcher.batch_search(list(queries), qids, k=k, threads=self.threads)
        return [[self._doc(h) for h in res[q]] for q in qids]


# ------------------------------------------------------------------ dense ---
class DocStore:
    """Random access into a large JSONL corpus via a byte-offset array (fits in ~170 MB)."""

    def __init__(self, jsonl_path: str, offsets_path: str | None = None):
        self.path = jsonl_path
        offsets_path = offsets_path or jsonl_path + ".offsets.npy"
        if not os.path.exists(offsets_path):
            self.build_offsets(jsonl_path, offsets_path)
        self.offsets = np.load(offsets_path, mmap_mode="r")
        self._lock = threading.Lock()
        self._fh = open(jsonl_path, "rb")

    @staticmethod
    def build_offsets(jsonl_path: str, out: str) -> None:
        offs = []
        pos = 0
        with open(jsonl_path, "rb") as f:
            for line in f:
                offs.append(pos)
                pos += len(line)
        np.save(out, np.asarray(offs, dtype=np.int64))

    def __len__(self):
        return len(self.offsets)

    def get(self, i: int) -> Doc:
        with self._lock:
            self._fh.seek(int(self.offsets[i]))
            r = json.loads(self._fh.readline().decode("utf-8", errors="replace"))
        title, text = parse_contents(r["contents"]) if "contents" in r else (r.get("title", ""), r["text"])
        return {"id": str(r.get("id", i)), "title": title, "text": text}


class E5Encoder:
    def __init__(self, model: str = "intfloat/e5-base-v2", device: str | None = None, fp16: bool = True):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model, device=device)
        if fp16 and self.model.device.type == "cuda":
            self.model.half()

    def queries(self, qs: Sequence[str], bs: int = 256) -> np.ndarray:
        return self.model.encode([f"query: {q}" for q in qs], batch_size=bs, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False).astype("float32")

    def passages(self, ps: Sequence[str], bs: int = 512) -> np.ndarray:
        return self.model.encode([f"passage: {p}" for p in ps], batch_size=bs, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False).astype("float32")


def flat_vectors(flat_index_path: str) -> np.ndarray:
    """Memory-map the raw float32 vectors of a faiss ``IndexFlat`` file without loading it.

    ``faiss.read_index`` reads a flat index fully into RAM even with ``IO_FLAG_MMAP``; for
    Search-R1's 65 GB ``e5_Flat.index`` that exhausts Colab's RAM and crashes the runtime.
    So we parse the tiny header ourselves and ``np.memmap`` the vector block. The file
    layout is: fourcc, d (int32), ntotal (int64), 2 x int64, is_trained (uint8), metric
    (int32), [metric_arg], vector length (uint64), then ntotal*d float32 values.
    """
    import struct

    size = os.path.getsize(flat_index_path)
    with open(flat_index_path, "rb") as f:
        head = f.read(64)
    fourcc = head[:4]
    if fourcc not in (b"IxFI", b"IxF2", b"IxFl"):
        raise ValueError(f"{flat_index_path}: not a faiss flat index (fourcc {fourcc!r})")
    d = struct.unpack_from("<i", head, 4)[0]
    n = struct.unpack_from("<q", head, 8)[0]
    offset = size - n * d * 4
    if not 0 < offset <= 64:
        raise ValueError(f"unexpected layout: size {size}, n {n}, d {d} -> header {offset} bytes")
    return np.memmap(flat_index_path, dtype="<f4", mode="r", offset=offset, shape=(n, d))


class E5FaissRetriever(Retriever):
    """Dense e5 retrieval over a compressed IVF-PQ index.

    With ``flat_index`` (Search-R1's exact ``e5_Flat.index`` on local disk), the top
    ``k * refine`` PQ candidates are re-scored with the exact float32 vectors, which
    reproduces exact flat search to within IVF recall (checked in notebook 01).
    """

    def __init__(self, index_path: str, docstore: DocStore, encoder: E5Encoder | None = None,
                 nprobe: int = 256, name: str = "e5", flat_index: str | None = None, refine: int = 50):
        import faiss

        self.name = name
        self.index = faiss.read_index(index_path)
        try:
            faiss.extract_index_ivf(self.index).nprobe = nprobe
        except Exception:
            pass
        self.docstore = docstore
        self.encoder = encoder or E5Encoder()
        self.refine = refine
        self.xb = None
        if flat_index:
            self.xb = flat_vectors(flat_index)

    def search_ids(self, queries, k) -> np.ndarray:
        q = self.encoder.queries(list(queries))
        if self.xb is None:
            _, I = self.index.search(q, k)
            return I
        _, C = self.index.search(q, k * self.refine)
        out = np.full((len(q), k), -1, dtype=np.int64)
        for r, (qv, cand) in enumerate(zip(q, C)):
            cand = cand[cand >= 0]
            if len(cand) == 0:
                continue
            order = np.sort(cand)                      # sorted reads are kinder to the disk
            sc = self.xb[order] @ qv
            top = order[np.argsort(-sc)[:k]]
            out[r, : len(top)] = top
        return out

    def search(self, queries, k, examples=None):
        if not queries:
            return []
        I = self.search_ids(queries, k)
        return [[self.docstore.get(int(i)) for i in row if i >= 0] for row in I]


def build_ivfpq_from_flat(flat_index_path: str, out_dir: str, factory: str = "IVF16384,PQ64x8",
                          train_size: int = 500_000, chunk: int = 500_000, max_docs: int | None = None) -> str:
    """Build the compressed index from *precomputed* e5 vectors (Search-R1's e5_Flat.index).

    No encoding is needed, so this takes ~30-60 min of CPU time for 21M vectors instead of
    3-4 h of GPU encoding, and the vectors are exactly the ones the RL agents were trained
    with. Resumable via ``progress.json`` in ``out_dir``.
    """
    import faiss
    from tqdm.auto import tqdm

    faiss.omp_set_num_threads(os.cpu_count() or 4)
    os.makedirs(out_dir, exist_ok=True)
    idx_path = os.path.join(out_dir, "e5_ivfpq.index")
    prog_path = os.path.join(out_dir, "progress.json")
    xb = flat_vectors(flat_index_path)
    n = min(len(xb), max_docs or len(xb))
    if os.path.exists(prog_path) and os.path.exists(idx_path):
        done = json.load(open(prog_path))["done"]
        index = faiss.read_index(idx_path)
        print(f"resuming at {done:,}/{n:,}")
    else:
        done = 0
        rng = np.random.default_rng(0)
        sample = np.sort(rng.choice(n, size=min(train_size, n), replace=False))
        xt = np.ascontiguousarray(xb[sample], dtype="float32")
        if n < 1_000_000:
            index = faiss.IndexFlatIP(xb.shape[1])
        else:
            index = faiss.index_factory(xb.shape[1], factory, faiss.METRIC_INNER_PRODUCT)
            print("training", factory, "on", len(xt), "vectors ...")
            index.train(xt)
    pbar = tqdm(total=n, initial=done, desc="add")
    while done < n:
        hi = min(done + chunk, n)
        index.add(np.ascontiguousarray(xb[done:hi], dtype="float32"))
        pbar.update(hi - done)
        done = hi
        if done % (4 * chunk) == 0 or done == n:
            faiss.write_index(index, idx_path + ".tmp")
            os.replace(idx_path + ".tmp", idx_path)
            json.dump({"done": done, "factory": factory, "source": flat_index_path}, open(prog_path, "w"))
    return idx_path


def build_e5_ivfpq(
    corpus_jsonl: str,
    out_dir: str,
    factory: str = "IVF16384,PQ64x8",
    train_size: int = 500_000,
    shard: int = 1_000_000,
    batch_size: int = 1024,
    max_docs: int | None = None,
    encoder: E5Encoder | None = None,
) -> str:
    """Encode the corpus with e5-base-v2 and build a compressed IVF-PQ index.

    Resumable: after each shard the partial index and a progress file are written to
    ``out_dir`` (put it on Google Drive). ~21M passages take roughly 1-1.5 h on an
    A100 or ~3 h on an L4 for encoding; the final index is ~1.5 GB.
    """
    import faiss
    from tqdm.auto import tqdm

    os.makedirs(out_dir, exist_ok=True)
    idx_path = os.path.join(out_dir, "e5_ivfpq.index")
    prog_path = os.path.join(out_dir, "progress.json")
    encoder = encoder or E5Encoder()
    store = DocStore(corpus_jsonl)
    n_total = min(len(store), max_docs or len(store))

    def texts(lo, hi):
        out = []
        for i in range(lo, hi):
            d = store.get(i)
            out.append(f"{d['title']} {d['text']}")
        return out

    done = 0
    if os.path.exists(prog_path) and os.path.exists(idx_path):
        done = json.load(open(prog_path))["done"]
        index = faiss.read_index(idx_path)
        print(f"resuming at {done:,}/{n_total:,}")
    else:
        rng = np.random.default_rng(0)
        sample = np.sort(rng.choice(n_total, size=min(train_size, n_total), replace=False))
        xs = []
        for chunk in tqdm(np.array_split(sample, max(1, len(sample) // 50_000)), desc="encode train sample"):
            ds = [store.get(int(i)) for i in chunk]
            xs.append(encoder.passages([f"{d['title']} {d['text']}" for d in ds], bs=batch_size))
        xt = np.concatenate(xs)
        if n_total < 1_000_000:
            # small corpora (smoke tests, subsets): exact flat index is cheap and better
            index = faiss.IndexFlatIP(xt.shape[1])
        else:
            index = faiss.index_factory(xt.shape[1], factory, faiss.METRIC_INNER_PRODUCT)
        index.train(xt)
    pbar = tqdm(total=n_total, initial=done, desc="encode+add")
    while done < n_total:
        hi = min(done + shard, n_total)
        for lo in range(done, hi, 50_000):
            x = encoder.passages(texts(lo, min(lo + 50_000, hi)), bs=batch_size)
            index.add(x)
            pbar.update(len(x))
        done = hi
        faiss.write_index(index, idx_path + ".tmp")
        os.replace(idx_path + ".tmp", idx_path)
        json.dump({"done": done, "factory": factory}, open(prog_path, "w"))
    return idx_path


# --------------------------------------------------------------- wrappers ---
class HybridRerank(Retriever):
    """BM25 top-``n_candidates`` re-ranked by e5 cosine (cheap stand-in for dense retrieval)."""

    def __init__(self, base: Retriever, encoder: E5Encoder, n_candidates: int = 50, name: str = "bm25+e5rerank"):
        self.base, self.encoder, self.n, self.name = base, encoder, n_candidates, name

    def search(self, queries, k, examples=None):
        cands = self.base.search(queries, self.n, examples)
        qv = self.encoder.queries(list(queries))
        out = []
        for q, docs in zip(qv, cands):
            if not docs:
                out.append([])
                continue
            pv = self.encoder.passages([f"{d['title']} {d['text']}" for d in docs])
            order = np.argsort(-(pv @ q))[:k]
            out.append([docs[i] for i in order])
        return out


class Degraded(Retriever):
    """With probability ``p`` replace each returned slot with a doc from ranks [lo, hi).

    Simulates a weaker retriever while keeping topical (plausible) distractors.
    """

    def __init__(self, base: Retriever, p: float = 0.5, lo: int = 20, hi: int = 50, seed: int = 0):
        self.base, self.p, self.lo, self.hi = base, p, lo, hi
        self.rng = random.Random(seed)
        self.name = f"{base.name}+degraded{p}"

    def search(self, queries, k, examples=None):
        deep = self.base.search(queries, self.hi, examples)
        out = []
        for docs in deep:
            top, pool = docs[:k], docs[self.lo : self.hi]
            res = []
            for d in top:
                if pool and self.rng.random() < self.p:
                    res.append(pool.pop(self.rng.randrange(len(pool))))
                else:
                    res.append(d)
            out.append(res)
        return out


class GoldRemoved(Retriever):
    """Drop every passage that contains a gold answer string (E5: missing evidence).

    Needs the example for each query, so agent loops pass ``examples``.
    """

    def __init__(self, base: Retriever, extra: int = 30):
        self.base, self.extra = base, extra
        self.name = f"{base.name}+goldremoved"

    def search(self, queries, k, examples=None):
        if examples is None:
            raise ValueError("GoldRemoved needs the example for each query")
        deep = self.base.search(queries, k + self.extra, examples)
        out = []
        for docs, ex in zip(deep, examples):
            golds = [normalize_answer(a) for a in ex.answers if normalize_answer(a)]
            keep = [d for d in docs if not any(g in normalize_answer(f"{d['title']} {d['text']}") for g in golds)]
            out.append(keep[:k])
        return out


class Cached(Retriever):
    """SQLite cache keyed by (retriever name, query, k). Safe to keep on Google Drive.

    Not used for ``GoldRemoved`` (results depend on the example).
    """

    def __init__(self, base: Retriever, path: str):
        self.base, self.name = base, base.name
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS c (key TEXT PRIMARY KEY, val TEXT)")
        self.db.commit()

    def _key(self, q, k):
        return f"{self.base.name}␟{k}␟{q}"

    def search(self, queries, k, examples=None):
        keys = [self._key(q, k) for q in queries]
        found = {}
        for i in range(0, len(keys), 500):
            part = keys[i : i + 500]
            cur = self.db.execute(f"SELECT key,val FROM c WHERE key IN ({','.join('?' * len(part))})", part)
            found.update({a: json.loads(b) for a, b in cur})
        miss = [i for i, key in enumerate(keys) if key not in found]
        if miss:
            res = self.base.search([queries[i] for i in miss], k, None)
            self.db.executemany("INSERT OR REPLACE INTO c VALUES (?,?)",
                                [(keys[i], json.dumps(r)) for i, r in zip(miss, res)])
            self.db.commit()
            for i, r in zip(miss, res):
                found[keys[i]] = r
        return [found[key] for key in keys]
