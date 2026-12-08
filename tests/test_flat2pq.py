"""Building the IVF-PQ index from a precomputed flat index, and exact refinement."""
import numpy as np
import pytest

faiss = pytest.importorskip("faiss")


class FakeEnc:
    def __init__(self, xb):
        self.xb = xb

    def queries(self, qs):
        return np.stack([self.xb[int(q)] for q in qs]).astype("float32")


def test_flat_to_index_and_refine(tmp_path):
    from wts.retrieval import E5FaissRetriever, build_ivfpq_from_flat, flat_vectors

    rng = np.random.default_rng(0)
    xb = rng.standard_normal((3000, 32)).astype("float32")
    xb /= np.linalg.norm(xb, axis=1, keepdims=True)
    flat = faiss.IndexFlatIP(32)
    flat.add(xb)
    fp = str(tmp_path / "e5_Flat.index")
    faiss.write_index(flat, fp)
    mm = flat_vectors(fp)
    assert mm.shape == (3000, 32) and np.allclose(mm[123], xb[123])
    ip = build_ivfpq_from_flat(fp, str(tmp_path / "out"), chunk=1000)
    r = E5FaissRetriever.__new__(E5FaissRetriever)       # skip encoder / docstore loading
    r.index, r.encoder, r.refine = faiss.read_index(ip), FakeEnc(xb), 5
    r.xb = mm
    ids = r.search_ids(["7", "2999"], 3)
    assert ids[0, 0] == 7 and ids[1, 0] == 2999
