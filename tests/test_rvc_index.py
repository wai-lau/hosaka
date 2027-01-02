"""The RVC sidecar reads each voice's faiss index once (hosaka/server/engines/rvc_sidecar.py).
Runs in .venv-dev: the sidecar module imports no torch, faiss or rvc-python at load."""

import numpy as np
import pytest

from hosaka.server.engines.rvc_sidecar import keep_indexes


class FakeIndex:
    ntotal = 3

    def __init__(self):
        self.rebuilt = 0

    def reconstruct_n(self, start, n):
        self.rebuilt += 1
        return np.arange(start, start + n, dtype=np.float32)

    def search(self, x, k):
        return "searched"


def test_each_index_file_is_read_and_rebuilt_once(tmp_path):
    reads = []

    def read_index(path):
        reads.append(path)
        return FakeIndex()

    path = tmp_path / "charlie.index"
    path.write_bytes(b"x")
    read = keep_indexes(read_index)
    first = read(str(path))
    vecs = first.reconstruct_n(0, first.ntotal)
    again = read(str(path))
    assert again is first and reads == [str(path)]
    assert again.reconstruct_n(0, again.ntotal) is vecs
    assert first._index.rebuilt == 1
    assert again.search(None, 8) == "searched"  # everything else goes to the index
    assert list(again.reconstruct_n(1, 2)) == [1.0, 2.0]  # a part is not kept
    with pytest.raises(ValueError):
        vecs[0] = 9.0  # the kept vectors cannot be changed by a request


def test_a_changed_index_file_is_read_again(tmp_path):
    import os

    reads = []
    path = tmp_path / "charlie.index"
    path.write_bytes(b"x")
    read = keep_indexes(lambda p: reads.append(p) or FakeIndex())
    read(str(path))
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    read(str(path))
    assert len(reads) == 2
