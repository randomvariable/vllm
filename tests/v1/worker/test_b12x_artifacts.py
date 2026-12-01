# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from datetime import timedelta

import pytest
import torch.distributed as dist

artifacts = pytest.importorskip("b12x.preparation.artifacts")

from vllm.v1.worker.b12x_artifacts import (  # noqa: E402
    _CHUNK_BYTES,
    WinnerArtifactExchange,
)

KEY = "cd" + "1" * 62


def _store():
    store = dist.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
    store.set_timeout(timedelta(seconds=5))
    return store


@pytest.mark.parametrize("size", [17, _CHUNK_BYTES, _CHUNK_BYTES + 5])
def test_winner_object_transfers_between_ranks(tmp_path, size):
    """A winner the compiler published (object only, no manifest) reaches a peer
    rank's cache byte for byte, across chunk boundaries."""
    store = _store()
    source = artifacts.CuTeArtifactCache(tmp_path / "rank0")
    target = artifacts.CuTeArtifactCache(tmp_path / "rank1")
    payload = bytes(range(256)) * (size // 256) + bytes(size % 256)
    published = source.path(KEY, ".o")
    published.parent.mkdir(parents=True)
    published.write_bytes(payload)

    server = WinnerArtifactExchange(store, 0, (0, 1), cache=source, timeout=5.0)
    client = WinnerArtifactExchange(store, 1, (0, 1), cache=target, timeout=5.0)
    try:
        server.offer([KEY])
        client.fetch(0, [KEY])
    finally:
        client.close()
        server.close()

    assert target.path(KEY, ".o").read_bytes() == payload
    assert client.fetched == 1
    assert client.bytes_received == size


def test_unoffered_winner_stays_a_local_miss(tmp_path):
    store = _store()
    source = artifacts.CuTeArtifactCache(tmp_path / "rank0")
    target = artifacts.CuTeArtifactCache(tmp_path / "rank1")
    published = source.path(KEY, ".o")
    published.parent.mkdir(parents=True)
    published.write_bytes(b"object")

    server = WinnerArtifactExchange(store, 0, (0, 1), cache=source, timeout=5.0)
    client = WinnerArtifactExchange(store, 1, (0, 1), cache=target, timeout=5.0)
    try:
        client.fetch(0, [KEY])
    finally:
        client.close()
        server.close()

    assert not target.has(KEY)
    assert client.fetched == 0
