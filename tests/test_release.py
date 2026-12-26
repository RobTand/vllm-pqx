"""A pinned SHA256SUMS binds metadata, shards and sidecars from the first read to the end of the load."""

import hashlib
import json
import os
import pickle
import struct
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from _checkpoint import INDEX, MODEL, QCFG, configured, dense, ple, write
from _dsv41 import pin as seal
from vllm_pqx import release, spec


def load(root, pin):
    r = release.Release(root, pin)
    return spec.load_and_validate_checkpoint(root, release=r), r


def record_hashes(monkeypatch):
    from vllm_pqx import row_tables

    inodes, real = [], release.hash_fd

    def count(fd, *args):
        inodes.append(os.fstat(fd).st_ino)
        return real(fd, *args)

    for module in (release, row_tables):
        monkeypatch.setattr(module, "hash_fd", count)
    return inodes


def test_only_a_verified_file_can_transfer_its_descriptor_once(tmp_path):
    r = release.Release(tmp_path, seal(write(tmp_path)))
    fd = r.fd(MODEL)
    with pytest.raises(ValueError, match="not verified"):
        r.open_verified(MODEL)
    with pytest.raises(ValueError, match="only Release"):
        release.VerifiedFile(MODEL, r.digest(MODEL), r.seen[MODEL], fd, object())
    r.verify([MODEL])
    source = r.open_verified(MODEL)
    dup = source.take_fd()
    try:
        assert dup != fd and not os.get_inheritable(dup)
        with pytest.raises(ValueError, match="already consumed"):
            source.take_fd()
        source.close()
        assert os.path.samestat(os.fstat(dup), os.fstat(fd))
    finally:
        os.close(dup)
        r.close()


def test_worker_never_caches_a_failed_replacement(tmp_path):
    _, r = load(tmp_path, seal(write(tmp_path)))
    raw = (tmp_path / MODEL).read_bytes()
    (tmp_path / "copy").write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    os.replace(tmp_path / "copy", tmp_path / MODEL)
    code = """
import pickle, sys
from vllm_pqx import release
r, name = pickle.load(sys.stdin.buffer)
assert r.verified == r.digests.keys()
original = r.seen[name]
for _ in range(2):
    try:
        r.open_verified(name)
    except ValueError as e:
        assert 'differs from SHA256SUMS' in str(e)
        assert not r.fds and r.seen[name] == original
    else:
        raise AssertionError('accepted changed file')
"""
    subprocess.run([sys.executable, "-B", "-c", code], input=pickle.dumps((r, MODEL)), check=True)


@pytest.mark.parametrize("name", (MODEL, QCFG, "config.json", INDEX))
def test_any_changed_byte_is_refused(tmp_path, name):
    pin = seal(write(tmp_path, index=True))
    ck, r = load(tmp_path, pin)
    assert ck.physical_non_pad_keys and r.verified == {MODEL, QCFG, "config.json", INDEX}
    r.recheck()
    path = tmp_path / name
    raw, at = bytearray(path.read_bytes()), -2
    if name == MODEL:  # One trellis bit: every structural check still passes.
        n, = struct.unpack("<Q", raw[:8])
        at = 8 + n + min(d["data_offsets"][0] for k, d in json.loads(raw[8:8 + n]).items() if k.endswith(".trellis"))
    raw[at] ^= 1
    path.write_bytes(raw)
    if name == MODEL:
        spec.load_and_validate_checkpoint(tmp_path)
        with pytest.raises(ValueError, match="changed after"):
            r.recheck()
    with pytest.raises(ValueError, match=f"{name} differs from SHA256SUMS"):
        load(tmp_path, pin)


@pytest.mark.parametrize("name", ["tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja",
                                  "aux/data.safetensors", "engram/L1.safetensors"])
def test_listed_auxiliary_files_are_required(tmp_path, name):
    write(tmp_path)
    path = tmp_path / name
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"original")
    pin = seal(tmp_path)
    _, pinned = load(tmp_path, pin)
    path.write_bytes(b"modified!")
    with pytest.raises(ValueError, match=f"{name} changed after"):
        spec.load_and_validate_checkpoint(tmp_path, release=pinned)
    with pytest.raises(ValueError, match=f"{name} differs from SHA256SUMS"):
        load(tmp_path, pin)
    path.unlink()
    with pytest.raises(FileNotFoundError, match=name):
        load(tmp_path, pin)


@pytest.mark.parametrize("rings", [False, True])
def test_only_raw_engram_tables_wait_for_their_stage(tmp_path, monkeypatch, rings):
    from _dsv41 import one_layer, release as write_release
    from vllm_pqx import dsv41_model as dm, tiering

    text = one_layer()
    pin = write_release(tmp_path, text, rings=rings)
    name = "engram/L0.safetensors"
    path = tmp_path / name
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 1
    path.write_bytes(raw)
    if rings:
        with pytest.raises(ValueError, match=f"{name} differs from SHA256SUMS"):
            load(tmp_path, pin)
    else:
        ck, r = load(tmp_path, pin)
        assert name not in r.fds and r.verified == r.digests.keys() - {name}
        monkeypatch.setattr(dm, "parse_engram_mode", lambda mode: tiering.storage_of(path).kind)
        with pytest.raises(ValueError, match="file sha256 differs"):
            dm.open_engram(NS(checkpoint=ck, release=r), text, [0])
        extra = tmp_path / "engram/L1.safetensors"
        extra.write_bytes(raw)
        pin = seal(tmp_path)
        extra.unlink()
        with pytest.raises(FileNotFoundError, match="engram/L1.safetensors"):
            load(tmp_path, pin)


def test_sidecars_are_hashed_too(tmp_path):
    ple(tmp_path)
    pin = seal(tmp_path)
    _, r = load(tmp_path, pin)
    assert spec.SIDECAR_NGRAM in r.verified


def test_metadata_is_parsed_from_the_verified_bytes(tmp_path, monkeypatch):
    """The path is swapped right after the verified read. The parser must not see the new file."""
    pin = seal(write(tmp_path, index=True))
    r = release.Release(tmp_path, pin)
    real = r.read

    def read_then_swap(name):
        raw = real(name)
        os.replace(tmp_path / name, tmp_path / (name + ".old"))
        (tmp_path / name).write_text("{}")
        return raw

    monkeypatch.setattr(r, "read", read_then_swap)
    assert spec.load_and_validate_checkpoint(tmp_path, release=r).physical_non_pad_keys


def test_manifest_and_pin(tmp_path, monkeypatch):
    pin = seal(write(tmp_path))
    monkeypatch.delenv(release.RELEASE_ENV, raising=False)
    assert release.Release.from_environ(tmp_path) is None
    monkeypatch.setenv(release.RELEASE_ENV, pin.upper())
    r = release.Release.from_environ(tmp_path)
    with pytest.raises(ValueError, match="not in SHA256SUMS"):
        r.digest("absent")
    for bad in ("0" * 64, None):
        with pytest.raises(ValueError, match="differs from PQX_RELEASE_SHA256"):
            release.Release(tmp_path, bad)
    for text, match in (("nonsense\n", "invalid"), ("", "invalid"), (f"{'a' * 64}  x\n{'b' * 64}  x\n", "duplicate")):
        (tmp_path / release.MANIFEST).write_text(text)
        with pytest.raises(ValueError, match=match):
            release.Release(tmp_path, hashlib.sha256(text.encode()).hexdigest())


def weights(value):
    """A checkpoint whose raw tensors depend on value, with the same names, shapes and file size for every value."""
    return dense() | {"norm.weight": ("F32", [4], struct.pack("<4f", *[value] * 4)),
                      "model.layers.0.mlp.experts.1.bias": ("BF16", [2], bytes([value, 64]) * 2)}


@pytest.fixture
def swapped(tmp_path, runtime, monkeypatch):
    """A pinned release behind a symbolic link, and a second directory with other weights."""
    for name, value in (("good", 1), ("evil", 2)):
        (tmp_path / name).mkdir()
        write(tmp_path / name, weights(value), index=True)
    monkeypatch.setenv(release.RELEASE_ENV, seal(tmp_path / "good"))
    live = tmp_path / "live"

    def point(name):
        (tmp_path / "next").symlink_to(name)
        os.replace(tmp_path / "next", live)

    point("good")
    from vllm_pqx import loader
    return NS(live=live, point=point, cfg=configured(runtime, live), loader=runtime.loaders["pqx"](), module=loader, runtime=runtime)


def test_a_path_that_changes_during_the_load_supplies_nothing(swapped):
    """The directory is replaced while the weights load and restored before the last check. Its inodes never change."""
    from safetensors import safe_open

    seen, by_path = {}, {}

    def load_weights(stream):
        swapped.point("evil")
        with safe_open(swapped.live / MODEL, "pt") as file:  # What a loader that opens the path would have used.
            by_path["norm.weight"] = file.get_tensor("norm.weight")
        seen.update(stream)
        swapped.point("good")

    config = NS(quant_config=swapped.cfg, model=NS(load_weights=load_weights))
    swapped.loader.load_model(config, NS(model=str(swapped.live)))
    assert by_path["norm.weight"].tolist() == [2.0] * 4
    assert seen.keys() == weights(1).keys() and seen["norm.weight"].tolist() == [1.0] * 4
    for key, (_, shape, raw) in weights(1).items():
        assert list(seen[key].shape) == shape and seen[key].reshape(-1).view(torch.uint8).numpy().tobytes() == raw


def test_a_shard_that_changes_in_place_during_the_load_is_refused(swapped):
    def load_weights(stream):
        list(stream)
        with open(swapped.live / MODEL, "r+b") as file:
            file.seek(-1, os.SEEK_END)
            file.write(b"\x07")

    config = NS(quant_config=swapped.cfg, model=NS(load_weights=load_weights))
    with pytest.raises(ValueError, match="changed after its digest"):
        swapped.loader.load_model(config, NS(model=str(swapped.live)))


@pytest.mark.parametrize("legacy", (False, True))
def test_only_expert_parallel_loading_needs_the_vllm_filter(tmp_path, runtime, monkeypatch, legacy):
    import vllm_pqx

    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.ep_weight_filter", None)
    vllm_pqx.register()
    assert runtime.registered == [("pqx", runtime.config)]
    write(tmp_path, weights(1), index=True)
    monkeypatch.setenv(release.RELEASE_ENV, seal(tmp_path))
    seen, loader = {}, runtime.loaders["pqx"]()
    config = NS(quant_config=configured(runtime, tmp_path), model=NS(load_weights=seen.update))
    model = NS(model=str(tmp_path))
    for experts in ({0}, set()):
        loader.local_expert_ids = experts
        with pytest.raises(ImportError, match="ep_weight_filter"):
            loader.load_model(config, model)
        assert not seen
    if legacy:
        del loader.local_expert_ids
    else:
        loader.local_expert_ids = None
    assert loader.load_model(config, model) is config.model
    assert seen.keys() == weights(1).keys() and seen["norm.weight"].tolist() == [1.0] * 4


def test_the_loader_serves_only_the_pinned_release(swapped, monkeypatch):
    cfg, model = swapped.cfg, NS(load_weights=lambda stream: seen.extend(k for k, _ in stream))
    seen = []
    with pytest.raises(ValueError, match="is not the pinned release"):
        swapped.loader.load_model(NS(quant_config=cfg, model=model), NS(model=str(swapped.live.parent / "evil")))
    with pytest.raises(ValueError, match="needs a PQX release"):
        swapped.loader.load_model(NS(quant_config=NS(release=None), model=model), NS(model=str(swapped.live)))
    swapped.loader.local_expert_ids = {0}
    swapped.loader.load_model(NS(quant_config=cfg, model=model), NS(model=str(swapped.live)))
    assert seen and not any("experts.1." in key for key in seen)
    for found in ("auto", "safetensors"):
        swapped.runtime.module("vllm.config", get_current_vllm_config=lambda: NS(load_config=NS(load_format=found)))
        with pytest.raises(ValueError, match="only with --load-format pqx"):
            cfg.get_quant_method(swapped.runtime.embedding(), "norm")


def test_header_and_digest_read_one_descriptor(swapped, monkeypatch):
    """The path names other files between the header parse and the digest, and again before the parse of each shard."""
    opened, real, real_shard = [], os.open, spec._read_shard
    monkeypatch.setattr(os, "open", lambda path, *a, **k: opened.append(os.path.basename(path)) or real(path, *a, **k))

    def read_then_swap(path, **kwargs):
        result = real_shard(path, **kwargs)
        swapped.point("evil")
        return result

    monkeypatch.setattr(spec, "_read_shard", read_then_swap)
    _, r = load(swapped.live, os.environ[release.RELEASE_ENV])
    assert opened.count(MODEL) == 1 and r.verified == {MODEL, QCFG, "config.json", INDEX}
    r.verified.clear()
    r.digests[MODEL] = "0" * 64
    with pytest.raises(ValueError, match="differs from SHA256SUMS"):
        r.verify([MODEL])


def test_a_copy_in_another_process_reopens_the_same_files(tmp_path, monkeypatch):
    _, r = load(tmp_path, seal(write(tmp_path, index=True)))
    raw, hashed, real = (tmp_path / MODEL).read_bytes(), [], release.hash_fd
    monkeypatch.setattr(release, "hash_fd", lambda *a: hashed.append(a) or real(*a))
    other = pickle.loads(pickle.dumps(r))
    assert other.fds == {} and other.fd(MODEL) != r.fd(MODEL) and not hashed  # The same inode, size and times.
    (tmp_path / "copy").write_bytes(raw)
    os.replace(tmp_path / "copy", tmp_path / MODEL)
    pickle.loads(pickle.dumps(r)).fd(MODEL)
    assert len(hashed) == 1  # Another file with the same bytes passes the digest.
    (tmp_path / "copy").write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    os.replace(tmp_path / "copy", tmp_path / MODEL)
    with pytest.raises(ValueError, match="differs from SHA256SUMS"):
        pickle.loads(pickle.dumps(r)).fd(MODEL)
    fds = list(r.fds.values())
    r.close()
    assert fds and r.fds == {}
    for fd in fds:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_metadata_size_is_checked_before_the_read(tmp_path, monkeypatch):
    pin = seal(write(tmp_path, index=True))
    r = release.Release(tmp_path, pin)
    monkeypatch.setattr(release, "MAX_METADATA_BYTES", 8)
    monkeypatch.setattr(release, "pread_exact", lambda *a: pytest.fail("the file was read"))
    with pytest.raises(ValueError, match="exceeds metadata limit of 8 bytes"):
        r.read("config.json")


def test_a_sidecar_opened_by_path_must_be_the_verified_file(tmp_path):
    from vllm_pqx import tiering

    ple(tmp_path)
    _, r = load(tmp_path, seal(tmp_path))
    name = spec.SIDECAR_NGRAM
    r.require_same(name, tiering.file_identity(r.fd(name)))
    (tmp_path / "copy").write_bytes((tmp_path / name).read_bytes())
    with open(tmp_path / "copy", "rb") as file, pytest.raises(ValueError, match="not the verified file"):
        r.require_same(name, tiering.file_identity(file.fileno()))
