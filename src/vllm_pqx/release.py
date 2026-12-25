"""One digest from outside the artifact vouches for every byte of it: the digest of the release's SHA256SUMS file."""

import hashlib
import os
import re
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .spec_ext import MAX_METADATA_BYTES, require

RELEASE_ENV = "PQX_RELEASE_SHA256"
MANIFEST = "SHA256SUMS"
LOAD_FORMAT = "pqx"  # loader.PqxModelLoader, the only loader that reads the verified descriptors.
BLOCK = 1 << 24


def identity(fd):
    st = os.fstat(fd)
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def pread_exact(fd, length, offset=0) -> bytes:
    out = bytearray()
    while len(out) < length:
        block = os.pread(fd, length - len(out), offset + len(out))
        require(bool(block), "short read")
        out += block
    return bytes(out)


def hash_fd(fd, size, head=b""):
    """SHA-256 of a whole file through one descriptor. head is what the caller already read and will parse."""
    digest, pos = hashlib.sha256(head), len(head)
    while pos < size:
        block = os.pread(fd, min(BLOCK, size - pos), pos)
        require(bool(block), "short read while hashing")
        digest.update(block)
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, pos, len(block), os.POSIX_FADV_DONTNEED)  # On UMA the page cache is the device pool.
        pos += len(block)
    return digest.hexdigest()


def _close_all(fds):
    while fds:
        os.close(fds.popitem()[1])


class Release:
    """The files of a pinned release. Each one is opened once, and the header parser, the digest and the weight loader
    all read that descriptor. A path that changes during the load therefore supplies nothing."""

    def __init__(self, root, pin):
        self.root, self.pin, self.seen, self.verified = Path(root), (pin or "").lower(), {}, set()
        self._open()
        raw = self._small(MANIFEST)
        require(hashlib.sha256(raw).hexdigest() == self.pin, f"{MANIFEST} differs from {RELEASE_ENV}")
        rows = [re.fullmatch(r"([0-9a-f]{64}) [ *](?:\./)?(.+)", line) for line in raw.decode().splitlines()]
        require(bool(rows) and all(rows), f"invalid {MANIFEST}")
        self.digests = {row[2]: row[1] for row in rows}
        require(len(self.digests) == len(rows), f"duplicate name in {MANIFEST}")

    @classmethod
    def from_environ(cls, root):
        pin = os.environ.get(RELEASE_ENV)
        return cls(root, pin) if pin else None

    def _open(self):
        self.fds = {}
        weakref.finalize(self, _close_all, self.fds)

    def __getstate__(self):
        return {k: v for k, v in vars(self).items() if k != "fds"}

    def __setstate__(self, state):
        vars(self).update(state)
        self._open()

    def fd(self, name):
        """The one descriptor of a file. vLLM copies the config to its workers, and a copy opens the file again: the same
        unchanged file has the same identity, and any other file must pass the digest again."""
        if name not in self.fds:
            self.fds[name] = os.open(self.root / name, os.O_RDONLY | os.O_CLOEXEC)
            now = identity(self.fds[name])
            if self.seen.setdefault(name, now) != now:
                self.seen[name] = now
                if name in self.verified:
                    self.verify([name])
        return self.fds[name]

    def file(self, name):
        """A new unbuffered binary file object at the start of the same open file."""
        file = os.fdopen(os.dup(self.fd(name)), "rb", buffering=0)
        file.seek(0)
        return file

    def digest(self, name):
        require(name in self.digests, f"{name} is not in {MANIFEST}")
        return self.digests[name]

    def _small(self, name):
        size = os.fstat(self.fd(name)).st_size
        require(size <= MAX_METADATA_BYTES, f"{name} exceeds metadata limit of {MAX_METADATA_BYTES} bytes")
        return pread_exact(self.fd(name), size)

    def read(self, name) -> bytes:
        """The bytes that were verified. Parse these, never the path again."""
        raw = self._small(name)
        require(hashlib.sha256(raw).hexdigest() == self.digest(name), f"{name} differs from {MANIFEST}")
        return raw

    def verify(self, names, workers=8):
        """Hash whole files in parallel. A file must keep the identity that it had when it was opened, so bytes that were
        parsed before the hash are the bytes that the hash covers."""
        def one(name):
            fd = self.fd(name)
            require(hash_fd(fd, os.fstat(fd).st_size) == self.digest(name), f"{name} differs from {MANIFEST}")
            require(identity(fd) == self.seen[name], f"{name} changed while it was hashed")

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(one, names))
        self.verified.update(names)

    def recheck(self):
        """After the last read: the open files still have their verified content."""
        for name in self.verified:
            require(identity(self.fd(name)) == self.seen[name], f"{name} changed after its digest was verified")

    def require_same(self, name, file_id):
        """A reader that opened a verified file by its path must have found that same file."""
        require(name in self.verified and tuple(file_id) == self.seen[name][:len(file_id)],
                f"{name}: the open file is not the verified file")

    def close(self):
        _close_all(self.fds)
