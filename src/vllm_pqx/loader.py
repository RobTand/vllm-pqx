"""--load-format pqx: vLLM's default loader, but every tensor comes from the descriptor whose bytes were hashed."""

import mmap
import os
from pathlib import Path

import torch
from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

from ._runtime import require_abi2
from .release import LOAD_FORMAT
from .spec_ext import COMPAT_PQX_11, TORCH_TO_WIRE_DTYPE, read_header, require

DTYPES = {wire: getattr(torch, name.removeprefix("torch.")) for name, wire in TORCH_TO_WIRE_DTYPE.items()}


def shard_tensors(release, name):
    """The tensors of one verified shard, as views of a private mapping of its descriptor. They stay valid while used."""
    with release.file(name) as file:
        _, tensors, at = read_header(file)
    data = mmap.mmap(release.fd(name), 0, access=mmap.ACCESS_COPY)
    for key, desc in tensors.items():
        dtype, shape, size = DTYPES[desc["dtype"]], desc["shape"], desc["n_bytes"]
        flat = torch.frombuffer(data, dtype=dtype, count=size // dtype.itemsize, offset=at) if size else torch.empty(0, dtype=dtype)
        yield key, flat.view(shape)
        at += size


@register_model_loader(LOAD_FORMAT)
class PqxModelLoader(DefaultModelLoader):
    def load_model(self, vllm_config, model_config, prefix=""):
        quant = vllm_config.quant_config
        self.release = getattr(quant, "release", None)
        require(self.release is not None, "--load-format pqx needs a PQX release and PQX_RELEASE_SHA256")
        if quant.checkpoint.compat_profile == COMPAT_PQX_11:
            require_abi2()  # Each worker can have a different extension from the process that parsed the config.
        self.shards = sorted(set(quant.checkpoint.key_files.values()))
        return super().load_model(vllm_config, model_config, prefix)

    def download_model(self, model_config):
        pass  # A PQX release is a local directory.

    def _get_weights_iterator(self, source):
        require(Path(source.model_or_path) == self.release.root and not source.subfolder,
                f"{source.model_or_path} is not the pinned release")
        experts = getattr(self, "local_expert_ids", None)
        if experts is not None:
            from vllm.model_executor.model_loader.ep_weight_filter import should_skip_weight

        for i, name in enumerate(self.shards):
            for ahead in self.shards[i:i + 2]:
                os.posix_fadvise(self.release.fd(ahead), 0, 0, os.POSIX_FADV_WILLNEED)
            for key, tensor in shard_tensors(self.release, name):
                unused = source.is_unused_weight is not None and source.is_unused_weight(key)
                if not unused and (experts is None or not should_skip_weight(key, experts)):
                    yield source.prefix + key, tensor

    def load_weights(self, model, model_config):
        super().load_weights(model, model_config)
        self.release.recheck()
        self.release.close()
