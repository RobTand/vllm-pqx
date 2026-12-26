"""vLLM's NixlConnector on the RDMA port that the kernel routes to one named peer. Use it for one full engine on each host:

    --kv-cache-host-pinned --kv-transfer-config '{"kv_connector": "PqxNixlConnector", "kv_connector_module_path":
      "vllm_pqx.nixl_fabric", "kv_role": "kv_both", "kv_connector_extra_config": {"peer": "<address of the other host>"}}'
"""

import os

from vllm.distributed.kv_transfer.kv_connector.v1.nixl import NixlConnector

from .spec_ext import require
from .tiering import fabric_to


class PqxNixlConnector(NixlConnector):
    def __init__(self, vllm_config, role, kv_cache_config):
        peer = vllm_config.kv_transfer_config.kv_connector_extra_config.get("peer")
        require(isinstance(peer, str) and peer, "PqxNixlConnector needs the address of its peer")
        link = fabric_to(peer)
        require(link["rdma_device"] is not None, f"no RDMA device reaches {peer} from {link['local']}")
        # UCX reads its device when the NIXL agent starts, and vLLM's handshake listens on the other one.
        for name, value in (("UCX_NET_DEVICES", f"{link['rdma_device']}:{link['port']}"), ("VLLM_NIXL_SIDE_CHANNEL_HOST", link["local"])):
            require(os.environ.setdefault(name, value) == value, f"{name}={os.environ[name]}, but {value} reaches {peer}")
        super().__init__(vllm_config, role, kv_cache_config)
