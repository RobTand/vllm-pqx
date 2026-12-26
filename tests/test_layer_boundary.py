import ast
import ipaddress
import os
from pathlib import Path
import re
import subprocess
import sys
from graphlib import TopologicalSorter
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
FORBIDDEN_MODULES = {
    "exllama" + "v3",
    "exllama" + "v3_ext",
    "option" + "b_moe_ext",
    "pqx_moe_ext",
}
FORBIDDEN_TEXT = (
    "turbo" + "derp",
    "adel " + "johar",
    "rocm_wmma_" + "gemm",
    "exllama" + "v3",
    "third_party_" + "notices",
)


def tracked_files():
    listing = os.getenv("PQX_TEST_TRACKED_FILES")
    data = (Path(listing).read_bytes() if listing else
            subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT))
    return [ROOT / os.fsdecode(name) for name in data.split(b"\0") if name]


def test_imports():
    dag = TopologicalSorter()
    for path in tracked_files():
        if path.parent != SRC / "vllm_pqx" or path.suffix != ".py":
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                names = [node.module] if node.module else [n.name for n in node.names]
                if node.level:
                    dag.add(path.stem, *names)
            elif isinstance(node, ast.Import):
                names = [n.name for n in node.names]
            elif isinstance(node, ast.Call) and ast.unparse(node.func).split(".")[-1] in {"import_module", "__import__"}:
                names = [ast.literal_eval(node.args[0])]
            else:
                continue
            for name in names:
                assert name.split(".")[0] not in FORBIDDEN_MODULES, (path, name)
    tuple(dag.static_order())


def test_cold_import():
    blocked = FORBIDDEN_MODULES | {
        "torch", "vllm", "pqx_ext", "jsonschema", "zstandard", "numpy", "safetensors",
    }
    code = f"""
import sys
class Block:
    def find_spec(self, name, *args):
        assert name.split('.')[0] not in {blocked!r}, name
sys.meta_path.insert(0, Block())
import vllm_pqx
from vllm_pqx import stacked_linear, _runtime, spec_ext, tp_spans, spec, runtime_contract, delegate, ring, tiering, release, uva_gather
assert callable(vllm_pqx.register)
assert not {blocked!r}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-B", "-S", "-c", code], check=True,
                   env={**os.environ, "PYTHONPATH": str(SRC)})


def test_tracked_text():
    license_text = (ROOT / "LICENSE").read_text()
    assert license_text.count("Permission is hereby granted, free of charge") == 1
    assert "Copyright (c) 2026 PrismaQuant Contributors" in license_text
    assert not (ROOT / ("THIRD_PARTY_" + "NOTICES.md")).exists()
    for path in tracked_files():
        if path.parent == ROOT / "tests" / "fixtures" / "urtq1" and path.suffix == ".zip":
            with ZipFile(path) as archive:
                texts = [archive.read(name).decode() for name in archive.namelist()
                         if name.endswith((".py", ".json"))]
                texts.extend(archive.namelist())
        else:
            texts = [path.read_text()]
        data = "\n".join((str(path.relative_to(ROOT)), *texts)).lower()
        for token in FORBIDDEN_TEXT:
            assert token not in data, (path, token)
        for part in ("home", "mnt", "tmp", "root", "var"):
            assert f"/{part}/" not in data, path
        assert "icloud" + ".com" not in data, path
        assert not re.search(r"\ba?g" + r"pl\b", data), path
        for candidate in re.findall(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", data):
            assert not ipaddress.ip_address(candidate).is_private, path
