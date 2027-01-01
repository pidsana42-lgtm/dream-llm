"""Run each CPU RSS case in a fresh process. Execute from the repository root."""
import argparse
import itertools
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import torch
from torch import nn

from dream_subspace import NullspaceOptimizerWrapper, extract_bos_subspace_dual_gram


def peak_bytes():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def gram_case(n, d, rank):
    rng = torch.Generator().manual_seed(71)
    x = torch.randn(n, d, generator=rng)
    before = peak_bytes()
    start = time.perf_counter()
    result = extract_bos_subspace_dual_gram(x, rank)
    return {
        "operation": "dual_gram", "shape": [n, d], "rank": rank, "seed": 71, "dtype": "float32",
        "elapsed_s": time.perf_counter() - start, "peak_rss_before_bytes": before,
        "peak_rss_bytes": peak_bytes(), "gram_bytes_formula": n * n * x.element_size(),
        "dense_gram_bytes_formula": d * d * x.element_size(), "basis_bytes": result.U.numel() * result.U.element_size(),
        "method": result.method,
    }


def anchor_case(mode):
    torch.manual_seed(71)
    rows, width, rank, chunk = 1024, 8192, 32, 32
    weight = nn.Linear(width, rows, bias=False)
    basis = torch.linalg.qr(torch.randn(width, rank)).Q
    optimizer = torch.optim.SGD(weight.parameters(), lr=.002, momentum=.9)
    before = peak_bytes()
    start = time.perf_counter()
    wrapper = NullspaceOptimizerWrapper(optimizer, {"w": weight}, {"w": basis}, anchor_mode=mode, chunk_rows=chunk)
    anchor = wrapper.projectors[0][2]
    after_anchor = peak_bytes()
    for _ in range(12):
        weight.weight.grad = torch.randn_like(weight.weight)
        wrapper.step()
    return {
        "operation": f"{mode}_anchor", "shape": [rows, width], "rank": rank, "seed": 71,
        "dtype": "float32", "backend": "cpu", "steps": 12, "elapsed_s": time.perf_counter() - start,
        "chunk_rows": chunk, "anchor_bytes": anchor.numel() * anchor.element_size(),
        "correction_matrix_bytes_per_chunk_formula": chunk * width * weight.weight.element_size(),
        "anchor_error_bytes_per_chunk_formula": chunk * rank * weight.weight.element_size(),
        "cpu_device_transfer_bytes": 0, "peak_rss_before_bytes": before,
        "peak_rss_after_anchor_bytes": after_anchor, "peak_rss_bytes": peak_bytes(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.case:
        op, *dims = args.case
        result = gram_case(*map(int, dims)) if op == "gram" else anchor_case(op)
        print(json.dumps(result))
        return

    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(root / "src"), "OMP_NUM_THREADS": "1"}
    cases = [["gram", *map(str, dims)] for dims in itertools.product(
        [128, 256, 512], [14336, 28672], [16, 64, 128]
    )] + [["sketch"], ["full"]]
    for case in cases:
        result = subprocess.check_output([sys.executable, __file__, "--case", *case], env=env, text=True)
        print(result, end="", flush=True)


if __name__ == "__main__":
    main()
