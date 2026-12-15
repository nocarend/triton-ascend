"""TLA 3-in-1 test: plt (native dynamic prefix predicate, ave.hir.plt).

plt(value) maps to a single ave.hir.plt: lanes [0, value) are true and the
rest false.  It returns (mask, value - 64) with the second result as a scalar
int32.  N is a runtime scalar argument; values cover the empty prefix, a
partial chunk, the full chunk and a value past the chunk.

Stages: ir (offline HIVM), compile (kernel artifacts), run (numerics).
Rows: value=0 (all false), 20 (partial), 64 (all true), 65 (past the chunk).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import triton
import triton.language as tl
import triton.language.extra.tla as tla
from utils.tla_test_utils import (
    get_stages,
    compile_offline,
    lower_offline,
    check_lowered_ir,
    check_compile_artifacts,
)

SHAPE = dict(lanes=64)
SIGNATURE = {"O": "*u32", "N": "i32"}
VALUES = (0, 20, 64, 65)


@tla.jit
def plt_test(O, N):
    o = tla.alloc((SHAPE["lanes"], ), tl.uint32, space="ub")
    with tla.scope.simd():
        ones = tla.simd.vdup(1, tl.uint32)
        zeros = tla.simd.vdup(0, tl.uint32)
        mask, _ = tla.simd.plt(N)
        tla.simd.vsts(o[0], tla.simd.vsel(mask, ones, zeros))
    tla.store_ub_to_gm(o, tla.view(O, (SHAPE["lanes"], )))


def test_ir(output_dir=None):
    module, ctx = compile_offline(plt_test, SIGNATURE, {}, output_dir=output_dir)
    text = str(module)
    assert text.count("ave.hir.plt") == 1, "plt must emit one ave.hir.plt"
    text = str(lower_offline(module, ctx, output_dir=output_dir))
    check_lowered_ir(text, loads=0, stores=1, buffers=None, extra=("ave.hir.plt", ))
    print("IR PASS: plt emits one ave.hir.plt")


def _launch(value):
    out = torch.empty((SHAPE["lanes"], ), dtype=torch.uint32, device="npu")
    plt_test[(1, )](out, value)
    torch.npu.synchronize()
    ref = torch.zeros((SHAPE["lanes"], ), dtype=torch.int64)
    ref[:max(0, min(value, SHAPE["lanes"]))] = 1
    return out, ref.to(torch.uint32)


def test_compile():
    _launch(VALUES[1])
    artifacts = check_compile_artifacts()
    assert artifacts, "no .o/.npubin artifact in TRITON_CACHE_DIR"
    print("COMPILE PASS: plt generated artifacts", len(artifacts), "->", artifacts[0])


def test_run():
    for value in VALUES:
        out, ref = _launch(value)
        torch.testing.assert_close(out.cpu().view(torch.int32), ref.view(torch.int32), rtol=0, atol=0)
    print("PLT OK: dynamic prefix predicate exact bits for", VALUES)


def main():
    do_ir, do_compile, do_run = get_stages()
    if do_ir:
        test_ir()
    if do_compile:
        test_compile()
    if do_run:
        test_run()
    print("ALL PASS: plt", "ir" if do_ir else "", "compile/run" if do_run else "compile" if do_compile else "")


if __name__ == "__main__":
    main()
