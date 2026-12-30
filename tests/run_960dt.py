"""Compile or run the MX GEMM and sparse MQA smoke cases. See tests/run_960dt.sh."""
import argparse
import csv
from contextlib import nullcontext
from pathlib import Path

import torch
import torch_npu
import deep_gemm as dg
from deep_gemm.testing.bench import bench_msprof, close_persistent_profiler
from deep_gemm.testing.disable_fallback import disable_cpu_fallback
from deep_gemm.testing.par_compile import dry_run
from generators import GemmTestDesc, GemmType, Major, reset_seed
from test_attention import run_sparse_mqa_logits_case
from utils import assert_equal, calc_diff


# FP4, paged, queries, average KV length, block size, capacity, unaligned starts.
CASES = [
    (True, False, 33, 16387, 16, 1024, True),
    (True, False, 9, 640, 16, 128, False),
    (True, False, 1025, 8192, 8, 512, True),
    (False, False, 1025, 8192, 8, 512, False),
    (True, True, 31, 16387, 16, 1024, False),
    (True, True, 129, 8192, 8, 512, False),
    (False, True, 129, 8192, 8, 512, False),
]


def gemm(args, record):
    m, k, n = args.mkn
    test = GemmTestDesc(GemmType.Normal, torch.float8_e4m3fn, torch.float4_e2m1fn_x2,
                        torch.bfloat16, (m, n, k), Major.K, Major.K, recipe=(1, 1, 32))
    print(f'MXFP8 x MXFP4 NT: {m=} {k=} {n=} recipe={test.recipe}')
    _, a, b, _, ref, _ = test.generate(device='meta' if args.compile_only else 'npu')
    assert a[0].dtype == torch.float8_e4m3fn and b[0].dtype == torch.int8
    assert b[0].shape == (n, k // 2)
    for data, scale in (a, b):
        assert scale.shape == (data.size(0), k // 32)
    out = torch.full_like(ref, float('nan'))
    recipes = dict(recipe_a=test.a_recipe, recipe_b=test.b_recipe)

    def run():
        dg.fp8_fp4_gemm_nt(a, b, out, **recipes)

    run()
    if args.compile_only:
        return
    torch.npu.synchronize()
    assert_equal(out, ref, 'MXFP8 x MXFP4 vs decoded FP32 reference', threshold=1e-5)
    if args.aclnn:
        acl = torch.empty_like(out)
        dg.aclnn_fp8_fp4_gemm_nt(a, b, acl, None, **recipes)
        assert_equal(out, acl, 'MXFP8 x MXFP4 vs ACLNN', threshold=1e-5)
        print('ACLNN diff:', calc_diff(out, acl))
    record('gemm', run, 'fp8_dequant_gemm_impl', calc_diff(out, ref), m * n, 2 * m * n * k)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=['all', 'gemm', 'sparse'], default='all')
    parser.add_argument('--mkn', type=int, nargs=3, default=(128, 7168, 4096))
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--output', type=Path, default=Path('result.csv'))
    parser.add_argument('--aclnn', action='store_true', help='also check the ACLNN mixed GEMM')
    parser.add_argument('--backend', choices=['persistent', 'slow'], help='bench_msprof backend')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--compile-only', action='store_true')
    mode.add_argument('--bench', action='store_true', help='profile kernels with warm L2 after accuracy checks')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Run without python -O: accuracy checks use assertions')
    m, k, n = args.mkn
    if min(args.mkn) <= 0 or k % 32 or n % 16:
        parser.error('Use positive M, K, N with K divisible by 32 and N divisible by 16')
    torch.npu.set_device(args.device)
    disable_cpu_fallback()
    arch = dg.get_npu_arch()
    print(torch.npu.get_device_name(args.device), torch.__version__, torch_npu.__version__)
    print('DeepGEMM:', dg.__file__, 'arch:', arch, 'cores:', dg.get_num_sms())
    if arch not in (3510, 9201):
        raise RuntimeError(f'Expected 960DT (9201) or a 950 regression device (3510), got {arch}')
    # The raw persistent parser currently requires profiler platform_version 15.
    backend = args.backend or ('slow' if arch == 9201 else 'persistent')
    if args.bench:
        print('bench_msprof:', backend, 'warmups=10 tests=30 flush_l2=False')
    assert Path(dg.__file__).resolve().parents[1] == Path(__file__).resolve().parents[1]
    jobs = []
    if args.suite != 'sparse':
        jobs.append((f'mxfp8_mxfp4_m{m}_k{k}_n{n}', None))
    if args.suite != 'gemm':
        for i, case in enumerate(CASES):
            fp4, paged, nq = case[:3]
            name = f'{"paged" if paged else "sparse"}_fp{4 if fp4 else 8}_q{nq}'
            jobs.append((name, i))

    # Never overwrite numerical results with a compile-only pass.
    with (nullcontext() if args.compile_only else args.output.open('w', newline='')) as stream:
        if stream:
            writer = csv.writer(stream)
            writer.writerow(['testcase_id', 'arch', 'phase', 'kernel', 'valid', 'diff', 'elapsed_us', 'tflops', 'backend'])

        def record(phase, fn, kernel, diff, count, flops=None):
            assert count > 0
            us = tflops = ''
            if args.bench:
                prof = bench_msprof(fn, kernel_names=kernel, num_warmups=10, num_tests=30,
                                    flush_l2=False, backend=backend)
                us = prof.dur_us
                assert us > 0
                if flops:
                    tflops = prof.tflops(flops)
            print(name, phase, 'PASS', f'{diff=:.8g}' if diff is not None else '', f'{us:.4f} us' if us else '',
                  f'{tflops:.2f} TFLOPS' if tflops else '')
            writer.writerow([name, arch, phase, kernel, count, diff, us, tflops, backend if args.bench else ''])
            stream.flush()

        def collect(prepare_or_first, compute, kernel, diff, count):
            if paged:
                record('first', prepare_or_first, kernel, diff, count)
            else:
                record('metadata', prepare_or_first, 'sparse_mqa_logits_metadata', None, count)
            record('reuse' if paged else 'sparse', compute, kernel, diff, count)

        with dry_run() if args.compile_only else nullcontext():
            for name, i in jobs:
                print('Testing:', name, flush=True)
                if i is None:
                    gemm(args, record)
                else:
                    reset_seed(71 + i)
                    case = CASES[i]
                    paged = case[1]
                    run_sparse_mqa_logits_case(32, *case[:-1], skip_prof=True,
                                               use_unaligned_ks=case[-1], compile_only=args.compile_only,
                                               collect_sparse=collect)
    print('COMPILED' if args.compile_only else 'PASS', len(jobs), 'cases')


if __name__ == '__main__':
    try:
        main()
    finally:
        close_persistent_profiler()
