"""Run with torchrun across multiple HCCL layer-0 groups."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist


def run(case, tokens, routing):
    case.create_inputs(tokens)
    if routing == 'concentrated':
        # More than a ring of M blocks on one rank. Other ranks receive no rows.
        case.buffer.topk_idx[:tokens].copy_(torch.arange(case.buffer.num_topk, device='npu').expand_as(case.buffer.topk_idx[:tokens]))
    elif routing == 'masked':
        case.buffer.topk_idx[:tokens, 1::2] = -1
    counts = torch.zeros(case.buffer.num_experts // dist.get_world_size(), dtype=torch.int32, device='npu')
    case.y.fill_(float('nan'))
    output = case.run_fused(counts, low_latency=True)
    return output.cpu(), counts.cpu()


def main():
    # Isolate rank 0's compilation so an old cache cannot hide an MTE-only run.
    if int(os.environ['RANK']) == 0:
        cache = TemporaryDirectory()
        os.environ['DG_JIT_CACHE_DIR'] = cache.name
    from test_mega_moe import MegaMoECase

    torch.npu.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group(backend='hccl')
    world = dist.get_world_size()
    if world <= int(os.environ['LOCAL_WORLD_SIZE']):
        raise ValueError('Run on at least two nodes')
    case = MegaMoECase(dist.group.WORLD, 5120, 2304, world * 7, 6, 32768, 1, with_baseline=False)
    # Run the original MTE specialization on the same inputs before enabling URMA.
    sizes = (32, 64, 128, 129, 137, 256, 257, 512, 513, 1024, 1025)
    cases = [(n, 'uniform') for n in sizes]
    cases.extend([(128, 'concentrated'), (256, 'concentrated'), (64, 'masked'), (513, 'masked')])
    try:
        expected = [run(case, *args) for args in cases]
        case.buffer.enable_urma()
        for index in [*range(len(cases)), 0]:
            actual = run(case, *cases[index])
            torch.testing.assert_close(actual, expected[index], rtol=0, atol=0)
            if dist.get_rank() == 0:
                print('PASS', *cases[index], flush=True)
        if dist.get_rank() == 0:
            kernels = Path(cache.name).glob('cache/mega_moe.*/kernel.asc')
            assert any('#define DG_MEGA_MOE_URMA' in path.read_text() for path in kernels), 'URMA was never selected'
    finally:
        case.buffer.destroy()
        if dist.get_rank() == 0:
            cache.cleanup()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
