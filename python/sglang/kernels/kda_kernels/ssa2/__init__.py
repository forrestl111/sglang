# SPDX-License-Identifier: Apache-2.0
"""SSA2 routing and omitted-block statistics for one video.

The four launchers share the same input/output contract. A launcher owns
the cuSOLVER handle, compiled launches and auxiliary streams for one device.
All persistent storage is independent of the input values. In particular, the
Ritz axes must be fitted anew on each invocation.
"""

from functools import lru_cache
from importlib import import_module
from threading import Lock
from typing import NamedTuple

import torch


class SSA2Plan(NamedTuple):
    # Head-major [H,N,D]. K, V and k_order have one head for native GQA.
    # Orders map sorted positions to original tokens.
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    q_order: torch.Tensor
    k_order: torch.Tensor
    indices: torch.Tensor  # [H,N//64,keep], ascending within a row
    missed: torch.Tensor  # [H,N,D], in sorted query order
    missed_lse: torch.Tensor  # [H,N], natural log


class _DeviceState:
    def __init__(self, device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up SSA2 on this device before CUDA graph capture")
        sm = torch.cuda.get_device_capability(device)
        if sm not in ((9, 0), (10, 0), (10, 3), (12, 0)):
            raise ValueError(f"SSA2 does not support compute capability {sm}")
        module = import_module(f".sm{sm[0]}{sm[1]}", __name__)
        self.runner = module.Runner()
        self.lock = Lock()
        self.stream = torch.cuda.current_stream(device)
        # A private generator leaves the request's noise stream untouched.
        basis = torch.randn(
            (128, 8),
            generator=torch.Generator(device="cpu").manual_seed(0),
            device="cpu",
            dtype=torch.float32,
        )
        self.basis = (basis / basis.norm(dim=0, keepdim=True)).to(device)
        self.ready = self.stream.record_event()

    def prepare(self, qkv, keep, outputs, frame_tokens, *kv):
        # The solver and its workspace cannot be used by concurrent launches.
        # Order only stream changes. Never synchronize the CPU on a CUDA event.
        stream = torch.cuda.current_stream(qkv.device)
        with self.lock:
            if torch.cuda.is_current_stream_capturing():
                # Replays bypass this lock. Only read immutable inputs and use
                # graph-owned scratch, without recording into eager events.
                if qkv.shape[1] != 8:
                    raise RuntimeError(
                        "SSA2 graph capture requires one 8-head GQA group"
                    )
                self.runner.run(qkv, self.basis, keep, *outputs, frame_tokens, *kv)
                return
            if stream != self.stream:
                stream.wait_event(self.ready)
            self.runner.run(qkv, self.basis, keep, *outputs, frame_tokens, *kv)
            self.ready.record(stream)
            self.stream = stream


@lru_cache(maxsize=None)
def _state(device: torch.device):
    return _DeviceState(device)


def _group_inputs(q, k, v, keep, frame_tokens):
    if (
        q.ndim != 3
        or q.shape[1:] != (8, 128)
        or k.shape != (q.shape[0], 1, 128)
        or k.shape != v.shape
        or not q.is_cuda
        or not q.device == k.device == v.device
        or not q.dtype == k.dtype == v.dtype == torch.bfloat16
    ):
        raise ValueError("SSA2 requires one CUDA BF16 group with 8 Q and 1 KV head")

    # Limit the shared permutation to the validated 63-frame prefix and
    # 80% / 75% budgets. All other groups retain per-query-head KV routing.
    if (
        frame_tokens == 3600
        and q.shape[0] == (63 * 3600 // 64) * 64
        and keep in (709, 886)
        and torch.cuda.get_device_capability(q.device) == (10, 3)
        and q.stride()[1:] == (128, 1)
        and k.stride(-1) == v.stride(-1) == 1
        and k.stride(0) == v.stride(0)
        and all(x.data_ptr() % 16 == 0 and x.stride(0) % 8 == 0 for x in (q, k, v))
    ):
        return q, (k, v)
    return torch.stack((q, k.expand_as(q), v.expand_as(q)), dim=2), ()


def ssa2_prepare(
    qkv: torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    keep: int,
    *,
    frame_tokens: int | None = None,
) -> SSA2Plan:
    """Sort within 512-token windows and plan Q64 x K64 attention.

    Accept [T,Y,X,H,3,128] or a block-aligned [N,H,3,128] prefix with
    optional frame_tokens=Y*X. A tuple supplies one [N,8,128] Q and two
    [N,1,128] KV tensors. For each 256-token span, F sampling uses
    the frame containing its first token. Without frame metadata, rotate
    over the entire sequence. Blocks are selected by descending
    score with ties resolved by ascending block ID. For CUDA graph capture,
    warm up the 8-head MAGI-2 group on the capture stream with matching shapes.
    """
    kv = ()
    if isinstance(qkv, tuple):
        qkv, kv = _group_inputs(*qkv, keep, frame_tokens)
    elif (
        not qkv.is_cuda
        or qkv.dtype != torch.bfloat16
        or not qkv.is_contiguous()
        or qkv.data_ptr() % 16
        or qkv.shape[-2:] != (3, 128)
    ):
        raise ValueError("SSA2 requires aligned contiguous CUDA BF16 packed QKV")
    elif qkv.ndim == 6 and frame_tokens is None:
        frame_tokens = qkv.shape[1] * qkv.shape[2]
        qkv = qkv.view(-1, *qkv.shape[3:])
    elif qkv.ndim != 4:
        raise ValueError("SSA2 requires aligned contiguous CUDA BF16 packed QKV")
    tokens, heads = qkv.shape[:2]
    if frame_tokens is None:
        frame_tokens = tokens
    if type(frame_tokens) is not int or frame_tokens <= 0:
        raise ValueError("SSA2 frame_tokens must be positive")
    if tokens % 64 or min(tokens, heads) < 1:
        raise ValueError("SSA2 requires nonempty heads and complete 64-token blocks")
    blocks = tokens // 64
    if type(keep) is not int or not 12 <= keep < blocks:
        raise ValueError("SSA2 requires 12 <= keep < number of key blocks")
    # SM103 widens QKV offsets independently of the score workspace.
    wide_input = torch.cuda.get_device_capability(qkv.device) == (10, 3)
    if heads * blocks * blocks >= 2**31 or (not wide_input and qkv.numel() >= 2**31):
        raise ValueError("SSA2 input exceeds the routing index range")
    device = qkv.device
    kv_heads = 1 if kv else heads

    def rows(h):
        return qkv.new_empty((h, tokens, 128))

    def order(h):
        return torch.empty((h, tokens), device=device, dtype=torch.int32)

    with torch.cuda.device(device):
        outputs = SSA2Plan(
            rows(heads),
            rows(kv_heads),
            rows(kv_heads),
            order(heads),
            order(kv_heads),
            torch.empty((heads, blocks, keep), device=device, dtype=torch.int32),
            rows(heads),
            torch.empty((heads, tokens), device=device, dtype=torch.float32),
        )
        _state(device).prepare(qkv, keep, outputs, frame_tokens, *kv)
    return outputs
