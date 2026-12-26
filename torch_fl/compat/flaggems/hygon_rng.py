# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Device samplers for Hygon's Native Host wheel."""

import flag_gems
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from torch_fl import _C


__all__ = (
    "bernoulli_tensor_",
    "poisson",
    "standard_gamma",
    "sample_dirichlet",
    "random_from",
    "randperm",
    "randperm_out",
)

_LIBRARY = None


def _seed(device, generator):
    seed = _C._reserve_rng_seed(device.index, generator)
    return seed - (1 << 64) if seed >= 1 << 63 else seed


@triton.jit
def _philox_words(seed, index, counter, domain):
    low = index.to(tl.uint32)
    high = (index >> 32).to(tl.uint32)
    zeros = tl.full(index.shape, 0, tl.uint32)
    # The JIT can specialize a scalar equal to one as a Python integer.
    return tl.philox(
        tl.cast(seed, tl.uint64), low, high, zeros + counter, zeros + domain
    )


@triton.jit
def _uniform(word, FP64: tl.constexpr):
    if FP64:
        return (word.to(tl.float64) + 0.5) * (1.0 / 4294967296.0)
    else:
        return ((word >> 8).to(tl.float32) + 1.0) * (1.0 / 16777216.0)


@triton.jit
def _bernoulli(probs, out, count, seed, FP64: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    probability = tl.load(probs + index, index < count, other=0)
    word, _, _, _ = _philox_words(seed, index, 0, 0)
    draw = _uniform(word, FP64)
    tl.store(out + index, (probability == 1) | (draw < probability), index < count)


def bernoulli_tensor_(out, probs, *, generator=None):
    if out.is_complex() or probs.is_complex():
        raise RuntimeError(
            "bernoulli expects real probabilities and an integral or floating output"
        )
    probs = probs.to(out.device)
    expanded = probs.expand(out.shape)
    if not out.numel():
        return out
    if torch._debug_has_internal_overlap(out) == 1:
        raise RuntimeError("bernoulli output has overlapping elements")
    if not ((probs >= 0) & (probs <= 1)).all().item():
        raise RuntimeError("bernoulli probabilities must be between 0 and 1")
    with torch.flagos.device(out.device):
        result = torch.empty_like(out, memory_format=torch.contiguous_format)
        seed = _seed(out.device, generator)
        block = 256
        _bernoulli[(triton.cdiv(out.numel(), block),)](
            expanded.contiguous(),
            result,
            out.numel(),
            seed,
            probs.dtype == torch.float64,
            block,
        )
    return out.copy_(result)


def poisson(rate, generator=None):
    if not rate.is_floating_point():
        raise RuntimeError("poisson expects floating-point rates")
    if not rate.numel():
        return torch.empty_like(rate)
    if not ((rate >= 0) & rate.isfinite()).all().item():
        raise RuntimeError("poisson rates must be finite and nonnegative")
    with torch.flagos.device(rate.device):
        if generator is not None:
            seed = _seed(rate.device, generator)
            generator = torch.Generator(device=f"cuda:{rate.device.index}").manual_seed(
                seed
            )
        return flag_gems.poisson(rate, generator=generator)


@triton.jit
def _gamma(
    alpha_ptr,
    out,
    count,
    seed,
    TINY: tl.constexpr,
    FP64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    alpha = tl.load(alpha_ptr + index, index < count, other=0)
    if not FP64:
        alpha = alpha.to(tl.float32)
    active = (index < count) & (alpha > 0) & (alpha < float("inf"))
    small = active & (alpha < 1)
    safe_alpha = tl.where(active, alpha, 1.0)
    boosted = tl.where(small, safe_alpha + 1.0, safe_alpha)
    d = boosted - (1.0 / 3.0)
    c = 1.0 / libdevice.sqrt(9.0 * d)
    boost_word, _, _, _ = _philox_words(seed, index, 0, 1)
    scale = tl.where(
        small, libdevice.pow(_uniform(boost_word, FP64), 1.0 / safe_alpha), 1.0
    )
    result = tl.where(
        alpha == 0, TINY, tl.where(alpha == float("inf"), alpha, float("nan"))
    )

    # Marsaglia and Tsang rejection sampling, with independent counters for
    # each element and a separate stream for the small-alpha boost.
    attempt = 0
    while tl.sum(active.to(tl.int32), axis=0) > 0:
        first, second, third, _ = _philox_words(seed, index, attempt, 0)
        radius = libdevice.sqrt(-2.0 * libdevice.log(_uniform(first, FP64)))
        normal = radius * libdevice.cos(6.283185307179586 * _uniform(second, FP64))
        base = 1.0 + c * normal
        v = tl.where(base > 0, base * base * base, 1.0)
        uniform = _uniform(third, FP64)
        square = normal * normal
        quick = uniform < 1.0 - 0.0331 * square * square
        accepted = libdevice.log(uniform) < 0.5 * square + d * (
            1.0 - v + libdevice.log(v)
        )
        done = active & (base > 0) & (quick | accepted)
        result = tl.where(done, tl.maximum(scale * d * v, TINY), result)
        active = active & ~done
        attempt += 1
    tl.store(out + index, result, index < count)


def standard_gamma(alpha, generator=None):
    if not alpha.is_floating_point():
        raise RuntimeError("standard_gamma expects floating-point concentrations")
    result = torch.empty_like(alpha, memory_format=torch.contiguous_format)
    count = alpha.numel()
    if not count:
        return result
    with torch.flagos.device(alpha.device):
        block = 128
        _gamma[(triton.cdiv(count, block),)](
            alpha.contiguous(),
            result,
            count,
            _seed(alpha.device, generator),
            torch.finfo(alpha.dtype).tiny,
            alpha.dtype == torch.float64,
            block,
        )
    return result


def sample_dirichlet(alpha, generator=None):
    samples = standard_gamma(alpha, generator)
    if not samples.numel():
        return samples
    limits = torch.finfo(alpha.dtype)
    normalized = samples / samples.sum(dim=-1, keepdim=True)
    return normalized.clamp(min=limits.tiny, max=1.0 - limits.eps)


@triton.jit
def _random_range(out, count, seed, low, width, BLOCK: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    # Width is passed through a signed host argument. Zero denotes 2**64.
    span = tl.cast(width, tl.uint64)
    divisor = tl.where(span == 0, tl.full((), 1, tl.uint64), span)
    cutoff = (tl.full((), 0, tl.uint64) - divisor) % divisor
    pending = index < count
    attempt = 0
    while tl.sum(pending.to(tl.int32), axis=0) > 0:
        first, second, _, _ = _philox_words(seed, index, attempt, 3)
        word = (first.to(tl.uint64) << 32) | second.to(tl.uint64)
        accept = pending & (word >= cutoff)
        offset = tl.where(span == 0, word, word % divisor)
        value = (offset + tl.cast(low, tl.uint64)).to(tl.int64)
        tl.store(out + index, value, accept)
        pending = pending & (word < cutoff)
        attempt += 1


def _integer_range(dtype, low, high):
    if dtype == torch.bool:
        minimum, maximum = 0, 1
    elif dtype.is_floating_point:
        info = torch.finfo(dtype)
        minimum, maximum = int(info.min), int(2 / info.eps)
        if high is not None:
            maximum = int(info.max)
    else:
        info = torch.iinfo(dtype)
        minimum, maximum = info.min, info.max
    stop = maximum + 1 if high is None else high
    if low >= stop:
        raise RuntimeError(f"random_ expects from={low} to be less than to={stop}")
    if low < minimum or stop - 1 > maximum:
        raise RuntimeError("random_ bounds exceed the output dtype")
    width = stop - low
    return width - (1 << 64) if width >= 1 << 63 else width


def random_from(out, low, high=None, *, generator=None):
    """Fill a Hygon view from the device generator without HIP Torch."""
    if out.is_complex():
        raise RuntimeError("random_ expects a real output dtype")
    width = _integer_range(out.dtype, low, high)
    if not out.numel():
        return out
    if torch._debug_has_internal_overlap(out) == 1:
        raise RuntimeError("random_ output has overlapping elements")
    with torch.flagos.device(out.device):
        result = torch.empty_like(out, memory_format=torch.contiguous_format)
        seed = _seed(out.device, generator)
        block = 256
        _random_range[(triton.cdiv(out.numel(), block),)](
            result, out.numel(), seed, low, width, block
        )
    return out.copy_(result)


@triton.jit
def _shuffle_equal_keys(keys, indices, count, seed, BLOCK: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    key = tl.load(keys + index, index < count, other=0)
    previous = tl.load(keys + index - 1, (index > 0) & (index < count), other=0)
    following = tl.load(keys + index + 1, index + 1 < count, other=0)
    leader = (
        (index + 1 < count) & ((index == 0) | (previous != key)) & (key == following)
    )
    length = tl.where(leader, 2, 0).to(tl.int64)
    scanning = leader
    while tl.sum(scanning.to(tl.int32), axis=0) > 0:
        next_index = index + length
        following = tl.load(keys + next_index, scanning & (next_index < count), other=0)
        scanning = scanning & (next_index < count) & (following == key)
        length += scanning.to(tl.int64)

    # Equal random keys need their own unbiased permutation. The leader owns
    # all swaps in its island, including one that crosses a program boundary.
    attempt = 0
    while tl.sum((length > 1).to(tl.int32), axis=0) > 0:
        active = length > 1
        bound = tl.where(active, length, 1).to(tl.uint64)
        first, second, _, _ = _philox_words(seed, index, attempt, 2)
        word = (first.to(tl.uint64) << 32) | second.to(tl.uint64)
        threshold = (tl.full((), 0, tl.uint64) - bound) % bound
        swap = active & (word >= threshold)
        left = index + length - 1
        right = index + (word % bound).to(tl.int64)
        a = tl.load(indices + left, swap, other=0)
        b = tl.load(indices + right, swap, other=0)
        tl.store(indices + left, b, swap)
        tl.store(indices + right, a, swap)
        length -= swap.to(tl.int64)
        attempt += 1


@triton.jit
def _store_permutation(indices, out, count, stride, BLOCK: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(indices + index, index < count, other=0)
    tl.store(out + index * stride, value, index < count)


def randperm_out(n, *, generator=None, out):
    if n < 0:
        raise RuntimeError("randperm expects a nonnegative length")
    if out.device.type != "flagos":
        raise RuntimeError(
            f"randperm expects a generator for {out.device}, but found flagos"
        )
    if out.is_floating_point():
        max_value = int(2 / torch.finfo(out.dtype).eps)
    else:
        max_value = torch.iinfo(out.dtype).max
    if n > max_value + 1:
        raise RuntimeError(
            "randperm length exceeds the output dtype's integer precision"
        )
    out.resize_(n)
    if n < 2:
        return out.zero_()
    if out.stride(0) == 0:
        raise RuntimeError("randperm output has overlapping elements")
    with torch.flagos.device(out.device):
        keys = torch.empty(n, dtype=torch.int64, device=out.device)
        random_range = getattr(torch.ops.aten.random_, "from")
        random_range(keys, -(1 << 63), None, generator=generator)
        sorted_keys, indices = torch.sort(keys, stable=True)
        block = 256
        grid = (triton.cdiv(n, block),)
        _shuffle_equal_keys[grid](
            sorted_keys, indices, n, _seed(out.device, generator), block
        )
        _store_permutation[grid](indices, out, n, out.stride(0), block)
    return out


def randperm(
    n, *, generator=None, dtype=None, layout=None, device=None, pin_memory=None
):
    out = torch.empty(
        0,
        dtype=dtype if dtype is not None else torch.int64,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
    )
    return randperm_out(n, generator=generator, out=out)


def register():
    global _LIBRARY
    if _LIBRARY is None:
        library = torch.library.Library("aten", "IMPL", "PrivateUse1")
        from torch_fl import _build_config

        if not getattr(_build_config, "NATIVE_VENDOR", False):
            library.impl("random_.from", random_from)
        library.impl("bernoulli_.Tensor", bernoulli_tensor_)
        library.impl("poisson", poisson)
        library.impl("_standard_gamma", standard_gamma)
        library.impl("_sample_dirichlet", sample_dirichlet)
        library.impl("randperm", randperm)
        library.impl("randperm.generator", randperm)
        library.impl("randperm.generator_out", randperm_out)
        _LIBRARY = library
