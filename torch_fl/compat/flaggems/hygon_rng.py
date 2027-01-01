# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Device samplers for Hygon's Native Host wheel."""

import math

import flag_gems
import torch
import triton
import triton.language as tl
from flag_gems.utils.random_utils import philox_backend_seed_offset
from triton.language.extra import libdevice

from torch_fl import _C
from torch_fl.accelerator.nvidia._cuda_compat import _CudaPhiloxGenerator


__all__ = (
    "random_from",
    "cauchy_",
    "log_normal_",
    "geometric_",
    "binomial",
    "bernoulli_tensor_",
    "poisson",
    "standard_gamma",
    "sample_dirichlet",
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
def _random_from(
    out, count, low, width, seed, offset, FULL: tl.constexpr, BLOCK: tl.constexpr
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    seed = tl.cast(seed, tl.uint64)
    counter = index + offset
    first, second, _, _ = _philox_words(seed, counter, 0, 3)
    word = (first.to(tl.uint64) << 32) | second.to(tl.uint64)
    if not FULL:
        # Reject the incomplete residue cycle. Each lane owns its retries,
        # including for intervals wider than INT64_MAX.
        bound = tl.cast(width, tl.uint64)
        threshold = (tl.full((), 0, tl.uint64) - bound) % bound
        retry = word < threshold
        attempt = 1
        while tl.sum(retry.to(tl.int32), axis=0) > 0:
            first, second, _, _ = _philox_words(seed, counter, attempt, 3)
            candidate = (first.to(tl.uint64) << 32) | second.to(tl.uint64)
            word = tl.where(retry, candidate, word)
            retry = word < threshold
            attempt += 1
        word = tl.cast(low, tl.uint64) + word % bound
    tl.store(out + index, word.to(tl.int64), index < count)


def random_from(out, low, width, seed):
    with torch.flagos.device(out.device):
        # Each output owns one counter, including all rejection retries.
        offset = 0
        if seed is None:
            seed, offset = philox_backend_seed_offset(out.numel())
        target = (
            out
            if out.is_contiguous()
            else torch.empty_like(out, memory_format=torch.contiguous_format)
        )
        block = 256
        _random_from[(triton.cdiv(out.numel(), block),)](
            target, out.numel(), low, width, seed, offset, width == 0, block
        )
        if target is not out:
            out.copy_(target)
    return out


@triton.jit
def _uniform(word, FP64: tl.constexpr):
    if FP64:
        return (word.to(tl.float64) + 0.5) * (1.0 / 4294967296.0)
    else:
        return ((word >> 8).to(tl.float32) + 1.0) * (1.0 / 16777216.0)


@triton.jit
def _distribution(
    out, count, first, second, seed, offset, KIND: tl.constexpr, BLOCK: tl.constexpr
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    word, angle, _, _ = _philox_words(seed, index + offset, 0, 4)
    # Open-interval draws avoid singularities at either end of the CDF.
    u = _uniform(word, True)
    if KIND == "cauchy":
        value = first + second * libdevice.tan(3.141592653589793 * (u - 0.5))
    elif KIND == "log_normal":
        radius = libdevice.sqrt(-2.0 * libdevice.log(u))
        normal = radius * libdevice.cos(6.283185307179586 * _uniform(angle, True))
        value = libdevice.exp(first + second * normal)
    else:
        value = libdevice.ceil(libdevice.log(u) / first)
    # HCU's BF16 store conversion requires an FP32 input.
    if out.dtype.element_ty == tl.bfloat16:
        value = value.to(tl.float32)
    tl.store(out + index, value, index < count)


def _fill_distribution(out, first, second, kind, generator):
    if not out.numel():
        return out
    if torch._debug_has_internal_overlap(out) == 1:
        raise RuntimeError("distribution output has overlapping elements")
    with torch.flagos.device(out.device):
        target = (
            out
            if out.is_contiguous()
            else torch.empty_like(out, memory_format=torch.contiguous_format)
        )
        if generator is None:
            seed, offset = philox_backend_seed_offset(out.numel())
        else:
            seed, offset = _seed(out.device, generator), 0
        block = 256
        _distribution[(triton.cdiv(out.numel(), block),)](
            target, out.numel(), first, second, seed, offset, kind, block
        )
        if target is not out:
            out.copy_(target)
    return out


def cauchy_(out, median=0.0, sigma=1.0, *, generator=None):
    if not sigma > 0:
        raise RuntimeError("cauchy_ expects sigma > 0.0")
    if not out.is_floating_point():
        raise RuntimeError("cauchy_ expects a floating-point tensor")
    return _fill_distribution(out, median, sigma, "cauchy", generator)


def log_normal_(out, mean=1.0, std=2.0, *, generator=None):
    if not std > 0:
        raise RuntimeError("log_normal_ expects std > 0.0")
    if not out.is_floating_point():
        raise RuntimeError("log_normal_ expects a floating-point tensor")
    return _fill_distribution(out, mean, std, "log_normal", generator)


def geometric_(out, p, *, generator=None):
    if not 0 < p < 1:
        raise RuntimeError("geometric_ expects p to be in (0, 1)")
    if out.is_complex() or out.dtype == torch.bool:
        raise RuntimeError("geometric_ expects an integer or floating-point output")
    return _fill_distribution(out, math.log1p(-p), 0.0, "geometric", generator)


def binomial(count, prob, generator=None):
    if not count.is_floating_point() or not prob.is_floating_point():
        raise ValueError("binomial only supports floating-point dtypes")
    if count.device != prob.device or count.dtype != prob.dtype:
        raise RuntimeError("binomial expects matching devices and dtypes")
    shape = torch.broadcast_shapes(count.shape, prob.shape)
    if 0 in shape:
        return count.new_empty(shape)
    with torch.flagos.device(count.device):
        if generator is not None:
            # FlagGems reads a two-word Philox state, not the larger
            # PrivateUse1 generator state. Keep this draw off the default stream.
            generator = _CudaPhiloxGenerator(_seed(count.device, generator))
        return flag_gems.binomial(count, prob, generator=generator)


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
            # FlagGems reads and advances a private pair of Philox words.
            generator = _CudaPhiloxGenerator(_seed(rate.device, generator))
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
        library.impl("cauchy_", cauchy_)
        library.impl("log_normal_", log_normal_)
        library.impl("geometric_", geometric_)
        library.impl("binomial", binomial)
        library.impl("bernoulli_.Tensor", bernoulli_tensor_)
        library.impl("poisson", poisson)
        library.impl("_standard_gamma", standard_gamma)
        library.impl("_sample_dirichlet", sample_dirichlet)
        library.impl("randperm", randperm)
        library.impl("randperm.generator", randperm)
        library.impl("randperm.generator_out", randperm_out)
        _LIBRARY = library
