# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import runpy
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def benchmark():
    return runpy.run_path(
        str(Path(__file__).parents[2] / "benchmarks/soft_lowp_scaled_mm.py")
    )


@pytest.mark.parametrize(
    "ratios,expected",
    [
        ([0.70, 0.70], True),
        ([1.8, 0.699], False),
        ([0.699, 1.8], False),
        ([1.0], False),
        ([], False),
        ([1.8, float("nan")], False),
        ([1.8, float("inf")], False),
    ],
)
def test_scaled_mm_performance_floor_applies_to_every_shape(
    benchmark, ratios, expected
):
    rows = [
        {"shape_mkn": shape, "bf16_ms_over_software_fp8_ms": ratio}
        for shape, ratio in zip(benchmark["PERFORMANCE_SHAPES"], ratios)
    ]
    assert benchmark["passes_bf16_floor"](rows) is expected


@pytest.mark.parametrize(
    "elapsed,timer",
    [
        (0.25, "Mock"),
        (0.0, "synchronized wall"),
        (RuntimeError("device event timing unavailable"), "synchronized wall"),
    ],
)
def test_scaled_mm_benchmark_selects_a_usable_timer(benchmark, elapsed, timer):
    torch = Mock()
    flagos = Mock()
    if isinstance(elapsed, RuntimeError):
        flagos.Event.return_value.elapsed_time.side_effect = elapsed
    else:
        flagos.Event.return_value.elapsed_time.return_value = elapsed
    flagos.memory_stats.return_value = {
        "allocated_bytes": 64,
        "peak_allocated_bytes": 128,
    }
    output = benchmark["measure"](torch, flagos, Mock(), repeats=2)
    torch.Event.assert_not_called()
    assert output["timer"] == timer
    assert output["p50_ms"] > 0
    assert output["peak_temporary_bytes"] == 64
    if timer == "synchronized wall":
        assert flagos.synchronize.call_count == 4
    else:
        assert output["p50_ms"] == elapsed
        assert flagos.synchronize.call_count == 1


@pytest.mark.parametrize("out_variant", [False, True])
def test_scaled_mm_benchmark_records_bf16_operand_devices(benchmark, out_variant):
    import torch

    device = torch.device("meta")
    a = torch.empty((2, 4), dtype=torch.bfloat16, device=device)
    b = torch.empty((4, 3), dtype=torch.bfloat16, device=device)
    kwargs = {"out": a.new_empty((2, 3))} if out_variant else {}
    output, devices = benchmark["_trace_bf16_mm"](
        torch, lambda: torch.mm(a, b, **kwargs), device
    )

    assert output.device == device
    assert devices == [("meta", "meta")]


def test_scaled_mm_benchmark_rejects_an_internal_cpu_bf16_mm(benchmark):
    import torch

    device = torch.device("meta")
    a = torch.ones((2, 4), dtype=torch.bfloat16)
    b = torch.ones((4, 3), dtype=torch.bfloat16)

    def baseline():
        # Simulate an accelerator call returning an accelerator tensor even
        # though the real product comes from a nested CPU call.
        torch.mm(a.to(device), b.to(device))
        return torch.mm(a, b).to(device)

    with pytest.raises(RuntimeError, match="BF16 baseline executes aten::mm on CPU"):
        benchmark["_trace_bf16_mm"](torch, baseline, device)


def test_scaled_mm_benchmark_releases_trace_after_baseline_error(benchmark):
    import torch

    device = torch.device("meta")

    def fail():
        raise RuntimeError("baseline failed")

    # Retain the traceback so the observer cannot rely on being destroyed.
    with pytest.raises(RuntimeError, match="baseline failed") as error:
        benchmark["_trace_bf16_mm"](torch, fail, device)

    a = torch.empty((2, 2), dtype=torch.bfloat16, device=device)
    _, devices = benchmark["_trace_bf16_mm"](torch, lambda: torch.mm(a, a), device)
    assert devices == [("meta", "meta")]
    assert str(error.value) == "baseline failed"


def test_scaled_mm_bench_rejects_a_broadcastable_bf16_output(benchmark, monkeypatch):
    import torch

    run = benchmark["benchmark_bf16"]
    monkeypatch.setitem(run.__globals__, "PERFORMANCE_SHAPES", ((2, 4, 3),))
    # The baseline error used to broadcast this invalid (1, N) result.
    monkeypatch.setattr(torch, "mm", lambda a, b: torch.zeros((1, 3), dtype=a.dtype))
    with pytest.raises(RuntimeError, match="Unexpected BF16 baseline output"):
        run(torch, Mock(), torch.device("cpu"), 1, allocate_output=True)


def test_scaled_mm_bench_retries_both_different_device_timers(benchmark, monkeypatch):
    import torch

    run = benchmark["benchmark_bf16"]
    monkeypatch.setitem(run.__globals__, "PERFORMANCE_SHAPES", ((2, 4, 3),))

    def scaled_mm(a, b, scale_a, scale_b, *, out_dtype):
        return ((a.float() * scale_a) @ (b.float() * scale_b)).to(out_dtype)

    monkeypatch.setattr(torch, "_scaled_mm", scaled_mm)
    wall = benchmark["WALL_TIMER"]
    times = [(0.25, "EventA"), (0.15, "EventB"), (0.40, wall), (0.30, wall)]
    measure = Mock(
        side_effect=[
            {"p50_ms": ms, "timer": timer, "peak_temporary_bytes": 12}
            for ms, timer in times
        ]
    )
    monkeypatch.setitem(run.__globals__, "measure", measure)

    row = run(torch, Mock(), torch.device("cpu"), 1, allocate_output=True)[0]

    assert row["bf16"]["timer"] == row["software_fp8"]["timer"] == wall
    assert row["bf16_ms_over_software_fp8_ms"] == pytest.approx(0.40 / 0.30)
    assert [item.kwargs for item in measure.call_args_list] == [
        {},
        {"use_events": True},
        {"use_events": False},
        {"use_events": False},
    ]
