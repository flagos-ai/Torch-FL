# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch_fl  # noqa: F401


def _check_to_dense(indices, values, size, *, is_coalesced=False):
    expected = torch.sparse_coo_tensor(
        indices, values, size, is_coalesced=is_coalesced
    ).to_dense()
    device = torch.device("flagos:0")
    sparse = torch.sparse_coo_tensor(
        indices.to(device), values.to(device), size, is_coalesced=is_coalesced
    )
    actual = sparse.to_dense()
    assert actual.device == sparse.device
    assert actual.layout == torch.strided
    assert actual.dtype == values.dtype
    assert actual.shape == size
    assert sparse.is_coalesced() == is_coalesced
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(sparse._indices().cpu(), indices, rtol=0, atol=0)
    torch.testing.assert_close(sparse._values().cpu(), values, rtol=0, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float32,
        torch.float16,
        torch.bfloat16,
        torch.int64,
        torch.int16,
        torch.int8,
        torch.uint8,
        torch.bool,
    ],
)
def test_sparse_coo_to_dense_accumulates_hybrid_values(dtype):
    indices = torch.tensor([[2, 0, 2, 0], [0, 2, 0, 1]]).t().contiguous().t()
    values = torch.tensor([[0, 2, -1, 4], [120, 0, 120, -5]]).to(dtype).t()
    _check_to_dense(indices, values, (3, 4, 2))


@pytest.mark.anyplatform
def test_sparse_coo_to_dense_accumulates_many_boolean_duplicates():
    indices = torch.zeros((1, 256), dtype=torch.int64)
    values = torch.ones((256,), dtype=torch.bool)
    _check_to_dense(indices, values, (2,))


@pytest.mark.anyplatform
def test_sparse_coo_to_dense_accumulates_complex_components():
    indices = torch.tensor([[1, 0, 1]])
    values = torch.tensor([2 + 3j, 4 - 2j, -1 + 5j], dtype=torch.complex64)
    _check_to_dense(indices, values, (3,))


@pytest.mark.anyplatform
def test_sparse_coo_to_dense_with_coalesced_coordinates():
    indices = torch.tensor([[0, 0, 2], [0, 3, 2], [3, 1, 0]])
    values = torch.tensor([-5.0, 7.0, 8.0])
    _check_to_dense(indices, values, (3, 4, 5), is_coalesced=True)


@pytest.mark.anyplatform
@pytest.mark.parametrize("size", [(), (2,)], ids=["scalar", "dense_block"])
def test_sparse_coo_to_dense_with_no_sparse_dimensions(size):
    indices = torch.empty((0, 3), dtype=torch.int64)
    values = torch.arange(3 * (2 if size else 1), dtype=torch.float32).view(3, *size)
    _check_to_dense(indices, values, size)


@pytest.mark.anyplatform
@pytest.mark.parametrize(
    "indices_shape,values_shape,size",
    [
        pytest.param((2, 0), (0,), (3, 4), id="no_entries"),
        pytest.param((2, 1), (1, 0), (3, 4, 0), id="empty_dense_block"),
        pytest.param((2, 0), (0,), (0, 4), id="empty_sparse_dimension"),
    ],
)
def test_sparse_coo_to_dense_with_empty_input(indices_shape, values_shape, size):
    indices = torch.zeros(indices_shape, dtype=torch.int64)
    values = torch.empty(values_shape)
    _check_to_dense(indices, values, size, is_coalesced=True)


@pytest.mark.anyplatform
def test_sparse_coo_to_dense_rejects_dtype_argument():
    sparse = torch.sparse_coo_tensor((3, 4), device="flagos:0")
    with pytest.raises(RuntimeError, match="dtype argument is not supported"):
        sparse.to_dense(dtype=sparse.dtype)


@pytest.mark.anyplatform
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_sparse_coalesce_rows(dtype):
    indices = torch.tensor([[3, 1, 3, 0, 1]])
    values = torch.arange(20, dtype=dtype).reshape(5, 4)

    def run(device):
        x = torch.sparse_coo_tensor(indices.to(device), values.to(device), (7, 4))
        result = x.coalesce()
        assert not x.is_coalesced()
        assert result.is_coalesced()
        assert result.device == x.device and result.shape == x.shape
        return result.indices().cpu(), result.values().cpu()

    torch.testing.assert_close(run("flagos:0"), run("cpu"))


@pytest.mark.anyplatform
@pytest.mark.parametrize("empty", [False, True])
def test_sparse_matrix_products(empty):
    def run(device):
        def matrix(i, v, shape):
            return torch.sparse_coo_tensor(
                torch.tensor(i, device=device), torch.tensor(v, device=device), shape
            )

        a = matrix([[1, 0, 0, 0], [2, 0, 0, 2]], [3.0, 1.0, 2.0, -1.0], (2, 4))
        b = matrix(
            [[1, 3, 3] if empty else [2, 0, 2], [1, 0, 0]],
            [2.0, 1.0, 3.0],
            (4, 3),
        )
        c = torch.sparse.mm(a, b)
        assert c.is_sparse and c.is_coalesced() and c.device == a.device
        dense = b.to_dense()
        d = torch.sparse.mm(a, dense)
        e = torch.addmm(torch.ones(3, device=device), a, dense, alpha=2, beta=3)
        assert d.device == e.device == a.device
        return c.indices().cpu(), c.values().cpu(), d.cpu(), e.cpu()

    torch.testing.assert_close(run("flagos:0"), run("cpu"))


@pytest.mark.anyplatform
def test_sparse_embedding_adam_updates_repeated_rows():
    def run(device):
        weights = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        model = torch.nn.Embedding.from_pretrained(
            weights.to(device), freeze=False, sparse=True
        )
        optimizer = torch.optim.SparseAdam(model.parameters(), lr=0.01)
        for ids in ([0, 0, 2], [2, 1, 1]):
            optimizer.zero_grad()
            model(torch.tensor(ids, device=device)).sum().backward()
            assert model.weight.grad.is_sparse
            optimizer.step()
        state = optimizer.state[model.weight]
        return (
            model.weight.detach().cpu(),
            state["exp_avg"].cpu(),
            state["exp_avg_sq"].cpu(),
        )

    torch.testing.assert_close(run("flagos:0"), run("cpu"))
