import numpy as np
import pytest

from model2vec.quantization import DType, quantize_and_reduce_dim, quantize_embeddings
from model2vec.vocabulary_quantization import quantize_vocabulary


@pytest.mark.parametrize(
    "input_dtype,target_dtype,expected_dtype",
    [
        (np.float32, DType.Float16, np.float16),
        (np.float16, DType.Float32, np.float32),
        (np.float32, DType.Float64, np.float64),
        (np.float32, DType.Int8, np.int8),
    ],
)
def test_quantize_embeddings(input_dtype: DType, target_dtype: DType, expected_dtype: DType) -> None:
    """Test quantization to different dtypes."""
    embeddings = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=input_dtype)
    # Use negative values for int8 test case
    if target_dtype == DType.Int8:
        embeddings = np.array([[-1.0, 2.0], [-3.0, 4.0]], dtype=input_dtype)

    quantized = quantize_embeddings(embeddings, target_dtype)
    assert quantized.dtype == expected_dtype

    if target_dtype == DType.Int8:
        # Check if the values are in the range [-127, 127]
        assert np.all(quantized >= -127) and np.all(quantized <= 127)
    else:
        assert np.allclose(quantized, embeddings.astype(expected_dtype))


def test_quantize_embeddings_int8_edge_cases() -> None:
    """Test int8 quantization on empty, zero, very small, and very large inputs."""
    # Empty array should not raise ValueError
    empty = np.empty((0, 4), dtype=np.float32)
    q_empty = quantize_embeddings(empty, DType.Int8)
    assert q_empty.dtype == np.int8
    assert q_empty.shape == (0, 4)

    # All-zero array should return zeros without divide/cast warnings
    zeros = np.zeros((3, 4), dtype=np.float32)
    with np.errstate(divide="raise", invalid="raise"):
        q_zeros = quantize_embeddings(zeros, DType.Int8)
    assert q_zeros.dtype == np.int8
    assert np.array_equal(q_zeros, np.zeros((3, 4), dtype=np.int8))

    # Values exceeding float16 max (65504) should preserve relative scale without overflowing
    large = np.array([[2e5, 1e5, -1e5, 0.0]], dtype=np.float32)
    q_large = quantize_embeddings(large, DType.Int8)
    assert np.array_equal(q_large, np.array([[127, 64, -64, 0]], dtype=np.int8))

    # Very small float32 values below float16 subnormal range should preserve relative scale
    tiny = np.array([[1e-20, -5e-21, 2.5e-21, 0.0]], dtype=np.float32)
    q_tiny = quantize_embeddings(tiny, DType.Int8)
    assert np.array_equal(q_tiny, np.array([[127, -64, 32, 0]], dtype=np.int8))


def test_quantize_and_reduce_dim() -> None:
    """Test quantization and dimensionality reduction."""
    embeddings = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)

    # Test quantization only
    quantized = quantize_and_reduce_dim(embeddings, DType.Float16, None)
    assert quantized.dtype == np.float16

    # Test dimensionality reduction only
    reduced = quantize_and_reduce_dim(embeddings, None, 2)
    assert reduced.shape == (2, 2)

    # Test both quantization and dimensionality reduction
    quantized_reduced = quantize_and_reduce_dim(embeddings, DType.Int8, 2)
    assert quantized_reduced.dtype == np.int8
    assert quantized_reduced.shape == (2, 2)


def test_quantize_vocabulary() -> None:
    """Test quantization of vocabulary."""
    rand = np.random.RandomState(42)
    embeddings = rand.normal(size=(1024, 4)).astype(np.float32)
    norm = np.linalg.norm(embeddings, axis=1)

    # Test without quantization
    quantized_embeddings, _, quantized_weights = quantize_vocabulary(8, None, embeddings)
    assert quantized_embeddings.dtype == np.float32
    assert quantized_embeddings.shape == (8, 4)
    # assert np.array_equal(quantized_token_mapping, token_mapping)
    assert np.array_equal(norm, quantized_weights)

    rand_weights = rand.uniform(size=(1024,))
    # Test without quantization
    quantized_embeddings, _, quantized_weights = quantize_vocabulary(8, rand_weights, embeddings)
    assert quantized_embeddings.dtype == np.float32
    assert quantized_embeddings.shape == (8, 4)
    # Weights should be the same as the in weights
    assert np.array_equal(rand_weights, quantized_weights)

    embeddings = embeddings.astype(np.float16)
    # Test with float16 quantization
    quantized_embeddings, _, quantized_weights = quantize_vocabulary(8, None, embeddings)
    assert quantized_embeddings.dtype == np.float16


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_quantize_vocabulary_zero_row(dtype: type) -> None:
    """Test quantization of vocabulary with a zero row."""
    embeddings = np.array([[0, 0], [1, 2], [2, 1], [-1, -2]], dtype=dtype)

    quantized_embeddings, _, quantized_weights = quantize_vocabulary(2, None, embeddings)
    assert quantized_embeddings.dtype == dtype
    assert np.isfinite(quantized_embeddings).all()
    assert np.isfinite(quantized_weights).all()
    assert quantized_weights[0] == 0


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_quantize_vocabulary_small_row(dtype: type) -> None:
    """Test quantization of vocabulary with a small nonzero row."""
    embeddings = np.array([[1e-4, 1e-4], [1, 2], [2, 1], [-1, -2]], dtype=dtype)

    quantized_embeddings, token_mapping, quantized_weights = quantize_vocabulary(2, None, embeddings)
    assert quantized_embeddings.dtype == dtype
    assert np.isfinite(quantized_embeddings).all()
    assert np.isclose(quantized_weights[0], np.sqrt(2) * 1e-4, rtol=1e-2)
    assert np.any(quantized_embeddings[token_mapping[0]] != 0)


def test_quantize_vocabulary_int8() -> None:
    """Test quantization of vocabulary with int8 embeddings."""
    embeddings = np.array([[0, 0], [1, 2], [2, 1], [-1, -2]], dtype=np.int8)

    quantized_embeddings, _, quantized_weights = quantize_vocabulary(2, None, embeddings)
    assert np.issubdtype(quantized_embeddings.dtype, np.floating)
    assert np.isfinite(quantized_embeddings).all()
    assert np.isfinite(quantized_weights).all()
    assert quantized_weights[0] == 0
    assert np.isclose(quantized_weights[1], np.sqrt(5))
