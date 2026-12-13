import numpy as np
from scipy import sparse
from tqdm import trange


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-8)


def neighbour_codebook(
    embeddings: np.ndarray,
    n_neighbours: int,
    neighbour_weight: float,
    min_similarity: float = 0.0,
    chunk_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign each token its own id and the ids of its nearest neighbour tokens by cosine similarity.

    :param embeddings: The token embeddings.
    :param n_neighbours: The most neighbours per token, capped at the vocabulary size minus one.
    :param neighbour_weight: The factor the rescaled similarity of every neighbour is multiplied by.
    :param min_similarity: The cosine similarity below which a neighbour gets weight 0. If it is 1, tokens get no
        neighbours.
    :param chunk_size: The number of tokens compared with the vocabulary at once.
    :return: The token itself followed by its neighbours, and their similarities: 1 for the token itself, and
        max(0, cosine - min_similarity) / (1 - min_similarity) times the neighbour weight for each neighbour.
    :raises ValueError: If min_similarity is greater than 1.
    """
    if min_similarity > 1.0:
        raise ValueError(f"min_similarity must be at most 1, but got {min_similarity}.")
    unit = _normalize(np.asarray(embeddings, dtype=np.float32))
    if min_similarity == 1.0:
        n_neighbours = 0
    width = min(n_neighbours, len(unit) - 1) + 1
    latents = np.empty((len(unit), width), dtype=np.int64)
    similarities = np.empty((len(unit), width), dtype=np.float32)
    for start in trange(0, len(unit), chunk_size):
        scores = unit[start : start + chunk_size] @ unit.T
        rows = np.arange(len(scores))
        scores[rows, start + rows] = np.inf
        top = np.argpartition(-scores, width - 1, axis=1)[:, :width]
        order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1)
        latents[start : start + chunk_size] = np.take_along_axis(top, order, axis=1)
        similarities[start : start + chunk_size] = np.take_along_axis(
            scores, latents[start : start + chunk_size], axis=1
        )
    similarities[:, 0] = 1.0
    similarities[:, 1:] = (
        np.maximum(similarities[:, 1:] - min_similarity, 0.0) / (1.0 - min_similarity) * neighbour_weight
    )
    return latents, similarities


def make_codes(latents: np.ndarray, values: np.ndarray, n_latents: int) -> sparse.csr_matrix:
    """Build the sparse code of each token.

    :param latents: The latents of each token.
    :param values: The value of each latent of each token.
    :param n_latents: The total number of latents.
    :return: A sparse matrix of shape (n_tokens, n_latents).
    """
    rows = np.repeat(np.arange(len(latents)), latents.shape[1])
    codes = sparse.csr_matrix((values.ravel(), (rows, latents.ravel())), shape=(len(latents), n_latents))
    codes.eliminate_zeros()
    return codes


def neighbour_codes(
    embeddings: np.ndarray, n_neighbours: int, neighbour_weight: float, min_similarity: float
) -> tuple[sparse.csr_matrix, float]:
    """Build the sparse code of each token from its nearest neighbour tokens.

    Each token activates itself and its nearest neighbour tokens, each valued by its similarity to the token times the
    token's norm, and the similarity of the token to itself is 1. Norms are divided by the median norm of the
    vocabulary.

    :param embeddings: The token embeddings.
    :param n_neighbours: The most neighbours per token.
    :param neighbour_weight: The factor the rescaled similarity of every neighbour is multiplied by.
    :param min_similarity: The cosine similarity below which a neighbour gets weight 0.
    :return: A sparse matrix of shape (n_tokens, n_tokens), and the median norm the norms were divided by.
    """
    embeddings = np.asarray(embeddings, dtype=np.float32)
    latents, similarities = neighbour_codebook(embeddings, n_neighbours, neighbour_weight, min_similarity)
    norms = np.linalg.norm(embeddings, axis=1)
    norm_scale = float(np.median(norms))
    codes = make_codes(latents, similarities * (norms / norm_scale)[:, None], len(embeddings))
    return codes, norm_scale
