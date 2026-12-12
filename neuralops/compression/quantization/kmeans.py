"""K-Means quantization module alias."""

from neuralops.compression.quantization.kmeans_quantize import (
    KMeansCompressor,
    KMeansLinear,
)

__all__ = ["KMeansCompressor", "KMeansLinear"]
