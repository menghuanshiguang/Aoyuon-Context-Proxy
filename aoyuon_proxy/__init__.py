"""Aoyuon Context Proxy — extractive prompt compression for OpenAI-compatible servers."""

from .compress import compress, estimate_tokens

__all__ = ["compress", "estimate_tokens"]
__version__ = "0.1.0"
