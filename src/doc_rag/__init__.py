"""doc_rag: Cross-platform CLI Knowledge Graph RAG toolkit."""

# Use OS trust store (custom corporate/Debian Root CAs) automatically if truststore is installed.
try:
    import truststore as _truststore

    _truststore.inject_into_ssl()
except Exception:
    pass

__all__ = ["__version__"]
__version__ = "0.1.0"
