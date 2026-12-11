"""Assembly helpers shared by models that carry a QSA indexer."""

from __future__ import annotations

from sglang.srt.layers.attention.qsa.config import parse_qsa_profile


def build_qsa_indexer(
    config,
    *,
    layer_id: int,
    quant_config=None,
    prefix: str = "",
    rotary_emb=None,
):

    profile = parse_qsa_profile(config)
    if profile is None:
        raise ValueError(
            "build_qsa_indexer requires a config with a QSA indexer schema"
        )
    from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer

    return QSAIndexer(
        config=config,
        layer_id=layer_id,
        quant_config=quant_config,
        prefix=prefix,
        rotary_emb=rotary_emb,
    )


def resolve_qsa_sparse_backend(attn_backend):
    """Return the backend owning the QSA MTP sparse-selection hooks."""
    if hasattr(attn_backend, "set_mtp_shared_sparse_indices"):
        return attn_backend
    full_attn_backend = getattr(attn_backend, "full_attn_backend", None)
    if full_attn_backend is not None and hasattr(
        full_attn_backend, "set_mtp_shared_sparse_indices"
    ):
        return full_attn_backend
    return attn_backend


def get_qsa_indexer_metadata(attn_backend, layer_id: int, forward_batch):
    """Fetch indexer metadata from a resolved or hybrid-wrapped backend."""
    candidates = []
    resolve = getattr(attn_backend, "resolve", None)
    if resolve is not None:
        resolved = resolve(forward_batch.forward_mode)
        if resolved is not None:
            candidates.append(resolved)
    candidates.append(attn_backend)
    full_attn_backend = getattr(attn_backend, "full_attn_backend", None)
    if full_attn_backend is not None and full_attn_backend is not attn_backend:
        candidates.append(full_attn_backend)

    seen = set()
    for backend in candidates:
        if id(backend) in seen:
            continue
        seen.add(id(backend))
        get_metadata = getattr(backend, "get_indexer_metadata", None)
        if get_metadata is not None:
            metadata = get_metadata(layer_id, forward_batch)
            if metadata is not None:
                return metadata
    raise RuntimeError("QSA backend did not provide indexer metadata")


__all__ = [
    "build_qsa_indexer",
    "get_qsa_indexer_metadata",
    "resolve_qsa_sparse_backend",
]
