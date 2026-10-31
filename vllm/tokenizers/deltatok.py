# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Strict, process-wide DeltaTok encoding."""

import sys

from vllm import envs


def apply_deltatok_patch() -> None:
    if not envs.VLLM_USE_DELTATOK:
        if getattr(sys.modules.get("deltatok"), "_patched", False):
            raise ValueError(
                "DeltaTok is already active; start a fresh process to select "
                "the Hugging Face or fastokens backend."
            )
        return
    if envs.VLLM_USE_FASTOKENS:
        raise ValueError(
            "VLLM_USE_DELTATOK and VLLM_USE_FASTOKENS are mutually exclusive"
        )
    try:
        import deltatok
    except ImportError as e:
        raise ImportError(
            "The 'deltatok' package is required when VLLM_USE_DELTATOK=1."
        ) from e

    if (
        getattr(deltatok, "_patched", False)
        and getattr(deltatok, "_backend_mode", None) != "off"
    ):
        raise ValueError(
            "DeltaTok was already patched with a different backend; "
            "start a fresh process for VLLM_USE_DELTATOK=1."
        )
    deltatok.patch_transformers(backend="off")


def validate_deltatok_tokenizer(tokenizer) -> None:
    """Reject loaders that bypass the explicitly requested encoding engine."""
    from deltatok._compat import _TokenizerShim
    from deltatok._tiktoken_compat import _TiktokenEncodingShim

    if isinstance(getattr(tokenizer, "_tokenizer", None), _TokenizerShim):
        return
    if isinstance(getattr(tokenizer, "model", None), _TiktokenEncodingShim):
        return
    raise ValueError(
        f"VLLM_USE_DELTATOK=1 is unsupported for {type(tokenizer).__name__}: "
        "the loader did not install a native DeltaTok encoding backend."
    )
