"""From-scratch decoder-only model package for MediArabic SLM.

Everything here trains from random initialization. No pretrained LLM weights are
used or downloaded.
"""

from .config import ModelConfig, ModelConfigError, load_config, resolve_vocab_size_from_tokenizer
from .transformer import (
    CausalSelfAttention,
    DecoderBlock,
    RMSNorm,
    TinyDecoderLM,
    apply_rotary,
    build_model,
    build_rope_cache,
)
from .dataset import (
    IGNORE_INDEX,
    TokenizedBlocksDataset,
    SFTExamplesDataset,
    blocks_from_stream,
    build_dataset,
    build_sft_dataset,
    build_token_stream,
    encode_example,
    get_special_ids,
    read_jsonl,
)
from .generation import (
    GenerationResult,
    StreamChunk,
    build_prompt_ids,
    generate,
    stream_generate,
)
from .checkpointing import load_checkpoint, model_from_checkpoint, save_checkpoint

__all__ = [
    "ModelConfig",
    "ModelConfigError",
    "load_config",
    "resolve_vocab_size_from_tokenizer",
    "CausalSelfAttention",
    "DecoderBlock",
    "RMSNorm",
    "TinyDecoderLM",
    "apply_rotary",
    "build_model",
    "build_rope_cache",
    "IGNORE_INDEX",
    "TokenizedBlocksDataset",
    "SFTExamplesDataset",
    "blocks_from_stream",
    "build_dataset",
    "build_sft_dataset",
    "build_token_stream",
    "encode_example",
    "get_special_ids",
    "read_jsonl",
    "GenerationResult",
    "StreamChunk",
    "build_prompt_ids",
    "generate",
    "stream_generate",
    "load_checkpoint",
    "model_from_checkpoint",
    "save_checkpoint",
]
