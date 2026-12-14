"""Finding, chunking and embedding documents."""
import os
import re
from fnmatch import fnmatch
from functools import lru_cache
from pathlib import Path

import numpy as np

from .extract import SUFFIXES

CHUNK = 900  # characters; stays under the model's 512 tokens
INDEX_VERSION = 2  # raise when extraction or chunking changes, so files re-sync
E5 = "intfloat/multilingual-e5-small"  # not built into FastEmbed


def scan(folders: list[str], ignore: list[str]) -> dict[str, str]:
    """Map each supported file path to a stamp that changes when the file does."""
    def ignored(path: str, name: str) -> bool:
        return name.startswith((".", "~$")) or any(fnmatch(name, p) or path == p for p in ignore)

    found = {}
    for folder in folders:
        for root, dirs, names in os.walk(folder):
            dirs[:] = sorted(d for d in dirs if not ignored(os.path.join(root, d), d))
            for name in sorted(names):
                path = os.path.join(root, name)
                if Path(name).suffix.lower() in SUFFIXES and not ignored(path, name):
                    stat = os.stat(path)
                    found[path] = f"{INDEX_VERSION}:{stat.st_mtime_ns}:{stat.st_size}"
    return found


def pieces(block: str) -> list[str]:
    """Split an oversized block at sentence ends, or hard-cut as a last resort."""
    parts = re.split(r"(?<=[.!?؟\n])\s+", block)
    return [p[i:i + CHUNK] for p in parts for i in range(0, len(p), CHUNK)]


def chunk(text: str) -> list[str]:
    """Pack paragraphs into chunks; a new heading starts a new chunk."""
    chunks, current, heading = [], "", ""
    for block in re.split(r"\n\s*\n|\n(?=#{1,6} )", text.strip()):
        is_heading = bool(re.match(r"#{1,6} ", block))
        for part in [block] if len(block) <= CHUNK else pieces(block):
            if current and (is_heading or len(current) + len(part) > CHUNK):
                chunks.append(current)
                current = "" if is_heading or not heading else heading + "\n"
            current += part + "\n"
            if is_heading:
                heading, is_heading = part.split("\n")[0], False
    return [c.strip() for c in chunks + [current] if c.strip()]


@lru_cache(maxsize=1)
def register_e5() -> None:
    from fastembed import TextEmbedding
    from fastembed.common.model_description import ModelSource, PoolingType

    TextEmbedding.add_custom_model(
        model=E5, pooling=PoolingType.MEAN, normalization=True,
        sources=ModelSource(hf=E5), dim=384, model_file="onnx/model.onnx")


@lru_cache(maxsize=1)
def load_model(name: str):
    from fastembed import TextEmbedding

    if name == E5:
        register_e5()
    return TextEmbedding(name)


def encode(texts: list[str], model: str, kind: str = "passage") -> np.ndarray:
    if "e5" in model:  # E5 models expect a prefix
        texts = [f"{kind}: {t}" for t in texts]
    vectors = np.array(list(load_model(model).embed(texts)), dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) or 1)
