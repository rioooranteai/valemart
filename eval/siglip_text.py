"""SigLIP 2's text tower as the word-search encoder: the "one model for both" question.

SigLIP 2 learned to put texts and images in one space, so it can embed words too. This
module tests it in place of BGE-M3 on the text side only: the catalogue texts and the
queries are both embedded by SigLIP 2's text tower, into a local index
(``data/local_index/siglip2-text-768``). The app itself is not changed.

SigLIP 2 reads at most 64 tokens, padded to 64 (as in its training); longer catalogue
texts are cut, which keeps the name, type, audience and colour at the start of the text
(``devtools/indexing/documents.py``). Texts are lower-cased, as in its training.

    python -m eval.siglip_text build        # embed the 29,683 catalogue texts (resumable)
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
from collections.abc import Sequence

import torch

from app.core.config import app_config, infra
from app.tools.encoders.base import BaseTextEncoder, EncoderInfo, Vector
from app.tools.vector_index.local import LocalVectorIndex

logger = logging.getLogger(__name__)

INDEX_NAME = "siglip2-text-768"
MAX_TOKENS = 64


class SigLIP2TextEncoder(BaseTextEncoder):
    """SigLIP 2's text tower (the vision tower is dropped at load)."""

    def __init__(self, model, tokenizer, *, model_name: str, device: str, batch_size: int = 64) -> None:  # noqa: ANN001
        self._model = model
        self._tokenizer = tokenizer
        self._info = EncoderInfo(model=f"{model_name} (text tower)", device=device, dim=app_config.IMAGE_EMBEDDING_DIM)
        self._batch_size = batch_size
        self._lock = threading.Lock()

    @classmethod
    def load(cls, device: str, model_name: str = app_config.SIGLIP_MODEL_NAME) -> SigLIP2TextEncoder:
        """Load the text tower and tokenizer onto ``device``."""
        from transformers import AutoModel, AutoTokenizer

        model = AutoModel.from_pretrained(model_name)
        model.vision_model = None
        return cls(model.to(device).eval(), AutoTokenizer.from_pretrained(model_name), model_name=model_name, device=device)

    @property
    def info(self) -> EncoderInfo:
        """Model, device and output dimension."""
        return self._info

    def encode(self, texts: Sequence[str]) -> list[Vector]:
        """L2-normalised 768-dim vectors, one per text."""
        out: list[Vector] = []
        with self._lock:
            for start in range(0, len(texts), self._batch_size):
                out.extend(self._batch([t.lower() for t in texts[start : start + self._batch_size]]))
        return out

    @torch.no_grad()
    def _batch(self, texts: list[str]) -> list[Vector]:
        inputs = self._tokenizer(texts, padding="max_length", truncation=True, max_length=MAX_TOKENS,
                                 return_tensors="pt").to(self._info.device)
        outputs = self._model.get_text_features(**inputs)
        emb = outputs.pooler_output if hasattr(outputs, "pooler_output") else outputs
        emb = torch.nn.functional.normalize(emb.float(), dim=-1)
        return emb.cpu().tolist()


def index() -> LocalVectorIndex:
    """The local SigLIP 2 text index."""
    return LocalVectorIndex(infra.local_index_dir / INDEX_NAME, name=INDEX_NAME, dimension=app_config.IMAGE_EMBEDDING_DIM)


def build() -> None:
    """Embed every catalogue text that has a photo (the same products as the indexes)."""
    from app.tools import factory
    from app.tools.encoders.torch_utils import resolve_device
    from devtools.hm import dataset
    from devtools.indexing.documents import load_documents
    from devtools.indexing.pipeline import IndexBuilder, Kind, plan_build

    store = factory.build_image_store(app_config, infra.image_dir)
    target = index()
    plan = plan_build(load_documents(dataset.ARTICLES_CSV), [Kind.TEXT], {Kind.TEXT: target}, store)
    logger.info("Plan:\n%s", plan.summary())
    if not plan.todo[Kind.TEXT]:
        return
    encoder = SigLIP2TextEncoder.load(resolve_device(infra.MODEL_DEVICE))
    tokens = [len(encoder._tokenizer(d.text.lower())["input_ids"]) for d in plan.todo[Kind.TEXT][:2000]]
    logger.info("texts longer than %d tokens: %.0f%% of the first 2000", MAX_TOKENS,
                100 * sum(t > MAX_TOKENS for t in tokens) / len(tokens))

    def progress(kind: Kind, done: int, total: int) -> None:
        if done % 2560 < 256 or done == total:
            logger.info("siglip2 text: %d/%d", done, total)

    report = IndexBuilder(None, encoder, {Kind.TEXT: target}, store, batch_size=256).run(plan, progress)
    logger.info("Written: %d", report.written[Kind.TEXT])


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(prog="python -m eval.siglip_text")
    parser.add_argument("step", choices=("build",))
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    build()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
