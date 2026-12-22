"""Tests for the ONNX Runtime model wrapper (no model download: a fake session)."""

from types import SimpleNamespace

import numpy as np

from app.rag import onnx_models
from app.rag.onnx_models import OnnxModel, length_sorted_batches


class FakeSession:
    """Records its inputs and returns them, so tests can see what the model was fed."""

    def __init__(self) -> None:
        self.feeds: list[dict[str, np.ndarray]] = []

    def run(self, _outputs, feed):
        self.feeds.append(feed)
        return [feed["input_ids"].astype(np.float32)]


def _enc(ids: list[int], type_ids: list[int] | None = None):
    return SimpleNamespace(
        ids=ids, attention_mask=[1] * len(ids), type_ids=type_ids or [0] * len(ids)
    )


def test_batches_group_similar_lengths_and_cover_every_index() -> None:
    lengths = [5, 1, 9, 2, 8]
    batches = length_sorted_batches(lengths, batch_size=2)
    assert batches == [[1, 3], [0, 4], [2]]
    assert sorted(i for b in batches for i in b) == list(range(len(lengths)))


def test_run_pads_each_batch_to_its_longest_text() -> None:
    session = FakeSession()
    model = OnnxModel(session, tokenizer=None, input_names=["input_ids", "attention_mask"])
    model.run([_enc([101, 7, 102]), _enc([101, 102])])
    feed = session.feeds[0]
    assert set(feed) == {"input_ids", "attention_mask"}  # only inputs the model declares
    assert feed["input_ids"].tolist() == [[101, 7, 102], [101, 102, 0]]
    assert feed["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]
    assert feed["input_ids"].dtype == np.int64


def test_run_passes_segment_ids_for_query_passage_pairs() -> None:
    session = FakeSession()
    model = OnnxModel(session, None, ["input_ids", "attention_mask", "token_type_ids"])
    model.run([_enc([101, 5, 102, 6, 102], type_ids=[0, 0, 0, 1, 1])])
    assert session.feeds[0]["token_type_ids"].tolist() == [[0, 0, 0, 1, 1]]


def test_optimized_copy_is_kept_per_onnxruntime_version(monkeypatch, tmp_path) -> None:
    import onnxruntime as ort
    from huggingface_hub import constants

    monkeypatch.setattr(constants, "HF_HOME", str(tmp_path))
    path = onnx_models._optimized_dir("BAAI/bge-small-en-v1.5")
    assert path.parent == tmp_path / "onnx-optimized"
    assert path.name == f"BAAI--bge-small-en-v1.5--ort{ort.__version__}"


def test_thread_count_comes_from_onnx_threads(monkeypatch) -> None:
    monkeypatch.delenv("ONNX_THREADS", raising=False)
    assert onnx_models._threads() == 0  # 0 = let ONNX Runtime decide
    monkeypatch.setenv("ONNX_THREADS", "1")
    assert onnx_models._threads() == 1
