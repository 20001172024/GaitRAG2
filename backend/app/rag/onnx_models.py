"""Run the Hugging Face models (embedder, cross-encoder) with ONNX Runtime, in little memory.

Why not PyTorch: importing torch alone takes ~500 MB, more than a 512 MB free host has.
ONNX Runtime runs the same weights (the model repo's own full-precision
`onnx/model.onnx`), with outputs equal to ~1e-6.

Memory: by default ONNX Runtime reads every weight into the heap and then keeps a
second, re-laid-out copy for fast matrix multiplication ("prepacking"), so the
133 MB embedding model costs ~250 MB of heap. Instead, once per model (at Docker
build time) we save a graph-optimized copy whose weights sit in a separate
`.data` file. At runtime that file is memory-mapped and prepacking is off, so the
weights are read from the page cache and the heap grows by little more than the
activations. Measured on the embedder: +83 MB of heap instead of +250 MB, ~5% slower.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ONNX_FILE = "onnx/model.onnx"
TOKENIZER_FILE = "tokenizer.json"
OPTIMIZED_FILE = "model.onnx"
WEIGHTS_FILE = "model.onnx.data"
MAX_TOKENS = 512  # BERT-style position limit of both models


def _optimized_dir(model_name: str) -> Path:
    """Where the optimized copy of `model_name` lives (per ONNX Runtime version)."""
    import onnxruntime as ort
    from huggingface_hub import constants

    name = model_name.replace("/", "--")
    return Path(constants.HF_HOME) / "onnx-optimized" / f"{name}--ort{ort.__version__}"


def prepare(model_name: str) -> tuple[Path, Path]:
    """Download `model_name` (ONNX file + tokenizer) and build its optimized copy once.

    Returns (optimized model path, tokenizer.json path). Safe to call repeatedly:
    files already present are reused, so with HF_HUB_OFFLINE=1 nothing is fetched.
    """
    import onnxruntime as ort
    from huggingface_hub import snapshot_download

    snapshot = Path(snapshot_download(model_name, allow_patterns=[ONNX_FILE, TOKENIZER_FILE]))
    out = _optimized_dir(model_name)
    if not (out / OPTIMIZED_FILE).exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=out.parent))  # build aside, then rename: no half files
        so = ort.SessionOptions()
        # EXTENDED, not ALL: ALL adds hardware-specific layout changes to the saved file.
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        so.optimized_model_filepath = str(tmp / OPTIMIZED_FILE)
        so.add_session_config_entry(
            "session.optimized_model_external_initializers_file_name", WEIGHTS_FILE
        )
        so.add_session_config_entry(
            "session.optimized_model_external_initializers_min_size_in_bytes", "1024"
        )
        ort.InferenceSession(str(snapshot / ONNX_FILE), so, providers=["CPUExecutionProvider"])
        # mkdtemp makes the folder owner-only; the app may run as another user (Docker).
        tmp.chmod(0o755)
        for f in tmp.iterdir():
            f.chmod(0o644)
        try:
            tmp.rename(out)
        except OSError:  # another process finished first
            shutil.rmtree(tmp, ignore_errors=True)
    return out / OPTIMIZED_FILE, snapshot / TOKENIZER_FILE


def _threads() -> int:
    """Inference threads: ONNX_THREADS if set (e.g. 1 on a fractional-CPU host), else 0 = auto."""
    return int(os.environ.get("ONNX_THREADS", "0") or 0)


@dataclass
class OnnxModel:
    """A tokenizer + ONNX Runtime session for a BERT-style model."""

    session: object
    tokenizer: object
    input_names: list[str]

    @classmethod
    def load(cls, model_name: str) -> OnnxModel:
        """Load `model_name` with memory-mapped weights (see module docstring)."""
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_path, tokenizer_path = prepare(model_name)
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL  # done above
        so.add_session_config_entry("session.disable_prepacking", "1")
        # Input shapes change with every batch, so cached memory plans are rarely reused,
        # and an arena would keep the largest batch's activations allocated for good.
        so.enable_mem_pattern = False
        so.enable_cpu_mem_arena = False
        so.intra_op_num_threads = _threads()
        session = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])

        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        tokenizer.enable_truncation(max_length=MAX_TOKENS)  # pairs: longest part first
        tokenizer.no_padding()  # `run` pads each batch to its own longest text
        return cls(session, tokenizer, [i.name for i in session.get_inputs()])

    def run(self, encodings: list) -> np.ndarray:
        """First model output for a batch of tokenizer encodings (padded here)."""
        width = max(len(e.ids) for e in encodings)
        feed = {}
        for name, field in (
            ("input_ids", "ids"),
            ("attention_mask", "attention_mask"),
            ("token_type_ids", "type_ids"),
        ):
            if name in self.input_names:
                rows = np.zeros((len(encodings), width), dtype=np.int64)  # [PAD] id and mask = 0
                for row, e in zip(rows, encodings, strict=True):
                    values = getattr(e, field)
                    row[: len(values)] = values
                feed[name] = rows
        return self.session.run(None, feed)[0]


def length_sorted_batches(lengths: list[int], batch_size: int) -> list[list[int]]:
    """Indices grouped into batches of similar length, so little padding is computed."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
