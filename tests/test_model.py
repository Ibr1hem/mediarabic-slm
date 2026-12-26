from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGES_DIR = REPO_ROOT / "packages"
if str(PACKAGES_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGES_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from mediarabic_core.model import (  # noqa: E402
    IGNORE_INDEX,
    ModelConfig,
    TinyDecoderLM,
    TokenizedBlocksDataset,
    blocks_from_stream,
    build_dataset,
    build_model,
    generate,
    load_checkpoint,
    load_config,
    model_from_checkpoint,
    save_checkpoint,
)
from mediarabic_core.tokenizer import load_sentencepiece_tokenizer  # noqa: E402

TOKENIZER_PATH = REPO_ROOT / "models" / "tokenizer" / "mediarabic_spm_v0.model"
CONFIG_PATH = REPO_ROOT / "models" / "checkpoints" / "tiny_20m_config.yaml"


def tiny_config(vocab_size: int = 64, seq_len: int = 16, dropout: float = 0.0) -> ModelConfig:
    return ModelConfig(
        vocab_size=vocab_size,
        max_seq_len=seq_len,
        n_layers=2,
        n_heads=2,
        d_model=32,
        d_ff=64,
        dropout=dropout,
        attention_dropout=0.0,
    )


SAMPLE_ROWS = [
    {
        "intent": "EXPLAIN_LAB", "risk_level": "low", "style": "simple_arabic_light_iraqi",
        "context": "", "input": "شنو تحليل hbac1؟",
        "output": "تقصد HbA1c، تحليل السكر التراكمي بشكل عام.",
    },
    {
        "intent": "EXPLAIN_TERM", "risk_level": "low", "style": "simple_arabic",
        "context": "", "input": "شنو يعني فقر الدم؟",
        "output": "نقص في كريات الدم الحمراء أو الهيموغلوبين بشكل عام.",
    },
]


class ConfigTests(unittest.TestCase):
    def test_config_loads_and_resolves_vocab_from_tokenizer(self) -> None:
        config = load_config(CONFIG_PATH)
        tokenizer = load_sentencepiece_tokenizer(TOKENIZER_PATH)
        self.assertEqual(config.vocab_size, tokenizer.GetPieceSize())
        self.assertEqual(config.architecture, "decoder_only_transformer")
        self.assertEqual(config.head_dim % 2, 0)
        self.assertTrue(config.tie_embeddings)


class ModelForwardTests(unittest.TestCase):
    def test_forward_shapes_and_loss(self) -> None:
        config = tiny_config()
        model = build_model(config)
        input_ids = torch.randint(0, config.vocab_size, (3, config.max_seq_len))
        out = model(input_ids)
        self.assertEqual(tuple(out["logits"].shape), (3, config.max_seq_len, config.vocab_size))
        self.assertNotIn("loss", out)

        out_with_loss = model(input_ids, labels=input_ids)
        self.assertIn("loss", out_with_loss)
        self.assertEqual(out_with_loss["loss"].dim(), 0)
        self.assertTrue(torch.isfinite(out_with_loss["loss"]))

    def test_causal_mask_prevents_future_attention(self) -> None:
        config = tiny_config(dropout=0.0)
        model = build_model(config)
        model.eval()
        input_ids = torch.randint(0, config.vocab_size, (1, config.max_seq_len))
        with torch.no_grad():
            base = model(input_ids)["logits"]
            changed = input_ids.clone()
            changed[0, -1] = (changed[0, -1] + 1) % config.vocab_size
            after = model(changed)["logits"]
        # Changing the final token must not alter logits at any earlier position.
        self.assertTrue(torch.allclose(base[:, :-1], after[:, :-1], atol=1e-5))
        # ...but it should change the last position's prediction.
        self.assertFalse(torch.allclose(base[:, -1], after[:, -1], atol=1e-5))

    def test_no_pretrained_weights_are_loaded(self) -> None:
        # Building a model must not read weights from disk via torch.load.
        with mock.patch("torch.load", side_effect=AssertionError("torch.load must not be called")):
            model = build_model(tiny_config())
            out = model(torch.randint(0, 64, (1, 8)))
        self.assertEqual(out["logits"].shape[-1], 64)


class DatasetTests(unittest.TestCase):
    def test_blocks_from_stream_shifts_and_pads(self) -> None:
        stream = list(range(10))
        blocks = blocks_from_stream(stream, seq_len=4, pad_id=0)
        self.assertEqual(len(blocks), 3)
        self.assertEqual(blocks[0], ([0, 1, 2, 3], [1, 2, 3, 4]))
        self.assertEqual(blocks[1], ([4, 5, 6, 7], [5, 6, 7, 8]))
        x_last, y_last = blocks[2]
        self.assertEqual(x_last, [8, 0, 0, 0])
        self.assertEqual(y_last, [9, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX])

    def test_build_dataset_produces_input_ids_and_labels(self) -> None:
        tokenizer = load_sentencepiece_tokenizer(TOKENIZER_PATH)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "rows.jsonl"
            with path.open("w", encoding="utf-8") as handle:
                for row in SAMPLE_ROWS:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            dataset = build_dataset(path, tokenizer, seq_len=32)

        self.assertGreater(len(dataset), 0)
        item = dataset[0]
        self.assertIn("input_ids", item)
        self.assertIn("labels", item)
        self.assertEqual(item["input_ids"].shape, item["labels"].shape)
        self.assertEqual(item["input_ids"].shape[0], 32)
        self.assertEqual(item["input_ids"].dtype, torch.long)
        self.assertEqual(item["labels"].dtype, torch.long)


class CheckpointTests(unittest.TestCase):
    def test_checkpoint_save_and_load_roundtrip(self) -> None:
        config = tiny_config()
        model = build_model(config)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "ckpt.pt"
            save_checkpoint(path, model, step=5, epoch=1, best_val_loss=1.23)
            self.assertTrue(path.exists())

            payload = load_checkpoint(path)
            self.assertEqual(payload["step"], 5)
            self.assertEqual(payload["best_val_loss"], 1.23)
            self.assertEqual(payload["config"]["vocab_size"], config.vocab_size)

            restored, _ = model_from_checkpoint(path)
            for (name_a, p_a), (name_b, p_b) in zip(
                model.state_dict().items(), restored.state_dict().items()
            ):
                self.assertEqual(name_a, name_b)
                self.assertTrue(torch.equal(p_a, p_b), f"mismatch at {name_a}")


class GenerationTests(unittest.TestCase):
    def test_generation_returns_ids_and_text(self) -> None:
        tokenizer = load_sentencepiece_tokenizer(TOKENIZER_PATH)
        config = tiny_config(vocab_size=tokenizer.GetPieceSize(), seq_len=64)
        model = build_model(config)
        result = generate(
            model, tokenizer, "شنو تحليل hbac1؟",
            max_new_tokens=8, temperature=0.8, top_k=20, top_p=0.95, device="cpu", seed=0,
        )
        self.assertIsInstance(result.generated_ids, list)
        self.assertLessEqual(len(result.generated_ids), 8)
        self.assertIsInstance(result.generated_text, str)
        self.assertIsInstance(result.full_text, str)


class TrainOneStepTests(unittest.TestCase):
    def test_optimizer_step_changes_parameters(self) -> None:
        config = tiny_config()
        model = build_model(config)
        blocks = blocks_from_stream(list(range(1, 40)), seq_len=config.max_seq_len, pad_id=0)
        dataset = TokenizedBlocksDataset(blocks)
        loader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

        before = [p.detach().clone() for p in model.parameters()]
        batch = next(iter(loader))
        loss = model(batch["input_ids"], labels=batch["labels"])["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        self.assertTrue(torch.isfinite(loss))
        changed = any(not torch.equal(b, p) for b, p in zip(before, model.parameters()))
        self.assertTrue(changed, "at least one parameter should change after an optimizer step")

    def test_training_script_runs_one_step_on_cpu(self) -> None:
        from scripts.train_tiny_20m import train

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            config = {
                "architecture": "decoder_only_transformer",
                "tokenizer_path": "models/tokenizer/mediarabic_spm_v0.model",
                "vocab_size": "auto",
                "max_seq_len": 64,
                "n_layers": 2,
                "n_heads": 2,
                "d_model": 64,
                "d_ff": 128,
                "dropout": 0.0,
                "attention_dropout": 0.0,
                "rope_theta": 10000.0,
                "tie_embeddings": True,
                "norm_type": "rmsnorm",
                "mlp_type": "swiglu",
                "norm_eps": 1.0e-5,
                "init_std": 0.02,
            }
            config_path = temp / "cfg.yaml"
            config_path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")

            args = SimpleNamespace(
                config=config_path,
                train=REPO_ROOT / "data" / "processed" / "train_v0_typo_augmented.jsonl",
                val=REPO_ROOT / "data" / "processed" / "val_v0_typo_augmented.jsonl",
                epochs=1, batch_size=2, grad_accum=1, lr=3e-4, weight_decay=0.1,
                grad_clip=1.0, device="cpu", resume="", out_dir=temp / "out",
                report=temp / "report.md", max_steps=1, log_every=1, seed=42,
            )
            rc = train(args)
            self.assertEqual(rc, 0)
            self.assertTrue((temp / "out" / "latest.pt").exists())
            self.assertTrue((temp / "report.md").exists())


if __name__ == "__main__":
    unittest.main()
