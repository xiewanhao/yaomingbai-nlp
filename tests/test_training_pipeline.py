"""Real CPU training/checkpoint/fine-tuning smoke tests; no hub downloads."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from yaomingbai.ner import BertCharNER
from yaomingbai.predict import NERPredictor
from yaomingbai.train import CharacterDataset, _check_split_leakage, main as train_main


LABELS = ["O", "B-DOSE", "I-DOSE", "B-FREQ", "I-FREQ"]


def create_base_model(base):
    base.mkdir()
    vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "每", "次", "服", "用", "片", "2", "3", "。"]
    (base / "vocab.txt").write_text("\n".join(vocabulary), encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(base / "vocab.txt"), do_lower_case=True)
    tokenizer.save_pretrained(base)
    config = BertConfig(vocab_size=len(vocabulary), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32)
    BertModel(config, add_pooling_layer=False).save_pretrained(base)
    return tokenizer


def create_data(data, version):
    data.mkdir()
    (data / "labels.json").write_text(json.dumps({"entity_types": ["DOSE", "FREQ"], "labels": LABELS}), encoding="utf-8")
    for split, suffix in [("train", "服"), ("validation", "用"), ("test", "次")]:
        prefix = "每次2片" if version == 1 else "服用3片"
        rows = [
            {"id": f"v{version}-{split}-{i}", "text": prefix + suffix,
             "tags": ["O", "O", "B-DOSE", "I-DOSE", "O"], "group_id": f"v{version}-{split}-{i}",
             "source_dataset": "unit_test", "label_quality": "silver"}
            for i in range(4)
        ]
        (data / f"{split}.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


class TrainingPipelineTests(unittest.TestCase):
    def test_photo_context_is_visible_to_bert_and_excluded_from_crf_supervision(self):
        with tempfile.TemporaryDirectory() as directory:
            tokenizer=create_base_model(Path(directory)/"base")
            row=dict(text="2片",tags=["B-DOSE","I-DOSE"],context_before="每次",context_after="。")
            dataset=CharacterDataset([row],tokenizer,{s:i for i,s in enumerate(LABELS)},16)
            self.assertEqual(tokenizer.convert_ids_to_tokens(dataset[0]["input_ids"]),
                             ["[CLS]","每","次","2","片","。","[SEP]"])
            self.assertEqual(dataset[0]["char_positions"],[3,4])
            self.assertEqual(dataset[0]["labels"],[1,2])

    def test_legacy_state_without_validation_flag_can_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base, data, run = [root / name for name in ('base', 'data', 'run')]
            create_base_model(base)
            create_data(data, version=1)
            args = ['--data-dir', str(data), '--output-dir', str(run), '--device', 'cpu',
                    '--cpu-threads', '1', '--epochs', '1', '--batch-size', '2', '--max-length', '32']
            with contextlib.redirect_stdout(io.StringIO()):
                train_main(['--base-model', str(base), *args])
            state_file = run / 'best/training_state.pt'
            state = torch.load(state_file, weights_only=True)
            state['training_plan'].pop('validation_only')
            torch.save(state, state_file)
            with contextlib.redirect_stdout(io.StringIO()):
                train_main(['--resume-model', str(run / 'best'), '--resume-training-state', str(state_file), *args])
            evaluation = json.loads((run / 'evaluation.json').read_text(encoding='utf-8'))
            self.assertEqual(evaluation['optimizer_updates_completed'], 2)

    def test_validation_only_does_not_require_or_read_test(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base, data, run = [root / name for name in ('base', 'data', 'run')]
            create_base_model(base)
            create_data(data, version=1)
            (data / 'test.jsonl').unlink()
            with contextlib.redirect_stdout(io.StringIO()):
                train_main(['--data-dir', str(data), '--base-model', str(base),
                            '--output-dir', str(run), '--device', 'cpu', '--cpu-threads', '1',
                            '--epochs', '1', '--batch-size', '2', '--max-length', '32',
                            '--save-training-state', 'none', '--validation-only'])
            selection = json.loads((run / 'validation_selection.json').read_text(encoding='utf-8'))
            self.assertFalse(selection['test_file_read'])
            self.assertEqual(selection['test_evaluation_count'], 0)
            self.assertNotIn('test', selection['dataset_sha256'])
            self.assertFalse((run / 'evaluation.json').exists())
            self.assertTrue((run / 'best/model.pt').is_file())

    def test_cpu_train_continue_on_new_data_and_long_text_prediction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base, data1, data2, run1, run2 = [root / name for name in ["base", "data1", "data2", "run1", "run2"]]
            create_base_model(base)
            create_data(data1, version=1)
            create_data(data2, version=2)
            shared_args = ["--device", "cpu", "--cpu-threads", "1", "--epochs", "1", "--eval-batch-size", "2",
                           "--max-length", "32", "--log-every", "1", "--max-validation-samples", "2", "--max-test-samples", "2"]
            with contextlib.redirect_stdout(io.StringIO()):
                train_main(["--data-dir", str(data1), "--base-model", str(base), "--output-dir", str(run1), "--batch-size", "2", *shared_args])
            evaluation = json.loads((run1 / "evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual(evaluation["test_evaluation_count"], 1)
            self.assertEqual(evaluation["sample_counts"], {"train": 4, "validation": 2, "test": 2})
            state = torch.load(run1 / "best" / "training_state.pt", weights_only=True)
            self.assertEqual(state["next_epoch"], 1)
            self.assertEqual(state["optimizer_updates"], 2)
            first_model = BertCharNER.from_pretrained(run1 / "best")
            first_head = first_model.classifier.weight.detach().clone()
            # Fresh fine-tuning deliberately changes data SHA, LR and batch size,
            # and does not accidentally inherit an exhausted scheduler.
            with contextlib.redirect_stdout(io.StringIO()):
                train_main(["--data-dir", str(data2), "--resume-model", str(run1 / "best"), "--output-dir", str(run2),
                            "--batch-size", "1", "--head-lr", "0.001", *shared_args])
            second_model = BertCharNER.from_pretrained(run2 / "best")
            self.assertFalse(torch.equal(first_head, second_model.classifier.weight.detach()))
            second_evaluation = json.loads((run2 / "evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual(second_evaluation["optimizer_updates_completed"], 4)
            self.assertNotEqual(evaluation["dataset_sha256"], second_evaluation["dataset_sha256"])
            predictor = NERPredictor(run2 / "best", max_length=8, overlap=2, batch_size=2)
            text = "每次2片。" * 5
            prediction = predictor.predict(text)
            self.assertGreater(prediction["windows_used"], 1)
            self.assertEqual(prediction["text"], text)
            for entity in prediction["entities"]:
                self.assertEqual(entity["text"], text[entity["start"]:entity["end"]])
            self.assertEqual(predictor.predict("")["entities"], [])

    def test_unsafe_supervision_and_split_leakage_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            tokenizer = create_base_model(Path(directory) / "base")
            label2id = {label: i for i, label in enumerate(LABELS)}
            with self.assertRaisesRegex(ValueError, "never silently truncates"):
                CharacterDataset([{"id": "long", "text": "每次2片" * 4, "tags": ["O"] * 16}], tokenizer, label2id, max_length=8)
            with self.assertRaisesRegex(ValueError, "Illegal BIO"):
                CharacterDataset([{"text": "2片", "tags": ["I-DOSE", "I-DOSE"]}], tokenizer, label2id, max_length=8)
            with self.assertRaisesRegex(ValueError, "Dataset leakage"):
                _check_split_leakage({"train": [{"text": "每次2片", "group_id": "drug-1"}], "test": [{"text": "服用3片", "group_id": "drug-1"}]})


if __name__ == "__main__":
    unittest.main()
