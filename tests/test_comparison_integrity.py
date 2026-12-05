"""Prevent optimistic comparisons from filtered or mismatched prediction files."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys

spec = importlib.util.spec_from_file_location('comparison', Path(__file__).resolve().parents[1] / 'scripts/compare_local.py')
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


class ComparisonIntegrityTests(unittest.TestCase):
    def test_mixed_precision_results_cannot_be_called_matched(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, precision in [('a', 'bfloat16'), ('b', 'float32')]:
                folder = root / name
                folder.mkdir()
                meta = {'sample_count': 1, 'input_sha256': 'same', 'labels_sha256': 'same',
                        'evaluation_settings': {'device': 'cuda', 'batch_size': 8, 'max_length': 256,
                                                'amp_dtype': precision, 'float32_matmul_precision': 'high'}}
                (folder / 'metrics.json').write_text(json.dumps(meta), encoding='utf-8')
                (folder / 'predictions.jsonl').write_text(json.dumps({'id': 'one'}) + '\n', encoding='utf-8')
            with patch.object(sys, 'argv', ['compare', '--a', str(root / 'a'), '--b', str(root / 'b'),
                                            '--output', str(root / 'result.json')]):
                with self.assertRaisesRegex(ValueError, 'Mismatched evaluation setting: amp_dtype'):
                    comparison.main()
            self.assertFalse((root / 'result.json').exists())

    def test_boundary_errors_count_as_false_positive_and_false_negative(self):
        row = {'gold_tags': ['B-DOSE', 'I-DOSE', 'O'],
               'predicted_tags': ['B-DOSE', 'I-DOSE', 'I-DOSE']}
        self.assertEqual(comparison.counts(row), [0, 1, 1])

    def test_missing_prediction_cannot_silently_reduce_denominator(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / 'metrics.json').write_text(json.dumps({'sample_count': 2}), encoding='utf-8')
            (folder / 'predictions.jsonl').write_text(json.dumps({'id': 'one'}) + '\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                comparison.load(folder)

    def test_duplicate_prediction_cannot_replace_another_sample(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / 'metrics.json').write_text(json.dumps({'sample_count': 2}), encoding='utf-8')
            (folder / 'predictions.jsonl').write_text((json.dumps({'id': 'one'}) + '\n') * 2, encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                comparison.load(folder)


if __name__ == '__main__':
    unittest.main()
