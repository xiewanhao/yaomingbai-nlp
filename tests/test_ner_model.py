import itertools
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import BertConfig, BertTokenizerFast

from yaomingbai.ner import BIOConstrainedCRF, BertCharNER, collate_character_batch, encode_characters


LABELS = ["O", "B-DOSE", "I-DOSE", "B-FREQ", "I-FREQ"]


def brute_force(crf, emissions):
    paths, scores = [], []
    for path in itertools.product(range(len(LABELS)), repeat=emissions.shape[0]):
        if not crf.allowed_start[path[0]]:
            continue
        if any(not crf.allowed_transitions[a, b] for a, b in zip(path, path[1:])):
            continue
        score = crf.start_transitions[path[0]] + emissions[0, path[0]] + crf.end_transitions[path[-1]]
        for step in range(1, len(path)):
            score = score + crf.transitions[path[step - 1], path[step]] + emissions[step, path[step]]
        paths.append(list(path))
        scores.append(score)
    scores = torch.stack(scores)
    return torch.logsumexp(scores, dim=0), paths[scores.argmax().item()]


class ConstrainedCRFTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.crf = BIOConstrainedCRF(LABELS)
        with torch.no_grad():
            self.crf.transitions.copy_(torch.randn(5, 5) * 0.2)
            self.crf.start_transitions.copy_(torch.randn(5) * 0.2)
            self.crf.end_transitions.copy_(torch.randn(5) * 0.2)

    def test_partition_and_viterbi_match_exhaustive_enumeration(self):
        emissions = torch.randn(2, 3, 5)
        mask = torch.tensor([[True, True, True], [True, True, False]])
        actual_partition = self.crf.log_partition(emissions, mask)
        actual_paths = self.crf.decode(emissions, mask)
        for row, length in enumerate([3, 2]):
            expected_partition, expected_path = brute_force(self.crf, emissions[row, :length])
            torch.testing.assert_close(actual_partition[row], expected_partition)
            self.assertEqual(actual_paths[row], expected_path)

    def test_padding_does_not_change_loss_or_decode(self):
        short = torch.randn(1, 2, 5)
        short_mask = torch.ones(1, 2, dtype=torch.bool)
        tags = torch.tensor([[1, 2]])
        padded = torch.cat([short, torch.randn(1, 3, 5) * 1000], dim=1)
        padded_mask = torch.tensor([[True, True, False, False, False]])
        padded_tags = torch.tensor([[1, 2, -100, -100, -100]])
        torch.testing.assert_close(self.crf(short, tags, short_mask), self.crf(padded, padded_tags, padded_mask))
        self.assertEqual(self.crf.decode(short, short_mask), self.crf.decode(padded, padded_mask))

    def test_illegal_i_start_and_transition_are_forbidden(self):
        emissions = torch.zeros(1, 3, 5)
        emissions[:, :, 2] = 10000
        mask = torch.ones(1, 3, dtype=torch.bool)
        path = self.crf.decode(emissions, mask)[0]
        self.assertTrue(self.crf.allowed_start[path[0]])
        self.assertTrue(all(self.crf.allowed_transitions[a, b] for a, b in zip(path, path[1:])))
        with self.assertRaises(ValueError):
            self.crf(emissions, torch.tensor([[2, 2, 2]]), mask)
        with self.assertRaises(ValueError):
            self.crf(emissions, torch.tensor([[1, 4, 0]]), mask)

    def test_finite_gradients_and_fp16_emissions(self):
        emissions = torch.randn(2, 3, 5, dtype=torch.float16, requires_grad=True)
        mask = torch.tensor([[True, True, True], [True, False, False]])
        tags = torch.tensor([[1, 2, 0], [3, -100, -100]])
        loss = self.crf(emissions, tags, mask)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(emissions.grad).all())
        for parameter in self.crf.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_noncontiguous_mask_rejected(self):
        with self.assertRaises(ValueError):
            self.crf.decode(torch.zeros(1, 3, 5), torch.tensor([[True, False, True]]))

    def test_nonfinite_ignored_padding_cannot_contaminate_loss_or_gradient(self):
        emissions = torch.randn(2, 4, 5, requires_grad=True)
        mask = torch.tensor([[True, True, False, False], [True, False, False, False]])
        tags = torch.tensor([[1, 2, -100, -100], [0, -100, -100, -100]])
        with torch.no_grad():
            emissions[~mask] = float("nan")
        loss = self.crf(emissions, tags, mask)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(emissions.grad).all())
        self.assertEqual(emissions.grad[~mask].abs().sum().item(), 0.0)


class CharacterModelTests(unittest.TestCase):
    def make_tokenizer(self, directory):
        vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "每", "次", "服", "用", "片", "2", "a"]
        vocab_path = Path(directory) / "vocab.txt"
        vocab_path.write_text("\n".join(vocabulary), encoding="utf-8")
        return BertTokenizerFast(vocab_file=str(vocab_path), do_lower_case=True)

    def make_model(self, decoder):
        config = BertConfig(vocab_size=20, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, hidden_dropout_prob=0, attention_probs_dropout_prob=0)
        return BertCharNER(config, LABELS, decoder=decoder, dropout=0)

    def test_alignment_keeps_unknown_ascii_whitespace_and_original_offsets(self):
        with tempfile.TemporaryDirectory() as directory:
            tokenizer = self.make_tokenizer(directory)
            text = "每次 2片A💊\n"
            sample = encode_characters(text, tokenizer, max_length=64)
            self.assertEqual(sample["char_count"], len(text))
            self.assertEqual(sample["char_positions"], list(range(1, len(text) + 1)))
            for char in [" ", "💊", "\n"]:
                position = sample["char_positions"][text.index(char)]
                self.assertEqual(sample["input_ids"][position], tokenizer.unk_token_id)
            truncated = encode_characters(text, tokenizer, max_length=6)
            self.assertEqual(truncated["char_count"], 4)
            self.assertTrue(truncated["truncated"])

    def test_batching_and_save_reload_both_decoders(self):
        with tempfile.TemporaryDirectory() as directory:
            tokenizer = self.make_tokenizer(directory)
            sample1 = encode_characters("每次2片", tokenizer)
            sample1["labels"] = [0, 0, 1, 2]
            sample2 = encode_characters("服用", tokenizer)
            sample2["labels"] = [0, 0]
            batch = collate_character_batch([sample1, sample2], tokenizer.pad_token_id)
            self.assertEqual(batch["labels"][1].tolist(), [0, 0, -100, -100])
            for decoder in ["softmax", "crf"]:
                model = self.make_model(decoder)
                model.eval()
                output = model(**batch)
                self.assertTrue(torch.isfinite(output.loss))
                self.assertEqual([len(path) for path in output.predictions], [4, 2])
                output.loss.backward()
                self.assertTrue(torch.isfinite(model.classifier.weight.grad).all())
                checkpoint = Path(directory) / decoder
                model.save_pretrained(checkpoint)
                restored = BertCharNER.from_pretrained(checkpoint)
                restored.eval()
                restored_output = restored(**batch)
                torch.testing.assert_close(output.emissions, restored_output.emissions)
                torch.testing.assert_close(output.loss, restored_output.loss)
                self.assertEqual(output.predictions, restored_output.predictions)



if __name__ == "__main__":
    unittest.main()
