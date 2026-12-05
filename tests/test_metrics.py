import unittest

from yaomingbai.metrics import bio_to_entities, entity_metrics


class EntityMetricsTests(unittest.TestCase):
    def test_offsets_are_half_open(self):
        self.assertEqual(bio_to_entities(["O", "B-DOSE", "I-DOSE", "O", "B-FREQ"]), [(1, 3, "DOSE"), (4, 5, "FREQ")])

    def test_wrong_boundary_and_wrong_type_are_not_correct(self):
        gold = [["B-DOSE", "I-DOSE", "O", "B-FREQ"]]
        prediction = [["B-DOSE", "O", "O", "B-ROUTE"]]
        result = entity_metrics(gold, prediction)
        self.assertEqual(result["tp"], 0)
        self.assertEqual(result["fp"], 2)
        self.assertEqual(result["fn"], 2)
        self.assertEqual(result["f1"], 0.0)

    def test_identical_offsets_in_different_sentences_are_separate(self):
        result = entity_metrics([["B-X"], ["B-X"]], [["B-X"], ["O"]])
        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["fn"], 1)
        self.assertAlmostEqual(result["f1"], 2 / 3)

    def test_illegal_i_is_not_silently_repaired(self):
        self.assertEqual(bio_to_entities(["I-X", "I-X", "O"]), [])
        self.assertEqual(bio_to_entities(["I-X", "I-X", "O"], strict=False), [(0, 2, "X")])
        result = entity_metrics([["B-X", "I-X"]], [["I-X", "I-X"]])
        self.assertEqual(result["tp"], 0)
        self.assertEqual(result["fn"], 1)

    def test_fixed_types_and_empty_sequences(self):
        result = entity_metrics([["B-X"]], [["B-X"]], entity_types=["X", "Y"])
        self.assertEqual(result["f1"], 1.0)
        self.assertEqual(result["macro_f1"], 0.5)
        self.assertEqual(entity_metrics([], [])["f1"], 0.0)

    def test_length_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            entity_metrics([["O"]], [["O", "O"]])


if __name__ == "__main__":
    unittest.main()
