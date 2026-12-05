"""Boundary and hard-negative checks for silver-label heuristics."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from yaomingbai.weak_label import annotate


class WeakLabelTests(unittest.TestCase):
    def spans(self, text, field="dosage"):
        result = annotate(text, field)
        for index, span in enumerate(result):
            self.assertEqual(text[span["start"]:span["end"]], span["text"])
            self.assertLess(span["start"], span["end"])
            self.assertTrue(span["rule_id"])
            self.assertTrue(0 < span["confidence"] <= 1)
            if index:
                self.assertLessEqual(result[index - 1]["end"], span["start"])
        return {(x["label"], x["text"]) for x in result}

    def test_basic_administration(self):
        out = self.spans("成人口服，一次1～2片，一日3次，连续服用7天。")
        self.assertTrue({("POP", "成人"), ("ROUTE", "口服"), ("DOSE", "1～2片"), ("FREQ", "一日3次"), ("DURATION", "7天")} <= out)

    def test_decimal_and_whitespace(self):
        self.assertIn(("DOSE", "0.5 g"), self.spans("成人每次0.5 g，每天1次。"))

    def test_weight_based_dose_not_solution_concentration(self):
        self.assertIn(("DOSE", "10mg/kg"), self.spans("儿童每次10mg/kg，每日2次。"))

    def test_concentration_and_dilution_are_not_doses(self):
        out = self.spans("每1毫升含0.1g，加入250ml生理盐水，浓度为2mg/ml。")
        self.assertFalse(any(label == "DOSE" for label, _ in out))

    def test_dose_anchor_still_rejects_concentration(self):
        out = self.spans("每次2mg/ml，每次加入100ml注射用水稀释。")
        self.assertFalse(any(label == "DOSE" for label, _ in out))

    def test_specification_is_not_dose(self):
        out = self.spans("规格：每片含10mg，每瓶100片。")
        self.assertFalse(any(label == "DOSE" for label, _ in out))

    def test_monitoring_is_not_frequency(self):
        for text in ("每月检测一次肝功能。", "每日1次监测血压。", "监测肝功能每日1次。", "停药每日1次。"):
            self.assertFalse(any(label == "FREQ" for label, _ in self.spans(text)), text)

    def test_frequency_between_doses(self):
        self.assertIn(("FREQ", "每6小时服用1次"), self.spans("每6小时服用1次，每次1片。"))

    def test_storage_and_shelf_life_are_not_duration(self):
        out = self.spans("有效期24个月，贮藏于阴凉处。停药后治疗3天。")
        self.assertFalse(any(label == "DURATION" for label, _ in out))

    def test_course_suffix(self):
        self.assertIn(("DURATION", "7~10天"), self.spans("7~10天为一个疗程。"))

    def test_administration_threshold(self):
        out = self.spans("连续使用不得超过3天。")
        self.assertIn(("DURATION", "3天"), out)
        self.assertTrue(any(label == "MODAL" for label, _ in out))

    def test_failed_response_threshold_not_treatment_course(self):
        out = self.spans("如服药3天症状未缓解，应停药并就诊。", "warnings")
        self.assertIn(("COND", "如服药3天症状未缓解"), out)
        self.assertFalse(any(label == "DURATION" for label, _ in out))

    def test_patient_and_modal_remain_separate(self):
        out = self.spans("严重肝肾功能不全患者禁用。", "contraindications")
        self.assertIn(("POP", "严重肝肾功能不全患者"), out)
        self.assertIn(("MODAL", "禁用"), out)

    def test_allergy_population_not_truncated(self):
        out = self.spans("对本品所含成分过敏者禁用。", "contraindications")
        self.assertIn(("POP", "对本品所含成分过敏者"), out)
        self.assertIn(("MODAL", "禁用"), out)

    def test_conditional_population_precedence(self):
        out = self.spans("若对本品成分过敏者禁用。", "warnings")
        self.assertIn(("POP", "对本品成分过敏者"), out)
        self.assertFalse(any(label == "COND" for label, _ in out))

    def test_trigger_stops_before_action(self):
        out = self.spans("如果出现皮疹应立即停药。", "warnings")
        self.assertIn(("COND", "如果出现皮疹"), out)
        self.assertIn(("MODAL", "应立即停药"), out)

    def test_reaction_character_does_not_split_condition(self):
        out = self.spans("如果发生过敏反应（如皮疹、血管水肿），应立即停药。", "warnings")
        self.assertIn(("COND", "如果发生过敏反应"), out)

    def test_conditional_marker_hard_negatives(self):
        out = self.spans("本品应当严密监测肝功能并采取适当治疗措施。含当归和若干辅料。", "warnings")
        self.assertFalse(any(label == "COND" for label, _ in out))

    def test_pregnancy_and_uncertain_safety(self):
        out = self.spans("孕妇、哺乳期妇女慎用，儿童安全性尚不明确。", "warnings")
        self.assertTrue({("POP", "孕妇"), ("POP", "哺乳期妇女"), ("MODAL", "慎用"), ("MODAL", "尚不明确")} <= out)

    def test_numeric_age_population(self):
        self.assertIn(("POP", "1岁以下儿童"), self.spans("1岁以下儿童应在医师指导下使用。", "warnings"))

    def test_caregiver_not_target_population(self):
        out = self.spans("儿童必须在成人监护下使用，请放在儿童不能接触的地方。", "warnings")
        self.assertNotIn(("POP", "成人"), out)
        self.assertEqual(sum(label == "POP" for label, _ in out), 1)

    def test_form_name_not_route(self):
        out = self.spans("本品为口服液，静脉注射液不得口服。", "warnings")
        self.assertEqual({surface for label, surface in out if label == "ROUTE"}, {"口服"})

    def test_empty_and_invalid(self):
        self.assertEqual(annotate(""), [])
        with self.assertRaises(TypeError):
            annotate(None)


if __name__ == "__main__":
    unittest.main()
