"""Offline converter routing tests. No checkpoints or accelerators required."""

import unittest

from conversion import ModelType, get_model_architecture, get_model_class


class ArchitectureRoutingTest(unittest.TestCase):
    def test_gemma4_dspark_lazy_registration(self):
        model = get_model_class("Gemma4DSparkModel")
        from conversion.gemma import Gemma4DSparkModel
        self.assertIs(model, Gemma4DSparkModel)
        with self.assertRaises(NotImplementedError):
            get_model_class("Gemma4DSparkModel", mmproj=True)

    def test_empty_arrays(self):
        for mode in (ModelType.TEXT, ModelType.MMPROJ):
            with self.subTest(mode=mode):
                config = {"text_config": {"architectures": []}, "vision_config": {"architectures": []}}
                with self.assertRaisesRegex(ValueError, "Failed to detect model architecture"):
                    get_model_architecture(config, mode)
                config["model_type"] = "Fallback"
                self.assertEqual(get_model_architecture(config, mode), "Fallback")
                config["architectures"] = ["Outer"]
                self.assertEqual(get_model_architecture(config, mode), "Outer")

    def test_nested_precedence(self):
        config = {
            "architectures": ["Outer"],
            "text_config": {"architectures": ["Text"]},
            "vision_config": {"architectures": ["Vision"]},
        }
        self.assertEqual(get_model_architecture(config, ModelType.TEXT), "Text")
        self.assertEqual(get_model_architecture(config, ModelType.MMPROJ), "Vision")
        config["architectures"] = ["KimiK3ForConditionalGeneration"]
        self.assertEqual(get_model_architecture(config, ModelType.TEXT), "KimiK3ForConditionalGeneration")
        config["architectures"] = []
        config["vision_config"]["architectures"] = []
        self.assertEqual(get_model_architecture(config, ModelType.MMPROJ), "Text")
