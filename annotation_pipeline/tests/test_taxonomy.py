"""Unit tests for Target Taxonomy and Model Class Mappings."""

import json
import os
import unittest


class TestTaxonomy(unittest.TestCase):
    def setUp(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cfg_path = os.path.join(root, "config", "taxonomy_config.json")
        with open(cfg_path, "r", encoding="utf-8") as f:
            self.tax_cfg = json.load(f)

    def test_target_taxonomy_exact_classes(self):
        """Verifies exactly the 5 specified target taxonomy classes exist."""
        expected = {
            "red_billed_quelea",
            "village_weaver",
            "common_bulbul",
            "non_target_bird",
            "environment_sounds",
        }
        actual = set(self.tax_cfg["target_taxonomy"])
        self.assertEqual(expected, actual)
        self.assertEqual(len(self.tax_cfg["target_taxonomy"]), 5)

    def test_no_forbidden_classes(self):
        """Verifies present, absent, uncertain, and Other are not taxonomy classes."""
        forbidden = {"present", "absent", "uncertain", "other", "bulbul"}
        actual = set(self.tax_cfg["target_taxonomy"])
        self.assertTrue(forbidden.isdisjoint(actual))

    def test_rwandan_other_is_not_mapped(self):
        """Verifies that 'Other' is explicitly unmapped (mixed background)."""
        mapping = self.tax_cfg["rwandan_model_mapping"]
        self.assertIn("Other", mapping)
        self.assertIsNone(mapping["Other"]["target_class"])

    def test_rwandan_target_species_mapping(self):
        """Verifies target species map correctly."""
        mapping = self.tax_cfg["rwandan_model_mapping"]
        self.assertEqual(mapping["RedBilledQuelea"]["target_class"], "red_billed_quelea")
        self.assertEqual(mapping["VillageWeaver"]["target_class"], "village_weaver")
        self.assertEqual(mapping["Bulbul"]["target_class"], "common_bulbul")

    def test_rwandan_known_nontarget_species_mapping(self):
        """Verifies known non-target birds map to non_target_bird."""
        mapping = self.tax_cfg["rwandan_model_mapping"]
        self.assertEqual(mapping["Chubbs_cis"]["target_class"], "non_target_bird")
        self.assertEqual(mapping["ComWaxbill"]["target_class"], "non_target_bird")
        self.assertEqual(mapping["WBRchat"]["target_class"], "non_target_bird")
        self.assertEqual(mapping["Yellow-fronted Canary"]["target_class"], "non_target_bird")

    def test_birdnet_model_verification_metadata(self):
        """Verifies BirdNET model filename, version, size and SHA256 constants."""
        from annotation_pipeline.src.birdnet.birdnet_adapter import (
            BIRDNET_MODEL_FILE,
            BIRDNET_MODEL_VERSION,
            BIRDNET_MODEL_SIZE_BYTES,
            BIRDNET_MODEL_SHA256,
        )
        self.assertEqual(BIRDNET_MODEL_FILE, "BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite")
        self.assertEqual(BIRDNET_MODEL_VERSION, "2.4.0")
        self.assertEqual(BIRDNET_MODEL_SIZE_BYTES, 51726412)
        self.assertEqual(BIRDNET_MODEL_SHA256, "55f3e4055b1a13bfa9a2452731d0d34f6a02d6b775a334362665892794165e4c")

    def test_birdnet_non_bird_cannot_become_nontarget_bird(self):
        """Verifies amphibians, insects, mammals and environmental sounds cannot become non_target_bird."""
        from annotation_pipeline.src.birdnet.birdnet_adapter import BirdNetAdapter
        adapter = BirdNetAdapter()

        non_bird_test_cases = [
            ("Anaxyrus americanus", "American Toad"),
            ("Acris crepitans", "Northern Cricket Frog"),
            ("Dryophytes cinereus", "Green Treefrog"),
            ("Lithobates catesbeianus", "American Bullfrog"),
            ("Scaphiopus couchii", "Couch's Spadefoot"),
            ("Allonemobius allardi", "Allard's Ground Cricket"),
            ("Amblycorypha oblongifolia", "Oblong-winged Katydid"),
            ("Sciurus carolinensis", "Eastern Gray Squirrel"),
            ("Tamias striatus", "Eastern Chipmunk"),
            ("Dog", "Dog"),
            ("Human vocal", "Human vocal"),
            ("Human whistle", "Human whistle"),
            ("Engine", "Engine"),
            ("Power tools", "Power tools"),
            ("Fireworks", "Fireworks"),
            ("Siren", "Siren"),
        ]

        for sci, com in non_bird_test_cases:
            mapped_cls, is_target = adapter.map_species(sci, com)
            self.assertNotEqual(
                mapped_cls, "non_target_bird",
                f"Non-bird '{sci}_{com}' was improperly mapped to non_target_bird"
            )
            self.assertFalse(is_target)
            self.assertEqual(mapped_cls, "environment_sounds")

    def test_birdnet_non_event_silence_mapping(self):
        """Verifies empty, silence, and background noise (nocall) map to empty string, not a target class."""
        from annotation_pipeline.src.birdnet.birdnet_adapter import BirdNetAdapter
        adapter = BirdNetAdapter()
        for token in ["none", "no_detection", "silence", "noise", "noise_noise", "nocall", "", None]:
            cls, is_target = adapter.map_species(token, token)
            self.assertEqual(cls, "")
            self.assertFalse(is_target)

    def test_birdnet_unknown_label_not_guessed(self):
        """Verifies unknown labels are NOT guessed as non_target_bird or environment_sounds."""
        from annotation_pipeline.src.birdnet.birdnet_adapter import BirdNetAdapter
        adapter = BirdNetAdapter()
        unknown_cases = [
            ("Alienus mysterious", "Martian Bioacoustic"),
            ("Synthetic_Drone_01", "Synthetic Drone"),
            ("Unknown_vocal", "Unknown Vocalization"),
        ]
        for sci, com in unknown_cases:
            cls, is_target = adapter.map_species(sci, com)
            self.assertEqual(cls, "", f"Unknown label '{sci}' was guessed as '{cls}' instead of remaining unmapped")
            self.assertFalse(is_target)

    def test_birdnet_avian_exceptions_mapped_correctly(self):
        """Verifies birds with animal substrings (e.g. Rain Quail, Squirrel Cuckoo) stay birds."""
        from annotation_pipeline.src.birdnet.birdnet_adapter import BirdNetAdapter
        adapter = BirdNetAdapter()

        bird_cases = [
            ("Coturnix coromandelica", "Rain Quail"),
            ("Piaya cayana", "Squirrel Cuckoo"),
            ("Spiloptila clamans", "Cricket Longtail"),
            ("Ailuroedus crassirostris", "Green Catbird"),
            ("Podargus strigoides", "Tawny Frogmouth"),
        ]

        for sci, com in bird_cases:
            mapped_cls, is_target = adapter.map_species(sci, com)
            self.assertEqual(mapped_cls, "non_target_bird")
            self.assertFalse(is_target)

    def test_birdnet_active_label_files_and_hashes(self):
        """Verifies active 6,522-class label files, sizes, line counts and SHA256 hashes."""
        import hashlib
        import birdnet_analyzer

        pkg_dir = os.path.dirname(birdnet_analyzer.__file__)
        ckpt_path = os.path.join(pkg_dir, "checkpoints", "V2.4", "BirdNET_GLOBAL_6K_V2.4_Labels.txt")
        uk_path = os.path.join(pkg_dir, "labels", "V2.4", "BirdNET_GLOBAL_6K_V2.4_Labels_en_uk.txt")

        self.assertTrue(os.path.exists(ckpt_path), f"Checkpoint label file missing: {ckpt_path}")
        self.assertTrue(os.path.exists(uk_path), f"UK label file missing: {uk_path}")

        with open(ckpt_path, "r", encoding="utf-8") as f:
            ckpt_lines = f.read().splitlines()
        with open(uk_path, "r", encoding="utf-8") as f:
            uk_lines = f.read().splitlines()
        self.assertEqual(len(ckpt_lines), 6522, "Checkpoint labels must contain exactly 6,522 classes")
        self.assertEqual(len(uk_lines), 6522, "UK labels must contain exactly 6,522 classes")

        with open(ckpt_path, "rb") as f:
            ckpt_sha = hashlib.sha256(f.read()).hexdigest()
        with open(uk_path, "rb") as f:
            uk_sha = hashlib.sha256(f.read()).hexdigest()

        self.assertEqual(ckpt_sha, "7399780d6743a806d79857f3dea16d8be2ecbd44b745f7e378555bdb7742e685")
        self.assertEqual(uk_sha, "487937b6ad132b8506215523209a87b86adc9dce8e5ed3048ce9268189dddd3d")

    def test_birdnet_11_non_event_classes_exact_indices_and_mappings(self):
        """Verifies all 11 exact non-event/abiotic classes, their exact indices and 5-class target mappings."""
        import birdnet_analyzer
        from annotation_pipeline.src.birdnet.birdnet_adapter import BirdNetAdapter

        pkg_dir = os.path.dirname(birdnet_analyzer.__file__)
        ckpt_path = os.path.join(pkg_dir, "checkpoints", "V2.4", "BirdNET_GLOBAL_6K_V2.4_Labels.txt")
        with open(ckpt_path, "r", encoding="utf-8") as f:
            ckpt_lines = f.read().splitlines()

        adapter = BirdNetAdapter()
        non_event_indices = {
            1949: ("Dog_Dog", "environment_sounds"),
            2143: ("Engine_Engine", "environment_sounds"),
            2152: ("Environmental_Environmental", ""),  # Auxiliary training token: unassigned/empty
            2325: ("Fireworks_Fireworks", "environment_sounds"),
            2609: ("Gun_Gun", "environment_sounds"),
            2818: ("Human non-vocal_Human non-vocal", "environment_sounds"),
            2819: ("Human vocal_Human vocal", "environment_sounds"),
            2820: ("Human whistle_Human whistle", "environment_sounds"),
            3927: ("Noise_Noise", ""),  # Auxiliary training token: unassigned/empty
            4862: ("Power tools_Power tools", "environment_sounds"),
            5560: ("Siren_Siren", "environment_sounds"),
        }

        self.assertEqual(len(non_event_indices), 11, "Must enumerate exactly 11 non-event classes")

        for idx, (expected_label, expected_target_cls) in sorted(non_event_indices.items()):
            actual_label = ckpt_lines[idx]
            self.assertEqual(actual_label, expected_label, f"Index {idx} label mismatch: {actual_label} != {expected_label}")
            sci, com = actual_label.split("_", 1)
            mapped_cls, is_target = adapter.map_species(sci, com)
            self.assertEqual(
                mapped_cls, expected_target_cls,
                f"Class '{actual_label}' at index {idx} mapped to '{mapped_cls}', expected '{expected_target_cls}'"
            )
            self.assertFalse(is_target, f"Non-event class '{actual_label}' should not be a target species")
            self.assertNotEqual(mapped_cls, "non_target_bird", f"Non-event '{actual_label}' became non_target_bird!")

    def test_birdnet_auxiliary_training_classes_not_active_detections(self):
        """Verifies Noise_Noise and Environmental_Environmental are auxiliary training classes, not active detectors for wind/rain."""
        from annotation_pipeline.src.birdnet.birdnet_adapter import BirdNetAdapter
        adapter = BirdNetAdapter()

        # Both auxiliary classes must map to empty string (unassigned / non-event)
        cls_env, is_tgt_env = adapter.map_species("Environmental", "Environmental")
        self.assertEqual(cls_env, "", "Environmental_Environmental must map to empty string (non-event)")
        self.assertFalse(is_tgt_env)

        cls_noise, is_tgt_noise = adapter.map_species("Noise", "Noise")
        self.assertEqual(cls_noise, "", "Noise_Noise must map to empty string (non-event)")
        self.assertFalse(is_tgt_noise)

        # Neither can be non_target_bird or environment_sounds
        self.assertNotEqual(cls_env, "non_target_bird")
        self.assertNotEqual(cls_env, "environment_sounds")
        self.assertNotEqual(cls_noise, "non_target_bird")
        self.assertNotEqual(cls_noise, "environment_sounds")

    def test_birdnet_target_species_exact_indices(self):
        """Verifies exact indices for target agricultural pest species in BirdNET V2.4."""
        import birdnet_analyzer
        from annotation_pipeline.src.birdnet.birdnet_adapter import BirdNetAdapter

        pkg_dir = os.path.dirname(birdnet_analyzer.__file__)
        ckpt_path = os.path.join(pkg_dir, "checkpoints", "V2.4", "BirdNET_GLOBAL_6K_V2.4_Labels.txt")
        with open(ckpt_path, "r", encoding="utf-8") as f:
            ckpt_lines = f.read().splitlines()

        adapter = BirdNetAdapter()
        target_indices = {
            4732: ("Ploceus cucullatus_Village Weaver", "village_weaver"),
            5134: ("Pycnonotus barbatus_Common Bulbul", "common_bulbul"),
            5201: ("Quelea quelea_Red-billed Quelea", "red_billed_quelea"),
        }

        for idx, (expected_label, expected_target) in target_indices.items():
            actual_label = ckpt_lines[idx]
            self.assertEqual(actual_label, expected_label, f"Index {idx} target label mismatch")
            sci, com = actual_label.split("_", 1)
            mapped_cls, is_target = adapter.map_species(sci, com)
            self.assertEqual(mapped_cls, expected_target)
            self.assertTrue(is_target)

    def test_bee_eater_species_map_to_non_target_bird(self):
        """Regression Test: All Bee-eater species (Meropidae) must map to non_target_bird, NEVER environment_sounds."""
        from annotation_pipeline.src.birdnet.birdnet_adapter import BirdNetAdapter
        adapter = BirdNetAdapter()

        bee_eaters = [
            ("Merops apiaster", "European Bee-eater"),
            ("Merops persicus", "Blue-cheeked Bee-eater"),
            ("Merops orientalis", "Green Bee-eater"),
            ("Merops pusillus", "Little Bee-eater"),
            ("Merops albicollis", "White-throated Bee-eater"),
            ("Merops bulocki", "Red-throated Bee-eater"),
            ("Merops nubicus", "Northern Carmine Bee-eater"),
            ("Merops nubicoides", "Southern Carmine Bee-eater"),
            ("Merops hirundineus", "Swallow-tailed Bee-eater"),
            ("Merops gularis", "Black Bee-eater"),
            ("Merops boehmi", "Boehm's Bee-eater"),
            ("Merops revoilii", "Somali Bee-eater"),
            ("Merops oreobates", "Cinnamon-chested Bee-eater"),
        ]

        for sci, com in bee_eaters:
            mapped_cls, is_target = adapter.map_species(sci, com)
            self.assertEqual(
                mapped_cls, "non_target_bird",
                f"Bee-eater '{com}' ({sci}) was mapped to '{mapped_cls}' instead of 'non_target_bird'"
            )
            self.assertFalse(is_target)
            self.assertNotEqual(
                mapped_cls, "environment_sounds",
                f"CRITICAL: Bee-eater '{com}' ({sci}) was improperly mapped to 'environment_sounds'!"
            )

    def test_environmental_sounds_whitelist_and_power_tools(self):
        """Regression Test: Supported environmental classes map to environment_sounds, NEVER non_target_bird."""
        from annotation_pipeline.src.birdnet.birdnet_adapter import BirdNetAdapter
        adapter = BirdNetAdapter()

        env_classes = [
            ("Power tools", "Power tools"),
            ("Engine", "Engine"),
            ("Human vocal", "Human vocal"),
            ("Human non-vocal", "Human non-vocal"),
            ("Human whistle", "Human whistle"),
            ("Dog", "Dog"),
            ("Fireworks", "Fireworks"),
            ("Gun", "Gun"),
            ("Siren", "Siren"),
        ]

        for sci, com in env_classes:
            mapped_cls, is_target = adapter.map_species(sci, com)
            self.assertEqual(
                mapped_cls, "environment_sounds",
                f"Environmental sound '{com}' ({sci}) was mapped to '{mapped_cls}' instead of 'environment_sounds'"
            )
            self.assertFalse(is_target)
            self.assertNotEqual(
                mapped_cls, "non_target_bird",
                f"Environmental sound '{com}' ({sci}) was improperly mapped to 'non_target_bird'!"
            )

    def test_unknown_and_unsupported_labels_unassigned(self):
        """Regression Test: Unknown or unsupported labels must map to empty string, NEVER environment_sounds."""
        from annotation_pipeline.src.birdnet.birdnet_adapter import BirdNetAdapter
        adapter = BirdNetAdapter()

        unknown_labels = [
            ("Alien_Sound", "Alien_Sound"),
            ("Mechanical_Buzz", "Mechanical_Buzz"),
            ("Unknown_Noise_123", "Unknown_Noise_123"),
            ("Synthetic_Tone", "Synthetic_Tone"),
        ]

        for sci, com in unknown_labels:
            mapped_cls, is_target = adapter.map_species(sci, com)
            self.assertEqual(
                mapped_cls, "",
                f"Unknown label '{com}' was mapped to '{mapped_cls}' instead of empty string (unassigned)"
            )
            self.assertFalse(is_target)


    def test_unsupported_labels_with_animal_keywords_remain_unassigned(self):
        """Regression Test: Unsupported labels with words like frog, cricket, wolf, bee must remain unassigned, NEVER environment_sounds."""
        from annotation_pipeline.src.birdnet.birdnet_adapter import BirdNetAdapter
        adapter = BirdNetAdapter()

        unsupported_keyword_cases = [
            ("Canis simensis", "Ethiopian Wolf"),
            ("Chrysocyon brachyurus", "Maned Wolf"),
            ("Dendrobates tinctorius", "Dyeing Dart Frog"),
            ("Synthetic_Frog", "Synthetic Frog Noise"),
            ("Gryllus bimaculatus", "Two-spotted Cricket"),
            ("Cave_Cricket", "Cave Cricket Vocalization"),
            ("Megachile rotundata", "Alfalfa Leafcutter Bee"),
            ("Wild_Bee", "Wild Bee Buzz"),
            ("Desert_Wolf_01", "Desert Wolf"),
            ("Tree_Frog_Synthetic", "Generic Tree Frog"),
        ]

        for sci, com in unsupported_keyword_cases:
            mapped_cls, is_target = adapter.map_species(sci, com)
            self.assertEqual(
                mapped_cls, "",
                f"Unsupported label '{com}' ({sci}) was improperly mapped to '{mapped_cls}' based on keyword, expected '' (unassigned)"
            )
            self.assertFalse(is_target)

    def test_birds_with_misleading_keywords_remain_non_target_bird(self):
        """Regression Test: Birds containing keywords (frog, cricket, cat, quail, bee-eater) must remain non_target_bird."""
        from annotation_pipeline.src.birdnet.birdnet_adapter import BirdNetAdapter
        adapter = BirdNetAdapter()

        misleading_bird_cases = [
            ("Coturnix coromandelica", "Rain Quail"),
            ("Piaya cayana", "Squirrel Cuckoo"),
            ("Spiloptila clamans", "Cricket Longtail"),
            ("Ailuroedus crassirostris", "Green Catbird"),
            ("Podargus strigoides", "Tawny Frogmouth"),
            ("Merops apiaster", "European Bee-eater"),
            ("Merops persicus", "Blue-cheeked Bee-eater"),
            ("Merops pusillus", "Little Bee-eater"),
            ("Spiloptila clamans", "Cricket Warbler"),
        ]

        for sci, com in misleading_bird_cases:
            mapped_cls, is_target = adapter.map_species(sci, com)
            self.assertEqual(
                mapped_cls, "non_target_bird",
                f"Bird '{com}' ({sci}) was mapped to '{mapped_cls}' instead of 'non_target_bird'"
            )
            self.assertFalse(is_target)


if __name__ == "__main__":
    unittest.main()
