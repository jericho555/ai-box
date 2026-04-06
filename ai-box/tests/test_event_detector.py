from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

# Keep imports stable when tests are run directly from different working directories.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

_SPEC = importlib.util.spec_from_file_location("event_detector", PROJECT_ROOT / "core" / "event_detector.py")
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError("Unable to load event_detector module for tests")
_event_detector = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _event_detector
_SPEC.loader.exec_module(_event_detector)

EventDetector = _event_detector.EventDetector
EventLevel = _event_detector.EventLevel
EventPolicy = _event_detector.EventPolicy


class TestEventDetector(unittest.TestCase):
    def test_first_event_at_zero_timestamp_is_not_blocked_by_cooldown(self) -> None:
        detector = EventDetector(policy=EventPolicy(cooldown_seconds=10))

        event = detector.detect(
            camera_id="cam-1",
            timestamp=0.0,
            action_score=1.0,
            object_labels=["suspicious"],
            person_confidence=1.0,
        )

        self.assertIsNotNone(event)
        assert event is not None
        self.assertEqual(event.level, EventLevel.HIGH_RISK)

    def test_high_risk_requires_suspicious_object(self) -> None:
        detector = EventDetector(
            policy=EventPolicy(suspicious_threshold=0.55, high_risk_threshold=0.8, cooldown_seconds=0)
        )

        event = detector.detect(
            camera_id="cam-1",
            timestamp=20.0,
            action_score=1.0,
            object_labels=["phone"],
            person_confidence=1.0,
        )

        self.assertIsNone(event)

    def test_suspicious_action_with_suspicious_object_is_high_risk(self) -> None:
        detector = EventDetector(
            policy=EventPolicy(suspicious_threshold=0.55, high_risk_threshold=0.9, cooldown_seconds=0)
        )

        event = detector.detect(
            camera_id="cam-1",
            timestamp=21.0,
            action_score=0.6,
            object_labels=["suspicious"],
            person_confidence=0.2,
        )

        self.assertIsNotNone(event)
        assert event is not None
        self.assertEqual(event.level, EventLevel.SUSPICIOUS)

    def test_normal_object_and_normal_action_stays_normal(self) -> None:
        detector = EventDetector(
            policy=EventPolicy(suspicious_threshold=0.55, high_risk_threshold=0.8, cooldown_seconds=0)
        )

        event = detector.detect(
            camera_id="cam-1",
            timestamp=22.0,
            action_score=0.2,
            object_labels=["normal"],
            person_confidence=0.3,
        )

        self.assertIsNone(event)

    def test_action_only_escalation_is_disabled_by_default(self) -> None:
        detector = EventDetector(
            policy=EventPolicy(suspicious_threshold=0.55, high_risk_threshold=0.8, cooldown_seconds=0)
        )

        e1 = detector.detect("cam-1", 30.0, 0.95, ["normal"], 0.95)
        e2 = detector.detect("cam-1", 31.0, 0.96, ["normal"], 0.95)
        e3 = detector.detect("cam-1", 32.0, 0.97, ["normal"], 0.95)

        self.assertIsNone(e1)
        self.assertIsNone(e2)
        self.assertIsNone(e3)

    def test_action_only_escalation_requires_consecutive_hits(self) -> None:
        detector = EventDetector(
            policy=EventPolicy(suspicious_threshold=0.55, high_risk_threshold=0.8, cooldown_seconds=0),
            behavior_plugin="shoplifting",
            behavior_config={
                "suspicious_labels": ["suspicious"],
                "allow_action_only_escalation": True,
                "action_only_threshold": 0.9,
                "action_only_min_hits": 3,
            },
        )

        first = detector.detect("cam-1", 40.0, 0.91, ["normal"], 0.90)
        second = detector.detect("cam-1", 41.0, 0.93, ["normal"], 0.90)
        third = detector.detect("cam-1", 42.0, 0.95, ["normal"], 0.90)

        self.assertIsNone(first)
        self.assertIsNone(second)
        self.assertIsNotNone(third)
        assert third is not None
        self.assertEqual(third.level, EventLevel.SUSPICIOUS)

    def test_action_only_escalation_streak_resets_when_signal_drops(self) -> None:
        detector = EventDetector(
            policy=EventPolicy(suspicious_threshold=0.55, high_risk_threshold=0.8, cooldown_seconds=0),
            behavior_plugin="shoplifting",
            behavior_config={
                "suspicious_labels": ["suspicious"],
                "allow_action_only_escalation": True,
                "action_only_threshold": 0.9,
                "action_only_min_hits": 2,
            },
        )

        self.assertIsNone(detector.detect("cam-1", 50.0, 0.92, ["normal"], 0.90))
        self.assertIsNone(detector.detect("cam-1", 51.0, 0.40, ["normal"], 0.90))
        self.assertIsNone(detector.detect("cam-1", 52.0, 0.95, ["normal"], 0.90))
        event = detector.detect("cam-1", 53.0, 0.96, ["normal"], 0.90)
        self.assertIsNotNone(event)
        assert event is not None
        self.assertEqual(event.level, EventLevel.SUSPICIOUS)

    def test_update_behavior_config_hot_applies_fallback_knobs(self) -> None:
        detector = EventDetector(
            policy=EventPolicy(suspicious_threshold=0.55, high_risk_threshold=0.8, cooldown_seconds=0),
            behavior_plugin="shoplifting",
            behavior_config={
                "suspicious_labels": ["suspicious"],
                "allow_action_only_escalation": False,
                "action_only_threshold": 0.9,
                "action_only_min_hits": 3,
            },
        )

        applied = detector.update_behavior_config(
            {
                "allow_action_only_escalation": True,
                "action_only_threshold": 0.85,
                "action_only_min_hits": 2,
            }
        )
        self.assertTrue(applied["allow_action_only_escalation"])
        self.assertEqual(applied["action_only_min_hits"], 2)

        # After hot-update, fallback should trigger on the second high-action hit.
        self.assertIsNone(detector.detect("cam-1", 60.0, 0.86, ["normal"], 0.7))
        event = detector.detect("cam-1", 61.0, 0.88, ["normal"], 0.7)
        self.assertIsNotNone(event)
        assert event is not None
        self.assertEqual(event.level, EventLevel.SUSPICIOUS)

    def test_cooldown_blocks_and_then_allows_events(self) -> None:
        detector = EventDetector(policy=EventPolicy(cooldown_seconds=10))

        first = detector.detect("cam-1", 100.0, 1.0, ["suspicious"], 1.0)
        blocked = detector.detect("cam-1", 105.0, 1.0, ["suspicious"], 1.0)
        after = detector.detect("cam-1", 111.0, 1.0, ["suspicious"], 1.0)

        self.assertIsNotNone(first)
        self.assertIsNone(blocked)
        self.assertIsNotNone(after)

    def test_stale_timestamp_after_event_is_ignored(self) -> None:
        detector = EventDetector(policy=EventPolicy(cooldown_seconds=0))

        first = detector.detect("cam-1", 20.0, 1.0, ["suspicious"], 1.0)
        stale = detector.detect("cam-1", 19.0, 1.0, ["suspicious"], 1.0)

        self.assertIsNotNone(first)
        self.assertIsNone(stale)

    def test_policy_update_supports_partial_updates(self) -> None:
        detector = EventDetector(
            policy=EventPolicy(suspicious_threshold=0.5, high_risk_threshold=0.8, cooldown_seconds=10)
        )

        detector.update_policy({"cooldown_seconds": 3})

        self.assertEqual(detector.policy.suspicious_threshold, 0.5)
        self.assertEqual(detector.policy.high_risk_threshold, 0.8)
        self.assertEqual(detector.policy.cooldown_seconds, 3)

    def test_policy_update_rejects_invalid_values(self) -> None:
        detector = EventDetector(policy=EventPolicy())

        bad_cfgs = [
            {"suspicious_threshold": 1.2},
            {"high_risk_threshold": -0.1},
            {"suspicious_threshold": 0.9, "high_risk_threshold": 0.7},
            {"cooldown_seconds": -1},
        ]
        for cfg in bad_cfgs:
            with self.assertRaises(ValueError):
                detector.update_policy(cfg)

    def test_scores_are_clamped_to_unit_range(self) -> None:
        detector = EventDetector(policy=EventPolicy(cooldown_seconds=0))

        event = detector.detect(
            camera_id="cam-1",
            timestamp=5.0,
            action_score=10.0,
            object_labels=["suspicious"],
            person_confidence=4.0,
        )

        self.assertIsNotNone(event)
        assert event is not None
        self.assertEqual(event.score, 1.0)

    def test_burglary_plugin_emits_burglary_category(self) -> None:
        detector = EventDetector(
            policy=EventPolicy(suspicious_threshold=0.4, high_risk_threshold=0.7, cooldown_seconds=0),
            behavior_plugin="burglary",
            behavior_config={"suspicious_labels": ["crowbar"]},
        )

        event = detector.detect(
            camera_id="cam-1",
            timestamp=12.0,
            action_score=0.8,
            object_labels=["crowbar"],
            person_confidence=0.9,
        )

        self.assertIsNotNone(event)
        assert event is not None
        self.assertEqual(event.category, "burglary")
        self.assertEqual(event.alert_type, "burglary")

    def test_unknown_plugin_name_falls_back_to_shoplifting(self) -> None:
        detector = EventDetector(
            policy=EventPolicy(suspicious_threshold=0.55, high_risk_threshold=0.8, cooldown_seconds=0),
            behavior_plugin="unknown-plugin",
            suspicious_labels=["suspicious"],
        )

        event = detector.detect(
            camera_id="cam-1",
            timestamp=8.0,
            action_score=1.0,
            object_labels=["suspicious"],
            person_confidence=1.0,
        )

        self.assertIsNotNone(event)
        assert event is not None
        self.assertEqual(event.category, "shoplifting")

    def test_loitering_plugin_emits_loitering_category(self) -> None:
        detector = EventDetector(
            policy=EventPolicy(suspicious_threshold=0.45, high_risk_threshold=0.75, cooldown_seconds=0),
            behavior_plugin="loitering",
            behavior_config={"suspicious_labels": ["loitering"]},
        )

        event = detector.detect(
            camera_id="cam-1",
            timestamp=13.0,
            action_score=0.8,
            object_labels=["loitering"],
            person_confidence=0.9,
        )

        self.assertIsNotNone(event)
        assert event is not None
        self.assertEqual(event.category, "loitering")
        self.assertEqual(event.alert_type, "loitering")

if __name__ == "__main__":
    unittest.main()

