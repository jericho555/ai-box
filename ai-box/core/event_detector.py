from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import importlib
from typing import Dict, Iterable

_behavior_plugins = importlib.import_module("core.behavior_plugins")
BehaviorContext = getattr(_behavior_plugins, "BehaviorContext")
get_behavior_plugin = getattr(_behavior_plugins, "get_behavior_plugin")


class EventLevel(str, Enum):
    NORMAL = "NORMAL"
    SUSPICIOUS = "SUSPICIOUS"
    HIGH_RISK = "HIGH_RISK"


@dataclass
class IncidentEvent:
    camera_id: str
    timestamp: float
    level: EventLevel
    score: float
    reason: str
    category: str = "shoplifting"
    alert_type: str = "shoplifting"


@dataclass
class EventPolicy:
    suspicious_threshold: float = 0.55
    high_risk_threshold: float = 0.8
    cooldown_seconds: int = 10

    def __post_init__(self) -> None:
        _validate_thresholds(
            suspicious_threshold=self.suspicious_threshold,
            high_risk_threshold=self.high_risk_threshold,
        )
        if self.cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must be non-negative")


def _clamp_unit(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _validate_thresholds(suspicious_threshold: float, high_risk_threshold: float) -> None:
    if not (0.0 <= suspicious_threshold <= 1.0):
        raise ValueError("suspicious_threshold must be between 0 and 1")
    if not (0.0 <= high_risk_threshold <= 1.0):
        raise ValueError("high_risk_threshold must be between 0 and 1")
    if suspicious_threshold > high_risk_threshold:
        raise ValueError("suspicious_threshold cannot exceed high_risk_threshold")


class EventDetector:
    def __init__(
        self,
        policy: EventPolicy,
        suspicious_labels: Iterable[str] | None = None,
        behavior_plugin: str = "shoplifting",
        behavior_config: dict | None = None,
    ) -> None:
        self.policy = policy
        plugin_cfg = dict(behavior_config or {})
        if suspicious_labels and "suspicious_labels" not in plugin_cfg:
            plugin_cfg["suspicious_labels"] = list(suspicious_labels)
        self._behavior_plugin_name = str(behavior_plugin or "shoplifting").strip().lower()
        self._behavior_cfg = dict(plugin_cfg)
        self._behavior = get_behavior_plugin(self._behavior_plugin_name, self._behavior_cfg)
        self._last_event_ts: Dict[str, float] = {}

    def update_behavior_config(self, cfg: dict) -> dict[str, object]:
        """Hot-apply behavior plugin settings from remote config.

        Accepted keys are intentionally narrow to avoid accidental schema drift.
        """
        if not isinstance(cfg, dict):
            raise ValueError("behavior config patch must be a dict")

        next_cfg = dict(self._behavior_cfg)
        applied: dict[str, object] = {}

        if "allow_action_only_escalation" in cfg:
            raw = cfg["allow_action_only_escalation"]
            if isinstance(raw, bool):
                value = raw
            else:
                value = str(raw).strip().lower() in {"1", "true", "yes", "on"}
            next_cfg["allow_action_only_escalation"] = value
            applied["allow_action_only_escalation"] = value

        if "action_only_threshold" in cfg:
            threshold = max(0.0, min(1.0, float(cfg["action_only_threshold"])))
            next_cfg["action_only_threshold"] = threshold
            applied["action_only_threshold"] = threshold

        if "action_only_min_hits" in cfg:
            min_hits = max(1, int(cfg["action_only_min_hits"]))
            next_cfg["action_only_min_hits"] = min_hits
            applied["action_only_min_hits"] = min_hits

        if "suspicious_labels" in cfg:
            raw = cfg["suspicious_labels"]
            if isinstance(raw, str):
                labels = [item.strip() for item in raw.split(",") if item.strip()]
            else:
                labels = [str(item).strip() for item in raw if str(item).strip()]
            next_cfg["suspicious_labels"] = labels
            applied["suspicious_labels"] = labels

        if applied:
            self._behavior_cfg = next_cfg
            self._behavior = get_behavior_plugin(self._behavior_plugin_name, self._behavior_cfg)

        return applied

    def update_policy(self, cfg: dict) -> None:
        next_suspicious = float(cfg.get("suspicious_threshold", self.policy.suspicious_threshold))
        next_high_risk = float(cfg.get("high_risk_threshold", self.policy.high_risk_threshold))
        next_cooldown = int(cfg.get("cooldown_seconds", self.policy.cooldown_seconds))

        _validate_thresholds(
            suspicious_threshold=next_suspicious,
            high_risk_threshold=next_high_risk,
        )
        if next_cooldown < 0:
            raise ValueError("cooldown_seconds must be non-negative")

        self.policy.suspicious_threshold = next_suspicious
        self.policy.high_risk_threshold = next_high_risk
        self.policy.cooldown_seconds = next_cooldown

    def detect(
        self,
        camera_id: str,
        timestamp: float,
        action_score: float,
        object_labels: Iterable[str] | None,
        person_confidence: float,
    ) -> IncidentEvent | None:
        last_event_ts = self._last_event_ts.get(camera_id)
        if last_event_ts is not None and timestamp - last_event_ts < self.policy.cooldown_seconds:
            return None

        if last_event_ts is not None and timestamp < last_event_ts:
            return None

        labels = {str(label).lower() for label in (object_labels or []) if label}
        decision = self._behavior.evaluate(
            BehaviorContext(
                camera_id=camera_id,
                action_score=_clamp_unit(action_score),
                person_confidence=_clamp_unit(person_confidence),
                object_labels=labels,
                suspicious_threshold=self.policy.suspicious_threshold,
                high_risk_threshold=self.policy.high_risk_threshold,
            )
        )
        level = EventLevel(str(decision.level))

        if level == EventLevel.NORMAL:
            return None

        self._last_event_ts[camera_id] = timestamp
        return IncidentEvent(
            camera_id=camera_id,
            timestamp=timestamp,
            level=level,
            score=float(decision.score),
            reason=str(decision.reason),
            category=str(decision.category),
            alert_type=str(decision.alert_type),
        )

