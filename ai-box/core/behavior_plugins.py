from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Protocol


@dataclass
class BehaviorContext:
    camera_id: str
    action_score: float
    person_confidence: float
    object_labels: set[str]
    suspicious_threshold: float
    high_risk_threshold: float


@dataclass
class BehaviorDecision:
    level: str
    score: float
    reason: str
    category: str
    alert_type: str


class BehaviorPlugin(Protocol):
    name: str

    def evaluate(self, ctx: BehaviorContext) -> BehaviorDecision: ...


def _clamp_unit(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


class _BaseWeightedPlugin:
    name = "base"
    category = "security"
    alert_type = "suspicious_activity"

    def __init__(self, suspicious_labels: Iterable[str], w_action: float, w_person: float, object_boost: float) -> None:
        self._suspicious_labels = {str(label).strip().lower() for label in suspicious_labels if str(label).strip()}
        self._w_action = float(w_action)
        self._w_person = float(w_person)
        self._object_boost = float(object_boost)

    def _suspicious_object_seen(self, object_labels: set[str]) -> bool:
        return bool(object_labels.intersection(self._suspicious_labels))


class ShopliftingPlugin(_BaseWeightedPlugin):
    name = "shoplifting"
    category = "shoplifting"
    alert_type = "shoplifting"

    def __init__(
        self,
        suspicious_labels: Iterable[str] | None = None,
        allow_action_only_escalation: bool = False,
        action_only_threshold: float = 0.9,
        action_only_min_hits: int = 3,
    ) -> None:
        super().__init__(
            suspicious_labels=suspicious_labels or {"suspicious"},
            w_action=0.65,
            w_person=0.20,
            object_boost=0.15,
        )
        self._allow_action_only_escalation = bool(allow_action_only_escalation)
        self._action_only_threshold = _clamp_unit(action_only_threshold)
        self._action_only_min_hits = max(1, int(action_only_min_hits))
        self._action_only_hits: dict[str, int] = {}

    def evaluate(self, ctx: BehaviorContext) -> BehaviorDecision:
        suspicious_object_seen = self._suspicious_object_seen(ctx.object_labels)
        action_score = _clamp_unit(ctx.action_score)
        combined_score = _clamp_unit(
            self._w_action * action_score
            + self._w_person * _clamp_unit(ctx.person_confidence)
            + (self._object_boost if suspicious_object_seen else 0.0)
        )

        # best.pt is treated as binary object intent (normal/suspicious).
        # Raise events only when object is suspicious and action is suspicious.
        suspicious_action = action_score >= ctx.suspicious_threshold

        level = "NORMAL"
        reason = "normal pattern"
        if suspicious_object_seen and action_score >= ctx.high_risk_threshold:
            self._action_only_hits[ctx.camera_id] = 0
            level = "HIGH_RISK"
            reason = "suspicious object with high-confidence shoplifting action"
        elif suspicious_object_seen and suspicious_action:
            self._action_only_hits[ctx.camera_id] = 0
            level = "SUSPICIOUS"
            reason = "suspicious object with shoplifting action"
        elif self._allow_action_only_escalation and action_score >= self._action_only_threshold:
            hits = self._action_only_hits.get(ctx.camera_id, 0) + 1
            self._action_only_hits[ctx.camera_id] = hits
            if hits >= self._action_only_min_hits:
                # Action-only escalation is intentionally capped at SUSPICIOUS.
                level = "SUSPICIOUS"
                reason = "high-confidence shoplifting action without suspicious object"
                combined_score = max(combined_score, action_score)
        else:
            self._action_only_hits[ctx.camera_id] = 0

        return BehaviorDecision(
            level=level,
            score=combined_score,
            reason=reason,
            category=self.category,
            alert_type=self.alert_type,
        )


class BurglaryPlugin(_BaseWeightedPlugin):
    name = "burglary"
    category = "burglary"
    alert_type = "burglary"

    def __init__(self, suspicious_labels: Iterable[str] | None = None) -> None:
        super().__init__(
            suspicious_labels=suspicious_labels or {"intrusion", "window_break", "forced_entry", "crowbar"},
            w_action=0.70,
            w_person=0.15,
            object_boost=0.25,
        )

    def evaluate(self, ctx: BehaviorContext) -> BehaviorDecision:
        suspicious_object_seen = self._suspicious_object_seen(ctx.object_labels)
        combined_score = _clamp_unit(
            self._w_action * _clamp_unit(ctx.action_score)
            + self._w_person * _clamp_unit(ctx.person_confidence)
            + (self._object_boost if suspicious_object_seen else 0.0)
        )

        level = "NORMAL"
        reason = "normal pattern"
        if suspicious_object_seen and combined_score >= ctx.high_risk_threshold:
            level = "HIGH_RISK"
            reason = "possible forced-entry behavior"
        elif suspicious_object_seen and combined_score >= ctx.suspicious_threshold:
            level = "SUSPICIOUS"
            reason = "possible intrusion behavior"
        elif _clamp_unit(ctx.action_score) >= ctx.high_risk_threshold:
            level = "SUSPICIOUS"
            reason = "elevated movement pattern"

        return BehaviorDecision(
            level=level,
            score=combined_score,
            reason=reason,
            category=self.category,
            alert_type=self.alert_type,
        )


class LoiteringPlugin(_BaseWeightedPlugin):
    name = "loitering"
    category = "loitering"
    alert_type = "loitering"

    def __init__(self, suspicious_labels: Iterable[str] | None = None) -> None:
        super().__init__(
            suspicious_labels=suspicious_labels or {"loitering", "lingering", "trespassing"},
            w_action=0.60,
            w_person=0.25,
            object_boost=0.20,
        )

    def evaluate(self, ctx: BehaviorContext) -> BehaviorDecision:
        suspicious_object_seen = self._suspicious_object_seen(ctx.object_labels)
        combined_score = _clamp_unit(
            self._w_action * _clamp_unit(ctx.action_score)
            + self._w_person * _clamp_unit(ctx.person_confidence)
            + (self._object_boost if suspicious_object_seen else 0.0)
        )

        level = "NORMAL"
        reason = "normal pattern"
        if combined_score >= ctx.high_risk_threshold and suspicious_object_seen:
            level = "HIGH_RISK"
            reason = "prolonged suspicious presence"
        elif combined_score >= ctx.suspicious_threshold:
            level = "SUSPICIOUS"
            reason = "possible loitering pattern"

        return BehaviorDecision(
            level=level,
            score=combined_score,
            reason=reason,
            category=self.category,
            alert_type=self.alert_type,
        )


def get_behavior_plugin(plugin_name: str, params: dict | None = None) -> BehaviorPlugin:
    cfg = dict(params or {})
    name = str(plugin_name or "shoplifting").strip().lower()
    suspicious_labels = cfg.get("suspicious_labels")

    if name == "burglary":
        return BurglaryPlugin(suspicious_labels=suspicious_labels)
    if name == "loitering":
        return LoiteringPlugin(suspicious_labels=suspicious_labels)
    return ShopliftingPlugin(
        suspicious_labels=suspicious_labels,
        allow_action_only_escalation=bool(cfg.get("allow_action_only_escalation", False)),
        action_only_threshold=float(cfg.get("action_only_threshold", 0.9)),
        action_only_min_hits=int(cfg.get("action_only_min_hits", 3)),
    )

