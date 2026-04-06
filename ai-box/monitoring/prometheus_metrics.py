from __future__ import annotations


try:
    from prometheus_client import Counter, Gauge, start_http_server
except Exception:  # pragma: no cover - optional dependency fallback
    Counter = Gauge = None
    start_http_server = None


class Metrics:
    def __init__(self) -> None:
        self._enabled = Counter is not None and Gauge is not None
        self._serving = False
        if not self._enabled:
            return

        self.incidents = Counter("aibox_incidents_total", "Detected incidents", ["level"])
        self.fps = Gauge("aibox_frame_rate", "Current processing FPS", ["camera_id"])
        self.gpu_usage = Gauge("aibox_gpu_usage_percent", "GPU usage percent")
        self.camera_count = Gauge("aibox_camera_count", "Connected camera count")

    def serve(self, host: str, port: int) -> None:
        if start_http_server is None or self._serving:
            return
        start_http_server(port=port, addr=host)
        self._serving = True

    def set_fps(self, camera_id: str, value: float) -> None:
        if self._enabled:
            self.fps.labels(camera_id=camera_id).set(value)

    def set_gpu_usage(self, value: float) -> None:
        if self._enabled:
            self.gpu_usage.set(value)

    def set_camera_count(self, value: int) -> None:
        if self._enabled:
            self.camera_count.set(value)

    def inc_incident(self, level: str) -> None:
        if self._enabled:
            self.incidents.labels(level=level).inc()

