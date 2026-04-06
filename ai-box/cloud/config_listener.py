from __future__ import annotations

import threading
import time
import importlib
from typing import Any, Callable, Dict, Optional

from .firebase_client import FirebaseClient

get_logger = getattr(importlib.import_module("utils.logging"), "get_logger")

logger = get_logger(__name__)


class ConfigListener:
    """Poll Firebase for device config changes and invoke a callback on updates.

    Ownership guard
    ---------------
    When ``owner_only=True`` (the default) the listener delegates to
    :py:meth:`~cloud.firebase_client.FirebaseClient.fetch_device_config` with
    ``owner_only=True``, which silently discards any settings document whose
    ``updatedBy`` field does not match the device's ``ownerId``.  This ensures
    that shared / linked users cannot push configuration changes to the device
    — only the owner can.
    """

    def __init__(
        self,
        firebase_client: FirebaseClient,
        poll_interval_seconds: int = 5,
        owner_only: bool = True,
    ) -> None:
        self.firebase_client = firebase_client
        self.poll_interval_seconds = poll_interval_seconds
        self.owner_only = owner_only
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._latest: Dict[str, Any] = {}

    def start(self, on_update: Callable[[Dict[str, Any]], None]) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()

        def loop() -> None:
            while not self._stop_event.is_set():
                try:
                    cfg = self.firebase_client.fetch_device_config(owner_only=self.owner_only)
                    if cfg and cfg != self._latest:
                        self._latest = cfg
                        logger.info("Device config updated from cloud.")
                        on_update(cfg)
                except Exception as exc:  # pragma: no cover
                    logger.exception("Config polling error (will retry): %s", exc)
                time.sleep(self.poll_interval_seconds)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def get_current(self) -> Dict[str, Any]:
        return dict(self._latest)

    def seed_current(self, cfg: Dict[str, Any]) -> None:
        """Seed latest config so polling does not immediately re-emit identical settings."""
        self._latest = dict(cfg)

