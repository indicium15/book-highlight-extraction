"""
Folder-watch mode — automatically process new images as they arrive.

Usage (via CLI flag):
    python -m src.extract ./watched_folder/ --watch -o output/quotes.json
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable

from watchdog.events import FileCreatedEvent, FileSystemEventHandler
from watchdog.observers import Observer

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".heic", ".webp"}
)


class _ImageHandler(FileSystemEventHandler):
    def __init__(self, callback: Callable[[Path], None]) -> None:
        super().__init__()
        self._callback = callback

    def on_created(self, event: FileCreatedEvent) -> None:  # type: ignore[override]
        if event.is_directory:
            return
        path = Path(event.src_path)
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            logger.info("New image detected: %s", path.name)
            try:
                self._callback(path)
            except Exception as exc:  # noqa: BLE001
                logger.error("Error processing %s: %s", path.name, exc)


class FolderWatcher:
    """
    Watch *folder* for new images and invoke *on_new_image* for each one.

    Parameters
    ----------
    folder:
        Directory to monitor.
    on_new_image:
        Callable that receives the Path of each new image file.
    poll_interval:
        Seconds between watchdog checks (passed to the Observer).
    """

    def __init__(
        self,
        folder: str | Path,
        on_new_image: Callable[[Path], None],
        poll_interval: int = 5,
    ) -> None:
        self.folder = Path(folder)
        self._handler = _ImageHandler(on_new_image)
        self._observer = Observer(timeout=poll_interval)
        self._observer.schedule(self._handler, str(self.folder), recursive=False)

    def start(self) -> None:
        self._observer.start()
        logger.info("Watching %s for new images…", self.folder)
        try:
            while self._observer.is_alive():
                time.sleep(1)
        except KeyboardInterrupt:
            self.stop()

    def stop(self) -> None:
        self._observer.stop()
        self._observer.join()
        logger.info("Watcher stopped.")
