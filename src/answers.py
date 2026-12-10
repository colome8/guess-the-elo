"""Save the quiz answers: JSON lines on disk, pushed to a private Hugging Face dataset if set.

Each app process writes its own file (``answers-<random id>.jsonl``), so restarts and several
replicas never write to the same file. With ``repo_id`` a ``CommitScheduler`` uploads the
folder every few minutes in a background thread; writes hold its lock so a half-written line
is never uploaded. Records carry no personal data: a random session id, the time, the quiz
game and the numbers.
"""

from __future__ import annotations

import json
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

from src import config


class AnswerStore:
    def __init__(
        self,
        folder: Path | None = None,
        repo_id: str | None = None,
        token: str | None = None,
        every_minutes: float = config.ANSWERS_PUSH_MINUTES,
    ) -> None:
        """Defaults: ``config.ANSWERS_DIR`` and ``config.ANSWERS_REPO``."""
        folder = folder or config.ANSWERS_DIR
        repo_id = repo_id or config.ANSWERS_REPO
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f"answers-{uuid.uuid4().hex[:12]}.jsonl"
        self.scheduler = None
        if repo_id:
            from huggingface_hub import CommitScheduler  # only needed when pushing

            self.scheduler = CommitScheduler(
                repo_id=repo_id,
                repo_type="dataset",
                folder_path=folder,
                path_in_repo="answers",
                private=True,
                token=token,
                every=every_minutes,
                allow_patterns="*.jsonl",
            )
        self.lock = self.scheduler.lock if self.scheduler else threading.Lock()

    def save(self, record: dict, session: str) -> None:
        line = {"time": datetime.now(UTC).isoformat(timespec="seconds"), "session": session,
                **record}
        with self.lock, self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(line) + "\n")


def read_answers(folder: Path | None = None) -> list[dict]:
    folder = folder or config.ANSWERS_DIR
    return [
        json.loads(line)
        for path in sorted(folder.glob("answers-*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
