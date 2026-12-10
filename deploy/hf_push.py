"""Upload the served models to a Hugging Face model repo (models/ is not versioned).

Log in first with ``hf auth login`` (a token with write access), then:

    python deploy/hf_push.py --repo <user>/guess-the-elo-models

The deployed app downloads them from there when it starts (``MODELS_REPO``).
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402


def model_files() -> dict[str, Path]:
    """Repo path -> local file: the main and fallback models and their model card."""
    files = {
        f"{name}.pkl": config.MODELS_DIR / f"{name}.pkl"
        for name in (config.MAIN_MODEL, config.FALLBACK_MODEL)
    }
    files["README.md"] = ROOT / "deploy" / "models_card.md"
    return files


def push_models(repo: str, private: bool = False) -> None:
    api = HfApi()
    api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        for name, source in model_files().items():
            shutil.copy2(source, Path(folder) / name)
        api.upload_folder(repo_id=repo, repo_type="model", folder_path=folder,
                          commit_message="Upload the served models")
    print(f"Models: https://huggingface.co/{repo}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", required=True)
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()
    push_models(args.repo, args.private)


if __name__ == "__main__":
    main()
