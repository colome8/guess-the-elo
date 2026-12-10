"""Publish the app to Hugging Face: the served models to a model repo, the app to a Space.

Log in first with ``hf auth login`` (a token with write access). Then:

    python deploy/hf_push.py models --repo <user>/guess-the-elo-models
    python deploy/hf_push.py space --repo <user>/guess-the-elo \\
        --models-repo <user>/guess-the-elo-models --answers-repo <user>/guess-the-elo-answers

The Space is built from the Dockerfile; it downloads the models from the model repo when it
starts. Quiz answers are pushed to the (private) answers dataset, which needs an ``HF_TOKEN``
secret with write access in the Space settings.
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

SPACE_FILES = ["Dockerfile", ".dockerignore", "requirements-app.txt", ".streamlit/config.toml"]
SPACE_GLOBS = ["src/**/*.py", "app/**/*.py", "app/assets/*.parquet"]


def stage(files: dict[str, Path], folder: Path) -> None:
    for name, source in files.items():
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def space_files() -> dict[str, Path]:
    files = {name: ROOT / name for name in SPACE_FILES}
    for pattern in SPACE_GLOBS:
        for path in sorted(ROOT.glob(pattern)):
            if "__pycache__" not in path.parts:
                files[path.relative_to(ROOT).as_posix()] = path
    files["README.md"] = ROOT / "deploy" / "space_card.md"
    return files


def push_models(api: HfApi, repo: str, private: bool) -> None:
    api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
    names = (config.MAIN_MODEL, config.FALLBACK_MODEL)
    files = {f"{name}.pkl": config.MODELS_DIR / f"{name}.pkl" for name in names}
    files["README.md"] = ROOT / "deploy" / "models_card.md"
    with tempfile.TemporaryDirectory() as folder:
        stage(files, Path(folder))
        api.upload_folder(repo_id=repo, repo_type="model", folder_path=folder,
                          commit_message="Upload the served models")
    print(f"Models: https://huggingface.co/{repo}")


def push_space(api: HfApi, repo: str, models_repo: str, answers_repo: str | None) -> None:
    api.create_repo(repo, repo_type="space", space_sdk="docker", exist_ok=True)
    api.add_space_variable(repo, "MODELS_REPO", models_repo)
    if answers_repo:
        api.add_space_variable(repo, "ANSWERS_REPO", answers_repo)
    with tempfile.TemporaryDirectory() as folder:
        stage(space_files(), Path(folder))
        api.upload_folder(repo_id=repo, repo_type="space", folder_path=folder,
                          delete_patterns=["src/**", "app/**"],  # drop files removed locally
                          commit_message="Deploy the app")
    print(f"Space: https://huggingface.co/spaces/{repo}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    models = commands.add_parser("models", help="upload the served models")
    models.add_argument("--repo", required=True)
    models.add_argument("--private", action="store_true")
    space = commands.add_parser("space", help="upload the app to a Docker Space")
    space.add_argument("--repo", required=True)
    space.add_argument("--models-repo", required=True)
    space.add_argument("--answers-repo", default=None)
    args = parser.parse_args()

    api = HfApi()
    if args.command == "models":
        push_models(api, args.repo, args.private)
    else:
        push_space(api, args.repo, args.models_repo, args.answers_repo)


if __name__ == "__main__":
    main()
