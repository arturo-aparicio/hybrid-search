"""Step 1: Fetch FastAPI English Markdown docs (tutorial + advanced) locally."""

import shutil
import subprocess
import tempfile
from pathlib import Path

import config

REPO_URL = "https://github.com/fastapi/fastapi.git"
SPARSE_PATHS = [
    "docs/en/docs/tutorial",
    "docs/en/docs/advanced",
]


def fetch_fastapi_docs(dest_dir: Path = config.DOCS_DIR) -> None:
    if dest_dir.exists() and any(dest_dir.rglob("*.md")):
        md_count = len(list(dest_dir.rglob("*.md")))
        print(f"Docs already present at {dest_dir} ({md_count} markdown files). Delete it to re-fetch.")
        return

    with tempfile.TemporaryDirectory() as tmp:
        clone_dir = Path(tmp) / "fastapi"
        print(f"Sparse-cloning FastAPI docs from {REPO_URL} ...")
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO_URL, str(clone_dir)],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(clone_dir), "sparse-checkout", "set", *SPARSE_PATHS],
            check=True,
        )

        src_root = clone_dir / "docs" / "en" / "docs"
        dest_dir.mkdir(parents=True, exist_ok=True)
        for rel in ("tutorial", "advanced"):
            src = src_root / rel
            dst = dest_dir / rel
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)

    md_files = sorted(dest_dir.rglob("*.md"))
    print(f"Saved {len(md_files)} markdown files into {dest_dir}")


if __name__ == "__main__":
    fetch_fastapi_docs()
