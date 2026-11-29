"""Zip the repository so it can be uploaded to Kaggle or Colab.

    python scripts/pack_for_gpu.py

Writes qanoonarena_<GROUP>.zip next to the repository folder. Run-time output
(results/, traces/, adapters/, __pycache__, .venv) is left out so the archive stays a
few megabytes; harness/ is included unchanged, which is what the run manifest hashes.

Upload the zip once:
  * Kaggle  -> Datasets > New Dataset > upload the zip (it appears under /kaggle/input/)
  * Colab   -> Google Drive, or the file-upload cell in the notebook
"""
from __future__ import annotations

import os
import zipfile
from pathlib import Path

GROUP = "G08"
ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".ipynb_checkpoints",
             "results", "traces", "adapters", "outputs", "submission", "wandb"}
SKIP_SUFFIX = {".pyc", ".pyo", ".zip", ".gz", ".png", ".pdf"}


def main() -> None:
    out = ROOT.parent / f"qanoonarena_{GROUP}.zip"
    n, total = 0, 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for dirpath, dirnames, filenames in os.walk(ROOT):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for name in filenames:
                fp = Path(dirpath) / name
                if fp.suffix.lower() in SKIP_SUFFIX and fp.name != "sft_loss.png":
                    continue
                rel = fp.relative_to(ROOT.parent)
                z.write(fp, rel.as_posix())
                n += 1
                total += fp.stat().st_size
    print(f"wrote {out}")
    print(f"{n} files, {total / 1e6:.1f} MB uncompressed, {out.stat().st_size / 1e6:.1f} MB zipped")
    print("\nThe archive unpacks to a folder named 'qanoonarena-starter'.")


if __name__ == "__main__":
    main()
