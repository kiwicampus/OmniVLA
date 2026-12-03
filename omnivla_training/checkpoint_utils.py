"""Shared conventions for the `<run_dir>--<step>_chkpt` checkpoint layout.

`vla-scripts/train_omnivla.py` writes one directory per save, named
`<run_dir>--<step>_chkpt`, as a sibling of `run_dir` rather than a child of
it. This module is the single place that knows that naming convention.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

CHECKPOINT_STEP_PATTERN = re.compile(r"--(\d+)_chkpt$")

# Written last by `save_training_checkpoint`, once every artifact in a
# checkpoint directory has landed. Its absence means the checkpoint is
# either still being written or predates checkpoint resume.
CHECKPOINT_COMPLETE_FILE = "_CHECKPOINT_COMPLETE"


def checkpoint_step(checkpoint_dir: Path) -> Optional[int]:
    """Parse the step number out of a `<run_dir>--<step>_chkpt` directory name."""
    match = CHECKPOINT_STEP_PATTERN.search(checkpoint_dir.name)
    return int(match.group(1)) if match else None


def is_checkpoint_complete(checkpoint_dir: Path) -> bool:
    return (checkpoint_dir / CHECKPOINT_COMPLETE_FILE).exists()
