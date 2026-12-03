"""Paper style goal mix: each sample gets one goal modality, as upstream frodobots and gnm loaders do."""

import random
from typing import Tuple

NO_TEXT = "No language instruction"
POSE_MODES = (4, 5, 7, 8)  # pose, pose and image, language, language and pose
IMAGE_ONLY = 6
IMAGE_ONLY_MAX_M = 20.0


def pick_modality(
    rng: random.Random, has_pose: bool, goal_dist_m: float
) -> Tuple[int, bool]:
    """Return (modality_id, uses_text); image only goals are kept within 20 m like upstream."""
    if not has_pose:
        modes = (IMAGE_ONLY, 7)
    elif goal_dist_m <= IMAGE_ONLY_MAX_M:
        modes = POSE_MODES + (IMAGE_ONLY,)
    else:
        modes = POSE_MODES
    mode = rng.choice(modes)
    return mode, mode in (7, 8)
