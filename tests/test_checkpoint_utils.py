from pathlib import Path
import unittest

from omnivla_training.checkpoint_utils import checkpoint_step


class CheckpointUtilsTests(unittest.TestCase):
    def test_checkpoint_step_parses_suffix(self):
        self.assertEqual(checkpoint_step(Path("omnivla-original+my_dataset+b8+lr-2e-05--5000_chkpt")), 5000)

    def test_checkpoint_step_none_for_non_matching_name(self):
        self.assertIsNone(checkpoint_step(Path("omnivla-original+my_dataset+b8+lr-2e-05")))


if __name__ == "__main__":
    unittest.main()
