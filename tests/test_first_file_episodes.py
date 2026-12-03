import unittest

from omnivla_training.episode_manifest import first_file_episodes


class FirstFileEpisodesTests(unittest.TestCase):
    def test_keeps_only_episodes_fully_inside_file_zero(self):
        rows = [
            {"episode_index": 0, "data/file_index": 0, "videos/main/file_index": 0},
            {"episode_index": 1, "data/file_index": 0, "videos/main/file_index": 1},
            {"episode_index": 2, "data/chunk_index": 1, "data/file_index": 0},
            {"episode_index": 3, "data/file_index": 0, "videos/main/chunk_index": 0},
        ]
        self.assertEqual(first_file_episodes(rows), [0, 3])


if __name__ == "__main__":
    unittest.main()
