import random
import unittest

from training.segmentation.train import PAGES_PER_POOL, ShuffledPatches


class TestShuffledPatches(unittest.TestCase):
    def setUp(self) -> None:
        random.seed(1)
        # Pages with 20 to 59 patches
        self.patches = [(f"{p}.png", 0, x) for p in range(100) for x in range(20 + p % 40)]

    def test_each_patch_comes_at_most_once(self) -> None:
        sampler = ShuffledPatches(self.patches, batch_size=32, workers=6)
        batches = list(sampler)
        self.assertEqual(len(batches), len(sampler))
        self.assertEqual({len(batch) for batch in batches}, {32})
        indices = [index for batch in batches for index in batch]
        self.assertEqual(len(indices), len(set(indices)))
        self.assertGreater(len(indices), len(self.patches) - 32)

    def test_batches_are_mixed_and_differ_between_epochs(self) -> None:
        sampler = ShuffledPatches(self.patches, batch_size=32, workers=6)
        first, second = list(sampler), list(sampler)
        self.assertNotEqual(first, second)
        pages = [len({self.patches[index][0] for index in batch}) for batch in first]
        self.assertGreater(sum(pages) / len(pages), 5)

    def test_a_worker_prepares_few_pages_twice(self) -> None:
        sampler = ShuffledPatches(self.patches, batch_size=32, workers=6)
        loads = 0
        for worker in range(6):
            cached: list[str] = []
            for batch in list(sampler)[worker::6]:
                for page in (self.patches[index][0] for index in batch):
                    if page not in cached:
                        loads += 1
                        cached = [*cached, page][-PAGES_PER_POOL:]
        self.assertLess(loads, 6 * 100)
