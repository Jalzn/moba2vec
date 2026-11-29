"""Block 0 smoke tests verifying package importability."""

import unittest

import moba2vec


class TestPackageSmoke(unittest.TestCase):
    def test_version_defined(self) -> None:
        self.assertIsInstance(moba2vec.__version__, str)
        self.assertTrue(len(moba2vec.__version__) > 0)


if __name__ == "__main__":
    unittest.main()
