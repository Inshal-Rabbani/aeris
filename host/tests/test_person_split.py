"""Regression tests for the participant holdout in aeris.train.split."""
import unittest

from aeris.config import CLASSES, STARTER_CLASSES
from aeris.train import split


class PersonSplitTests(unittest.TestCase):
    def setUp(self):
        ids = [CLASSES.index(label) for label in STARTER_CLASSES]
        self.pool = [("P01", i, label) for i, label in enumerate(ids)]
        self.held = [("P02", 100 + i, label) for i, label in enumerate(ids)]

    def check_partitions(self, pool):
        train, val, test = split(pool + self.held)
        self.assertEqual(test, self.held)
        self.assertTrue(val)
        self.assertFalse(set(test) & set(val))
        self.assertFalse(set(test) & set(train))
        self.assertFalse(set(train) & set(val))
        self.assertCountEqual(train + val, pool)
        self.assertEqual({x[2] for x in train}, {x[2] for x in self.pool})
        return val

    def test_no_sixth_file_uses_a_spare_training_take(self):
        spare = ("P01", 6, self.pool[0][2])
        val = self.check_partitions(self.pool + [spare])
        self.assertEqual(val, [spare])

    def test_existing_valid_sixth_file_split_is_preserved(self):
        spare = ("P01", 5, self.pool[2][2])
        self.assertEqual(self.check_partitions(self.pool + [spare]), [spare])

    def test_sparse_file_ids_cannot_empty_training(self):
        pool = [(p, 6 * i + 5, label) for p, i, label in self.pool]
        self.check_partitions(pool + [("P01", 35, pool[0][2])])

    def test_no_spare_take_fails_without_scoring_on_the_test_person(self):
        with self.assertRaisesRegex(SystemExit, "validation"):
            split(self.pool + self.held)

    def test_class_only_present_in_test_cannot_be_learned(self):
        with self.assertRaisesRegex(SystemExit, "training"):
            split(self.pool[1:] + self.held)
