"""Verify exhaustive stage transitions, legal domains, and resume behavior."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from modmagic import trace_codec as codec
from validation.exhaustive_trace_dither_snr import (
    ALL_PHASES, Cursor, ExhaustiveSearch, SearchSpace, Trial, initial_trial, modify,
    read_checkpoint, write_checkpoint,
)
from validation.compare_trace_transform_menus import CURRENT_TO_ALL


def small_fixture():
    state = Trial(np.zeros(3, np.int16), np.array([[0, 1]]), np.zeros(2, np.int32))
    space = SearchSpace(0, (0,), tuple(range(16)), range(-1, 3), range(4), range(3))
    return state, space


def error(state):
    first, second, third = map(int, state.pool)
    left, right = map(int, state.skips[0])
    code = int(state.codes[0])
    return (first-1-code)**2 + (second-2)**2 + third**2 + (left-2)**2 + (right-1)**2 + 10*(code-1)**2


def evaluate(trials):
    return [error(trial) for trial in trials]


class ExhaustiveTraceDitherTests(unittest.TestCase):
    def test_stages_revisit_byte_after_a_selector_edit(self):
        state, space = small_fixture()
        search = ExhaustiveSearch(state, error(state), Cursor(), space)
        visited = []

        def observe(current):
            if not visited or visited[-1] != current.cursor.stage + 1:
                visited.append(current.cursor.stage + 1)

        observe(search)
        search.run(evaluate, observe, batch_size=2)
        self.assertEqual(visited[:5], [1, 2, 3, 4, 1])
        self.assertEqual(search.cursor.certified, ALL_PHASES)
        self.assertTrue(all(search.cursor.accepted))
        self.assertEqual(search.error, 0)
        np.testing.assert_array_equal(search.state.pool, [2, 2, 0])
        np.testing.assert_array_equal(search.state.skips, [[2, 1]])
        np.testing.assert_array_equal(search.state.codes, [1, 0])
        for coordinate in range(3):
            for candidate in space.byte_values:
                self.assertGreaterEqual(error(modify(search.state, 1, coordinate, candidate)), search.error)

    def test_resume_retains_pending_best_and_matches_uninterrupted_search(self):
        state, space = small_fixture()
        initial = error(state)
        full = ExhaustiveSearch(state, initial, Cursor(), space)
        full.run(evaluate, lambda _: None, batch_size=2)
        partial = ExhaustiveSearch(state, initial, Cursor(), space)
        partial.run(evaluate, lambda _: None, batch_size=2, max_candidates=2)
        self.assertEqual(partial.cursor.best_edit, (0, 1))
        self.assertEqual(partial.cursor.offset, 3)
        self.assertEqual(partial.error, initial)

        with TemporaryDirectory() as folder:
            path = Path(folder) / 'checkpoint.npz'
            config = {'version': 1, 'seed': 12}
            while not partial.cursor.done:
                write_checkpoint(path, partial, config, initial)
                partial, recorded = read_checkpoint(path, config, space)
                self.assertEqual(recorded, initial)
                partial.run(evaluate, lambda _: None, batch_size=3, max_candidates=3)
            with self.assertRaisesRegex(ValueError, 'different song'):
                read_checkpoint(path, {'version': 1, 'seed': 13}, space)

        self.assertEqual(partial.error, full.error)
        self.assertEqual(partial.cursor, full.cursor)
        np.testing.assert_array_equal(partial.state.pool, full.state.pool)
        np.testing.assert_array_equal(partial.state.skips, full.state.skips)
        np.testing.assert_array_equal(partial.state.codes, full.state.codes)

    def test_real_domains_and_repeatable_random_book(self):
        modes = tuple(map(int, CURRENT_TO_ALL))
        trial = initial_trial(2600, 3, modes)
        same = initial_trial(2600, 3, modes)
        for name in ('pool', 'skips', 'codes'):
            np.testing.assert_array_equal(getattr(trial, name), getattr(same, name))
        self.assertEqual(len(trial.pool), 2048)
        self.assertEqual(len(codec.make_book(trial.pool.astype(np.int8).tobytes(), trial.skips, codec.TRANSFORMS)), 2160)
        space = SearchSpace(0, (1,), modes)
        self.assertEqual(len(space.domain(1)), 256)
        cursor = Cursor(stage=2)
        search = ExhaustiveSearch(trial, 1, cursor, space)
        choices, offset = search._next_batch(0, 2048)
        self.assertEqual(len(choices), 2040)
        self.assertEqual(offset, 2048)
        self.assertTrue(set(choices).isdisjoint(trial.skips[0]))
        cursor.stage = 3
        cursor.offset = (1 << 24) - 2
        choices, end = search._next_batch(1, 8)
        self.assertEqual(end, 1 << 24)
        self.assertEqual(choices, [space.value_at(3, (1 << 24) - 2), space.value_at(3, (1 << 24) - 1)])


if __name__ == '__main__':
    unittest.main()
