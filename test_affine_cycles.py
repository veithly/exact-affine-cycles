from fractions import Fraction as F
from random import Random
import unittest

from affine_cycles import Inconsistent, Underdetermined, solve


def dense(maps, constraint):
    """Independent full Gauss-Jordan solver (small cases only)."""
    n = len(maps)
    rows = []
    for i, (a, b) in enumerate(maps):
        row = [F(0)] * (n + 1)
        row[i] -= a
        row[(i+1) % n] += 1
        row[n] = F(b)
        rows.append(row)
    if constraint is not None:
        w, t = constraint
        rows.append(list(map(F, w)) + [F(t)])
    rank = 0
    for i in range(n):
        pivot = next((j for j in range(rank, len(rows)) if rows[j][i]), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        rows[rank] = [x/rows[rank][i] for x in rows[rank]]
        for j, row in enumerate(rows):
            if j != rank and row[i]:
                rows[j] = [u - row[i]*v for u, v in zip(row, rows[rank])]
        rank += 1
    if any(not any(row[:-1]) and row[-1] for row in rows):
        raise Inconsistent
    if rank < n:
        raise Underdetermined
    return tuple(row[-1] for row in rows[:n])


class Tests(unittest.TestCase):
    def test_dense(self):
        rng = Random(6128)
        def r():
            return F(rng.randint(-4, 4), rng.randint(1, 4))
        for i in range(3000):
            n = rng.randint(1, 7)
            maps = [(r(), r()) for _ in range(n)]
            if i % 5 == 0:
                maps = [(F(1), r()) for _ in range(n)]
                if i % 10 == 0:
                    maps[-1] = (F(1), -sum(b for _, b in maps[:-1]))
            constraint = ([r() for _ in range(n)], r()) if i % 3 else None
            try:
                expected = dense(maps, constraint)
            except (Inconsistent, Underdetermined) as error:
                with self.assertRaises(type(error)):
                    solve(maps, constraint=constraint)
            else:
                self.assertEqual(solve(iter(maps), constraint=constraint), expected)

    def test_single(self):
        self.assertEqual(solve([(-2, 5)]), (F(5, 3),))
        with self.assertRaises(Underdetermined):
            solve([(1, 0)])
        with self.assertRaises(Inconsistent):
            solve([(1, 1)], constraint=([1], 0))

    def test_zero_slope(self):
        self.assertEqual(solve([(0, -7), (2, 3)]), (-11, -7))

    def test_constraints(self):
        maps = [(-1, 1), (-1, 1)]
        self.assertEqual(solve(maps, constraint=([1, -1], 1)), (1, 0))
        with self.assertRaises(Underdetermined):
            solve(maps, constraint=([1, 1], 1))
        with self.assertRaises(Inconsistent):
            solve(maps, constraint=([1, 1], 0))
        with self.assertRaises(Inconsistent):
            solve([(0, 1)], constraint=([1], 2))

    def test_large(self):
        maps = [(F(1, 2), 1)] * 1024
        self.assertEqual(solve(maps), (F(2),)*1024)
        maps = [(2**1000, 17), (-100, -5), (0, 3)]
        x = solve(maps)
        self.assertEqual(solve(maps[1:] + maps[:1]), x[1:] + x[:1])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            solve([])
        with self.assertRaises(ValueError):
            solve([(1, 1)], constraint=([1, 1], 0))
        for x in (True, 0.5, "4", None):
            with self.assertRaises(TypeError):
                solve([(1, x)])


if __name__ == "__main__":
    unittest.main()
