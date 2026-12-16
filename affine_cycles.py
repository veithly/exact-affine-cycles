"""Exact periodic trajectories of a sequence of scalar affine maps.

>>> solve([(2, 1), (-1, 4)])
(Fraction(1, 1), Fraction(3, 1))
>>> solve([(1, 5), (1, -5)], constraint=([1, 1], 0))
(Fraction(-5, 2), Fraction(5, 2))
"""

from fractions import Fraction
from typing import Iterable, Optional, Tuple, Union

Number = Union[int, Fraction]
Transition = Tuple[Number, Number]
Constraint = Tuple[Iterable[Number], Number]


class Inconsistent(ValueError):
    """There is no periodic trajectory satisfying the supplied equations."""


class Underdetermined(ValueError):
    """Every initial value gives a trajectory satisfying the equations."""


def _fraction(x: Number) -> Fraction:
    if isinstance(x, Fraction):
        return x
    if type(x) is int:
        return Fraction(x)
    raise TypeError("inputs must be integers or fractions, not approximations")


def solve(
    maps: Iterable[Transition], *, constraint: Optional[Constraint] = None
) -> Tuple[Fraction, ...]:
    """Solve x[(i+1) mod n] = a[i]*x[i] + b[i] for a nonempty sequence.

    If provided, constraint=(weights, target) adds the equation
    sum(weights[i] * x[i]) = target. Every input must be int (not bool)
    or fractions.Fraction. The return value starts at x[0], with the
    repeated endpoint omitted. A nonunique system raises Underdetermined;
    an impossible system raises Inconsistent. A malformed sequence or
    constraint length raises ValueError.
    """
    # Express each state as slope * x0 + offset.
    slope, offset = Fraction(1), Fraction(0)
    states = []
    for a, b in maps:
        a, b = _fraction(a), _fraction(b)
        states.append((slope, offset))
        slope, offset = a * slope, a * offset + b
    if not states:
        raise ValueError("empty sequence has no initial state")

    equations = [(1 - slope, offset)]
    if constraint is not None:
        weights, target = constraint
        weights = tuple(_fraction(w) for w in weights)
        if len(weights) != len(states):
            raise ValueError("expected one weight per state")
        lhs, rhs = Fraction(0), _fraction(target)
        for w, (p, q) in zip(weights, states):
            lhs += w * p
            rhs -= w * q
        equations.append((lhs, rhs))

    initial = None
    for left, right in equations:
        if not left:
            if right:
                raise Inconsistent("constant equation is false")
            continue
        value = right / left
        if initial is not None and initial != value:
            raise Inconsistent("closure conflicts with the constraint")
        initial = value
    if initial is None:
        raise Underdetermined("supply a nondegenerate linear constraint")
    return tuple(p * initial + q for p, q in states)
