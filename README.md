# exact-affine-cycles

Find a repeating orbit of a finite sequence of scalar affine maps without a convergence tolerance. The maps can expand, reverse sign or reset the state. A linear observation can pick one trajectory from an otherwise undetermined family.

Python 3.9+, standard library only. Copy `affine_cycles.py` into your project.

## Example

The first phase maps a state to twice itself plus one. The second subtracts the new state from four. The cycle returns to its starting point:

```pycon
>>> from affine_cycles import solve
>>> solve([(2, 1), (-1, 4)])
(Fraction(1, 1), Fraction(3, 1))

```

Adding five and then subtracting five returns *every* initial state. A zero-sum observation fixes the solution:

```pycon
>>> solve([(1, 5), (1, -5)], constraint=([1, 1], 0))
(Fraction(-5, 2), Fraction(5, 2))

```

## Contract

Pass a nonempty iterable of pairs `(a, b)`. The equation at index i is
`x[(i+1) % n] = a[i] * x[i] + b[i]`. An optional pair `constraint=(weights, target)` imposes `sum(w[i] * x[i]) == target`. Use integers or `fractions.Fraction`; floating-point values and booleans are rejected. The returned tuple contains the n exact states, starting with the input to the first map.

* `Inconsistent`: no solution.
* `Underdetermined`: infinitely many solutions. A constraint can help if its weighted slope is nonzero.
* Other `ValueError` or `TypeError`: malformed inputs.

## Algorithm and testing

Represent each state as an affine function of the initial value. Closure and the optional observation become two scalar equations in that one unknown. Only nonzero coefficients are divided. The solver uses O(n) rational operations and stores O(n) rational numbers. Numerators and denominators can grow with the number and size of transitions; this is not a linear *bit* complexity bound.

```sh
python -B -m unittest -v
python -B -m doctest README.md affine_cycles.py
```

Six test groups include 3,000 seeded comparisons with independent dense Gaussian elimination.

MIT license. See LICENSE.
