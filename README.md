# math-for-ml

Small, reproducible notebooks where I rebuild the calculus behind machine learning
from scratch and check every claim with numbers.

## Contents

| Notebook | Question | Main result |
|---|---|---|
| [01-derivatives-and-numerical-gradient](01-derivatives-and-numerical-gradient.ipynb) | Can a centered finite difference verify an analytical gradient, and how does the step `eps` affect it? | On 20 random points (seed 42), analytical and numerical gradients of `q(x, y) = 3x² − 2xy + y²` differ by at most **2.7e-10**. For `exp(x)` at `x = 1`, the error falls as `eps²` (4.5e-3 at `eps = 1e-1`, 4.5e-7 at `1e-3`), is about 6e-11 for `eps` between 1e-7 and 1e-5, then rises again (6.6e-9 at `1e-9`) because of floating-point cancellation. |
| [02-gradient-descent](02-gradient-descent.ipynb) | How does the learning rate decide whether gradient descent converges? | On `g(x, y) = (x−2)² + 2(y+1)²` the stability limit is `2/L = 0.5`, where `L = 4` is the largest curvature. A sweep of 120 rates in [0.01, 1.2] confirms it: 49 converge, `lr = 0.49` needs 525 steps, and `lr ≥ 0.50` never converges within 2,000 steps. |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Each notebook runs top to bottom with *Restart Kernel and Run All*.
Random experiments use a fixed seed.

## What a passing check does and does not show

A gradient check that passes is evidence at the points tested, not a proof.
For example, a wrong formula can still pass if it agrees with the right one at
exactly the test points, and the minimum of a function (gradient `0`) tests no
coefficient at all. That is why notebook 01 uses many random points instead of
a few hand-picked ones.

## What I got wrong at first
- **Learning rate and convergence:** I initially thought that `lr = 1` would make Gradient Descent diverge because it reached the upper learning-rate limit. However, its error multiplier is `-1`, meaning the error changes sign but keeps the same magnitude. The algorithm keeps oscillating instead of converging or diverging. With `lr = 1.1`, the multiplier becomes `-1.2`, so the error grows by 20% at every step and the algorithm diverges. I also initially focused on the `x` direction in the two-variable function, but the `y` direction has greater curvature and sets the stricter learning-rate limit of `0.5`.

- **Choosing epsilon for numerical differentiation:** I initially thought that a smaller `eps` would always produce a more accurate derivative. I also thought the numerator `exp(1 + eps) - exp(1 - eps)` simply approaches zero. I later learned that subtracting two very similar floating-point numbers can cause a loss of significant digits. Since the result is then divided by `2 * eps`, rounding errors become more noticeable when `eps` is too small. Therefore, we need to balance truncation error and rounding error instead of always reducing `eps`.

- **Interpreting assertion test results:** I initially thought that passing `assert_allclose()` meant the analytical gradient was probably correct. However, it only confirms that the analytical and numerical results are close at the tested points. Some points, such as `(0, 0)`, are not very useful for checking the gradient formula because both gradient components are zero there. An incorrect formula can also pass if its additional error term becomes zero at all selected test points. Testing more varied points and reporting the maximum absolute error makes the check more reliable, but it still does not prove the formula mathematically.

## Notes

I use AI tools to ask questions and to review my code. I ran the experiments,
and I can explain the results here.
