# Working with results

This page covers the steps that every [notebook](./notebooks.md) repeats: choosing where the diffusive regime starts, reading numbers out of the results, and plotting credible intervals.

## Choosing `start_dt`

`kinisi` fits the Einstein relation,

$$
\langle \mathbf{r}^2(\Delta t) \rangle = 2dD^*\Delta t + c,
$$

where $d$ is the number of dimensions and $c$ is the intercept. This straight line only describes the data in the *diffusive regime*. At short time intervals, particles move ballistically or rattle in a cage, and the mean-squared displacement is not linear in $\Delta t$.

The `start_dt` argument of `diffusion()`, `jump_diffusion()` and `conductivity()` sets the first time interval used in the fit. To choose it:

1. Plot the mean-squared displacement against the time interval on log-log axes.
2. Find where the slope settles at 1, which is where $\langle \mathbf{r}^2 \rangle \propto \Delta t$. Before that, the slope is larger (ballistic motion) or smaller (caging).
3. Pick a `start_dt` at or after that point.

Too early a `start_dt` includes non-diffusive data and biases $D^*$. Too late a `start_dt` discards data and widens the uncertainty, but does not bias the result. If unsure, err on the later side.

As a check, `kinisi` compares its fitted gradient with an ordinary least-squares fit of the same data. It warns if the two disagree by more than the noise allows, which can mean that `start_dt` is too early. The statistic is available as `diff.diff.consistency_z`. Values well above 3 in magnitude are a problem.

## Reading the results

After a fit, `diff.D` (or `diff.D_J`, `diff.sigma` and `diff.intercept`) holds samples from the posterior distribution, not a single number. Summarise the samples with `scipp`:

```python
import numpy as np
import scipp as sc

sc.mean(diff.D)                        # posterior mean
sc.std(diff.D, ddof=1)                 # posterior standard deviation
np.percentile(diff.D.values, [2.5, 97.5])  # 95 % credible interval
```

In a notebook, displaying `diff.D` also shows the mean and standard deviation.

The notation used throughout this documentation is:

- $D^*$: the self-diffusion coefficient, from `DiffusionAnalyzer` (`diff.D`).
- $D_J$: the jump diffusion coefficient, from `JumpDiffusionAnalyzer` (`diff.D_J`).
- $\sigma$: the conductivity, from `ConductivityAnalyzer` (`diff.sigma`).
- $c$: the intercept of the straight line (`diff.intercept`). It absorbs the short-time, non-diffusive motion, and has the units of the mean-squared displacement.

## Choosing `system_particles`

The jump diffusion coefficient and the conductivity come from the displacement of all of the particles together, so one simulation gives only one sample at each time origin. 
The `system_particles` argument of `JumpDiffusionAnalyzer` and `ConductivityAnalyzer` splits the particles, in index order, into that many groups, and treats each group as a separate sample.

This improves the statistics, but it ignores correlations between particles in different groups, so the result can depend on the value chosen. 
We recommend that you:

- check that your result is stable when you change `system_particles`, for example by comparing a few values;
- choose a value that divides the number of particles evenly (otherwise `kinisi` discards the remainder and warns);
- report the value used alongside your result.

## Plotting credible intervals

`diff.distributions` is an array with one row per time interval and one column per posterior sample. Each column is the straight line, $2dD^*\Delta t + c$, for one sample of $D^*$ and $c$. Taking percentiles across the columns gives credible intervals for the fitted line:

```python
credible_intervals = [[16, 84], [2.5, 97.5], [0.15, 99.85]]  # 1σ, 2σ and 3σ
alpha = [0.6, 0.4, 0.2]

fig, ax = plt.subplots()
ax.plot(diff.dt.values, diff.msd.values, 'k-')
for i, ci in enumerate(credible_intervals):
    ax.fill_between(diff.dt.values,
                    *np.percentile(diff.distributions, ci, axis=1),
                    alpha=alpha[i], color='#0173B2', lw=0)
```

The shaded bands show the uncertainty in the fitted line, not in the data. For the uncertainty in the data, plot `np.sqrt(diff.msd.variances)` as error bars.

## Notebook set-up cells

Each notebook starts with two pieces of set-up that are not needed to use `kinisi`:

- **`duecredit`**: this records which papers the analysis relies on, so that the last cell can print the references to cite. Leave it out if you do not need the reference list.
- **Random seeds**: the sampling is stochastic. The notebooks call `np.random.seed(42)`, and pass `rng = np.random.RandomState(42)` as the `random_state` argument where a method accepts one, so the output is the same each time the documentation is built. See the [FAQ](./faq.md) for why your numbers may still differ slightly.
