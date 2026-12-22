# Flashing Ratchet: A Brownian Motor Simulation

This project simulates how an asymmetric, periodically switched potential can turn thermal diffusion into directed motion. It is a computational extension of my undergraduate physics thesis, *Brownian Motors and Rectification of Thermal Fluctuations* (Sapienza University of Rome, 2021). The notebooks progress from free Brownian motion to a flashing ratchet operating against a constant load.
In the simulation, the flashing ratchet produces net forward motion even against an opposing load. I compare the simulated mean velocity with an analytical estimate based on how often particles diffuse past the nearer barrier.

## Physical model

The ratchet is a sawtooth potential of period $L$ and barrier height $\Delta U$. Each well minimum is at $jL$, and the peak immediately to its right is at $jL+\alpha L$. For the geometry used here, $0<\alpha<1/2$, so the right-hand peak is closer to the minimum than the left-hand peak.

1. **OFF for $t_{\rm off}$.** The sawtooth is absent. Particles diffuse and drift under the external load. Some diffuse far enough to pass the location of the closer peak before the next switch.
2. **ON for $t_{\rm on}$.** The sawtooth is restored. Its force drives particles toward the well minimum in their current basin, while thermal noise and the load continue to act. A particle just beyond the closer peak is driven toward the next well on the right.

![Flashing ratchet schematic. The ON potential is a tilted sawtooth, the OFF potential is a tilted line, and the Gaussian tail beyond the closer peak is shaded.](flashing-ratchet-potential.png)

*Schematic, not to scale. The colored tail marks particles that end the OFF phase beyond the closer peak at* $\alpha L$ *and are counted as forward captures in the closer-peak approximation. Positive* $F_{\rm ext}$ *denotes a leftward load. In this model all particles start at x = 0 and diffuse from there. Notice that the distribution isn't centered on x = 0 because of the deterministic drift caused by* $F_{\rm ext}$.

The asymmetry favors forward capture, even with a relatively small external load pointing left. Switching the potential supplies the energy for directed motion. With a static potential and zero load, the expected long-time current is zero. The implementation switches the potential instantaneously at phase boundaries. The thesis discusses a separate ramp time $t_{\rm pow}$ on printed p. 7.

## Numerical method
In the designed scenario, the particle obeys the inertial Langevin equation

$$m\ddot X(t) = -\zeta\dot X(t) + s(t)F_{\rm ratchet}(X(t)) - F_{\rm ext} + \delta F(t).$$

Here $m$ is the particle mass, $\zeta$ is the viscous drag coefficient, and $\delta F(t)$ is the zero-mean thermal force. The switch $s(t)$ is 1 during ON and 0 during OFF. In the code, positive $F_{\rm ext}$ denotes a leftward load. The inertial term $m\ddot X(t)$ gives the velocity a relaxation time $\tau_m=m/\zeta$.

The simulation uses the overdamped limit, where the velocity relaxation time $m/\zeta$ is short compared with the timescales of interest. In this limit we neglect the inertial term and describe the particle directly through its position.

We model the thermal force $\delta F(t)$ as zero-mean Gaussian white noise. At constant temperature $T$ and drag coefficient $\zeta$, the fluctuation–dissipation relation gives

$$
\langle \delta F(t)\thinspace \delta F(t')\rangle
= 2\zeta k_BT\thinspace \delta_{\rm D}(t-t'),
$$

where $\delta_{\rm D}$ is the Dirac delta. Integrating the force over a time interval of length $\Delta t$ gives a Gaussian impulse with mean zero and variance $2\zeta k_BT\thinspace \Delta t$. Impulses over disjoint intervals are independent. These are the increment statistics of a scaled Wiener process, so we write

$$
\delta F(t)\thinspace dt = \sqrt{2\zeta k_BT}\thinspace dW_t.
$$

Here $dW_t$ denotes the Wiener increment, with $W_{t+\Delta t}-W_t \sim \mathcal N(0,\Delta t)$. Dividing the thermal impulse by $\zeta$ converts it to a displacement in the overdamped equation. With $D=k_BT/\zeta$, the resulting stochastic differential equation is

$$
dX_t = \frac{s(t)F_{\rm ratchet}(X_t)-F_{\rm ext}}{\zeta}\thinspace dt
       + \sqrt{2D}\thinspace dW_t.
$$

Over one numerical step, the stochastic displacement therefore has standard deviation $\sqrt{2D\thinspace \Delta t}$, which is the scale used for the Gaussian draws in the simulation.

During ON, the code advances the position using **Euler–Maruyama**:

$$
X_{n+1}=X_n+\frac{F_{\rm ratchet}(X_n)-F_{\rm ext}}{\zeta}\Delta t
+\sqrt{2D\Delta t}\thinspace Z_n,
\qquad Z_n\sim\mathcal N(0,1).
$$

The force is evaluated at the start of the step, and each particle receives an independent Gaussian kick. During OFF, the drift and diffusion coefficients are constant, so the Gaussian increments are exact at the sampled times. NumPy generates them in batches and accumulates them with `cumsum`. The code vectorizes across particles and steps sequentially through ON. It uses `x % L` only to evaluate the periodic force, while storing positions on the full line so their displacement across wells is preserved.

## Files and setup

| File | What it does |
| --- | --- |
| [`modules.py`](src/modules.py) | `brownian_paths()` returns cumulative displacements and individual increments. `ratchet_force()` evaluates the two slopes of the sawtooth. `brownian_motor()` alternates OFF and ON and returns the particle trajectories, including the initial positions. `p_j_well` calculates the probability for a particle to be contained in a well j, using normal CDF function. |
| [`brownian_motion.ipynb`](src/brownian_motion.ipynb) | Simulates free diffusion, compares mean-squared displacement with $2Dt$, and plots displacement histograms for the first step and the final time. |
| [`flashing_ratchet.ipynb`](src/flashing_ratchet.ipynb) | Plots trajectories and estimates mean velocity and its Monte Carlo standard error. It includes a loaded run, an always-ON control, and an exploratory load example based on the thesis's stopping-force estimate. |

Keep `modules.py` beside the notebooks. From that folder, create a Python environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy matplotlib scipy ipykernel
```

NumPy supplies the random draws and array operations. Matplotlib produces the plots. SciPy provides `scipy.stats.norm.sf` for the Gaussian upper tail. IPyKernel lets a notebook use the environment. `math` is part of Python, and `modules.py` is local to the project.

In VS Code, select `.venv/bin/python` as the notebook kernel. For a browser-based notebook, install JupyterLab with `python -m pip install jupyterlab` and run `jupyter lab`. Start with `brownian_motion.ipynb` and then open the ratchet notebook.

## Baseline parameters and their physical meaning

The main loaded run uses simulation units. A physical conversion to SI would require a choice of unit scales.

| Parameter | Value | Role in the loaded run |
| --- | ---: | --- |
| `L`, `alpha` | `10`, `0.05` | The two legs are 0.5 and 9.5 units long. This places the forward peak much closer to the starting well and makes the force on the short leg much steeper. |
| `kBT`, `zeta` | `0.5`, `1` | Thermal energy and viscous friction set $D=0.5$. With temperature fixed, changing friction changes both the deterministic mobility and the diffusion coefficient. |
| `DU` | `80` | A deliberately deep-well baseline, with $\Delta U/k_BT=160$ before the load tilts the potential. The ratio controls how strongly thermal motion is confined during ON. |
| `F_ext` | `0.5` | A leftward load that shifts the OFF Gaussian by $-0.5$ per phase. Restoring drift still points into each well on both legs during ON. |
| `t_off` | `1` | Gives a diffusion standard deviation of $\sqrt{2Dt_{\rm off}}=1$. This is enough to give appreciable probability beyond the nearby peak at 0.5, even against the load. The distant peak at $-9.5$ is rarely reached. |
| `t_on` | `1.5` | Slightly exceeds the deterministic traversal time of the long leg for the chosen barrier and load. |
| `dt`, `M`, `C` | `0.0001`, `1000`, `5` | Integration time step, particle count, and number of cycles. These control resolution, sampling precision, and observation time. |

**Choose the barrier first, then set the ON duration.** The thesis's ideal capture model assumes $\Delta U\gg k_BT$. For the baseline, $\Delta U=80$ puts the run in that deep-well regime. Given the barrier, define $\ell=(1-\alpha)L$ as the long leg. With the notebook's load convention, thesis Eq. (2.9) gives the deterministic reference time

$$
t^*=\frac{\zeta\ell^2}{\Delta U-F_{\rm ext}\ell}
   =\frac{90.25}{80-4.75}\approx1.20.
$$

This expression assumes the denominator is positive, so the load leaves a restoring force on the long leg. The choice $t_{\rm on}=1.5$ gives a small margin above $t^*$. In the stochastic simulation, individual capture times vary. The short leg controls a different question: whether `dt` resolves the motion as we set $\alpha$ to smaller values. For instance, if we set $\alpha = 0.01$ we would get a shortest full-leg traversal time 
$$t_{\rm short}=\frac{\zeta(0.1)}{800.5}\approx1.25\times10^{-4}$$
Using `dt` $= 0.0001$ means that one Euler–Maruyama drift step can cover about 80% of the short leg. Even in the perfectly overdamped limit, that step can be too coarse to estimate capture probabilities reliably.

## Comparing simulated and theoretical velocity


In the ideal-capture model, each particle starts the OFF phase at a well minimum and settles into a well during ON. If it settles in well $j$ relative to its starting well, its net displacement is $jL$. The expected displacement per cycle and the corresponding mean velocity are

$$
\mathbb{E}[\Delta X] = \sum_{j=-\infty}^{\infty} jL\thinspace p_j,
\qquad
v_{\rm ideal} = \frac{\mathbb{E}[\Delta X]}{t_{\rm on}+t_{\rm off}},
$$

where $p_j$ is the probability that the OFF-phase displacement $Y$ lies between the two peaks bounding well $j$. The function `p_j_well()` calculates this probability by subtracting the Gaussian CDF at the left peak from the CDF at the right peak. The Gaussian has mean $-F_{\rm ext}t_{\rm off}/\zeta$ and standard deviation $\sqrt{2Dt_{\rm off}}$.

For the loaded baseline, about 84.1% of particles end the OFF phase in the starting well's capture interval, and about 15.9% end in the first forward well's interval. The notebook shows that the probability of reaching **any forward well**, $P(Y>\alpha L)$, is approximately equal to the probability of reaching the **first forward well**, $p_1=P(\alpha L<Y<\alpha L+L)$. Backward and multiwell jumps are negligible for these parameters, so the weighted sum reduces to the closer-peak approximation

$$v_{\rm ideal}\approx\frac{L\thinspace P(Y>\alpha L)}{t_{\rm on}+t_{\rm off}}\approx 0.635.$$ 

The simulated velocity is each particle's net displacement divided by the full elapsed time and then averaged across particles. The reported Monte Carlo standard error is the sample standard deviation of those velocities divided by $\sqrt{M}$. It measures sampling variation. Finite ON settling, thermal noise during ON, and time discretization can also affect the comparison.

The **always-ON control** tests for spurious drift with the load removed. A shift in the mean position while particles settle within a well can coexist with zero sustained velocity. The **stopping-force example** evaluates one load suggested by the thesis's estimate. A numerical stall measurement would require finding the zero crossing of mean velocity as the load varies.

The simulator stores every position in a float64 array of shape `(M, S + 1)`, where `S` is the number of time steps. The loaded baseline allocates about 1 GB for this array alone. For a quick test, reduce `M` or `C`. Time-step studies at large particle counts would benefit from saving fewer snapshots.

## Reference

Matteo Loddo, *Brownian Motors and Rectification of Thermal Fluctuations*, Sapienza University of Rome, 2021.

Desmond J. Higham, *An Algorithmic Introduction to Numerical Simulation of Stochastic Differential Equations, SIAM Review*, 43(3), 525–546 (2001). [doi:10.1137/S0036144500378302](https://doi.org/10.1137/S0036144500378302).
