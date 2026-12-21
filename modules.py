import numpy as np
from scipy.stats import norm

def brownian_paths(mu, sigma, M = 0, N = 0):
    """
    Simple brownian motion
    """
    rng = np.random.default_rng()
    dx_noise = rng.normal(mu, sigma, (M, N))
    x = np.cumsum(dx_noise, axis=1)
    return x, dx_noise

def ratchet_force(DU, L, alpha, x):
    """
    Return the force based on the position relative to the saw-tooth potential
    """
    x_period = x%L #calculate relative position
    peak = alpha*L

    force = np.where(
        x_period < peak,
        -DU / peak,
        DU / (L - peak),
    )
    return np.where(x_period == 0.0, 0.0, force)

def brownian_motor(zeta, kBT, M, dt, t_off, 
                    t_on, C, DU, F_ext, L, alpha):
    """
    Uses the Euler-Maruyama method to computationally integrate
    Langivin equation dx = (F_net/zeta)*dt 
    with F_net(x, t) = ratchet_force(x, t) + F_ext + delta_f
    delta_f represents the fluctuating force
    """
    
    N_off = round(t_off/dt)
    N_on = round(t_on/dt)
    S = C*(N_off + N_on)
    D = kBT / zeta

    x = np.zeros(M)
    x_paths = np.empty((M, S + 1))
    x_paths[:, 0] = x

    rng = np.random.default_rng()
    noise_std = np.sqrt(2 * D * dt)
    load_dx = -F_ext * dt / zeta  # F_ext is the magnitude of a leftward load

    k = 0
    for _ in range(C):
        # OFF: brownian() sums the increments, including the load drift.

        w, _ = brownian_paths(mu=load_dx, sigma=noise_std, M=M, N=N_off)
        x_paths[:, k + 1 : k + N_off + 1] = x[:, None] + w
        k += N_off
        x = x_paths[:, k].copy()

        # ON: reevaluate the force at the current positions each step.
        for _ in range(N_on):
            force = ratchet_force(DU, L, alpha, x)
            x += force * dt / zeta + load_dx
            x += rng.normal(0.0, noise_std, size=M)

            k += 1
            x_paths[:, k] = x

    return x_paths


def p_j_well(L, alpha, mu, sigma, j):
    """
    This function calculates the probability for a particle to be contained in
    a well j, using normal cdf
    """
    x_right_peak = j*L + alpha * L
    x_left_peak = j*L+ L*(alpha - 1)

    p_before_right_peak = norm.cdf(x_right_peak, loc=mu, scale=sigma)
    p_before_left_peak = norm.cdf(x_left_peak, loc=mu, scale=sigma)

    return p_before_right_peak - p_before_left_peak
