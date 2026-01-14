"""
Adjoint Methods for Stochastic Differential Equations

Supporting code for: "Differentiating through Stochastic Differential Equations: A Primer"
by R. Leburu, L. Nurbekyan, and L. Ruthotto

This module provides minimal implementations for computing gradients through SDEs using
the discretize-optimize approach. It supports both Ito and Stratonovich interpretations.

Notation follows the paper:
    Ito:         dX(s) = f(s,X(s)) ds + g(s,X(s)) dW(s)
    Stratonovich: dX(s) = f(s,X(s)) ds + g(s,X(s)) o dW(s)

Key Classes:
    CEV: Constant Elasticity of Variance model (includes Black-Scholes when beta=1)
    EulerMaruyama: Ito discretization scheme
    HeunMethod: Stratonovich predictor-corrector scheme

References:
    [1] Paper Section 2.1: Discrete adjoint for Ito SDEs (Euler-Maruyama)
    [2] Paper Section 3.3: Discretized adjoint for Stratonovich SDEs (Heun, optimize-discretize)
    [3] Paper Section 4.3: Ito-Stratonovich drift correction
"""

import torch
import numpy as np
from typing import Optional, Callable, Literal

# =============================================================================
# SECTION 1: CEV MODEL
# =============================================================================

class CEV:
    """Constant Elasticity of Variance (CEV) stochastic differential equation.

    SDE: dS(t) = r S(t) dt + sigma S(t)^beta dW(t)

    When beta = 1, this reduces to the Black-Scholes model (geometric Brownian motion).
    When beta != 1, the diffusion Jacobian dg/dS = beta * sigma * S^(beta-1) is state-dependent,
    which demonstrates the importance of proper adjoint discretization (Paper Section 3.1).

    Parameters:
        r: Risk-free rate (drift coefficient)
        sigma: Volatility coefficient
        beta: Elasticity parameter (beta=1 gives Black-Scholes)
        T: Terminal time
        sde_interpretation: 'ito' or 'stratonovich' (how drift f is specified)

    Paper Reference: Section 2.3 (CEV model), Section 3.1 (naive vs discrete adjoint)
    """

    def __init__(
        self,
        r: float = 0.05,
        sigma: float = 0.2,
        beta: float = 1.0,
        T: float = 1.0,
        sde_interpretation: Literal['ito', 'stratonovich'] = 'ito'
    ):
        self.r = r
        self.sigma = sigma
        self.beta = beta
        self.T = T
        self.sde_interpretation = sde_interpretation
        self.dim = 1
        self.noise_dim = 1

    def f(self, t: float, x: torch.Tensor) -> torch.Tensor:
        """Drift coefficient: f(t, x) = r * x

        Paper notation: f(s, X(s)) in Eq. (2.1)
        """
        return self.r * x

    def g(self, t: float, x: torch.Tensor) -> torch.Tensor:
        """Diffusion coefficient: g(t, x) = sigma * x^beta

        Returns shape (..., dim, noise_dim) = (..., 1, 1)

        Paper notation: g(s, X(s)) in Eq. (2.1)
        """
        # Compute sigma * x^beta with numerical stability
        result = self.sigma * torch.pow(x.abs() + 1e-12, self.beta)
        return result.unsqueeze(-1)  # Add noise_dim

    def gvjp(self, t: float, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Vector-Jacobian product: v^T * (dg/dx)

        For Stratonovich correction: computes sum_j v[j] * dg[j]/dx

        Paper Reference: Used in Ito-Stratonovich correction (Section 4.3)
        """
        x_orig_requires_grad = x.requires_grad
        if not x_orig_requires_grad:
            x_grad = x.detach().requires_grad_(True)
        else:
            x_grad = x

        g_val = self.g(t, x_grad)

        if not g_val.requires_grad:
            return torch.zeros_like(x)

        vjp = torch.autograd.grad(g_val, x_grad, grad_outputs=v,
                                    create_graph=True, retain_graph=True,
                                    allow_unused=True)[0]

        if vjp is None:
            vjp = torch.zeros_like(x)

        # Maintain gradient connection
        if x_orig_requires_grad:
            vjp = vjp + 0 * x

        return vjp

    def drift(self, t: float, x: torch.Tensor,
              solver_interpretation: Literal['ito', 'stratonovich']) -> torch.Tensor:
        """Return drift adjusted for solver interpretation.

        Automatically applies Ito-Stratonovich correction when SDE specification
        and solver interpretation differ.

        Correction formula (Paper Eq. 4.1):
            f_Stratonovich = f_Ito - (1/2) * g * dg/dx
            f_Ito = f_Stratonovich + (1/2) * g * dg/dx
        """
        f_base = self.f(t, x)

        if self.sde_interpretation == solver_interpretation:
            return f_base

        # Compute correction: (1/2) * g * dg/dx
        correction = stratonovich_drift_correction(self, t, x)

        if self.sde_interpretation == 'ito' and solver_interpretation == 'stratonovich':
            return f_base - correction
        else:
            return f_base + correction

    def sample_brownian(self, t: torch.Tensor, n_paths: int,
                        seed: Optional[int] = None) -> torch.Tensor:
        """Sample Brownian motion increments.

        Returns: dW of shape (n_paths, n_steps, noise_dim) where dW ~ N(0, dt)
        """
        if seed is not None:
            torch.manual_seed(seed)

        n_steps = len(t) - 1
        dt = torch.diff(t)
        dW = torch.randn(n_paths, n_steps, self.noise_dim, dtype=t.dtype, device=t.device)
        dW *= torch.sqrt(dt).unsqueeze(-1).unsqueeze(0)
        return dW


# =============================================================================
# SECTION 2: BLACK-SCHOLES ANALYTICAL GREEKS
# =============================================================================

def black_scholes_delta(S0: float, K: float, T: float, r: float, sigma: float) -> float:
    """Analytical Black-Scholes Delta for a European call option.

    Delta = N(d1) where:
        d1 = (ln(S0/K) + (r + sigma^2/2)*T) / (sigma * sqrt(T))

    Paper Reference: Table 1 (Greeks), Figure 1 (convergence to analytical Delta)
    """
    sqrt_T = np.sqrt(T)
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
    from scipy.stats import norm
    return float(norm.cdf(d1))


# =============================================================================
# SECTION 3: EULER-MARUYAMA INTEGRATOR (ITO)
# =============================================================================

class EulerMaruyama:
    """Euler-Maruyama integrator for Ito SDEs.

    Discretization (Paper Eq. 2.2):
        X_{n+1} = X_n + dt * f(t_n, X_n) + g(t_n, X_n) * dW_n

    Discrete Adjoint (Paper Summary Box, Section 2.1):
        p_n = [I + dt * (df/dx)^T + dW_n^T * (dg/dx)^T] * p_{n+1}

    Key insight: The discrete adjoint uses LEFT-POINT evaluation (at t_n, X_n),
    which is consistent with Ito calculus.
    """

    def __init__(self, sde: CEV):
        self.sde = sde

    def forward(self, x0: torch.Tensor, t: torch.Tensor,
                dW: torch.Tensor) -> torch.Tensor:
        """Forward Euler-Maruyama integration.

        Args:
            x0: Initial condition, shape (n_paths, dim)
            t: Time grid, shape (n_steps + 1,)
            dW: Brownian increments, shape (n_paths, n_steps, noise_dim)

        Returns:
            X: Solution path, shape (n_paths, n_steps + 1, dim)
        """
        n_steps = len(t) - 1
        n_paths, dim = x0.shape
        dt = torch.diff(t)

        # Pre-allocate output tensor for memory efficiency
        X = torch.zeros(n_paths, n_steps + 1, dim, dtype=x0.dtype, device=x0.device)
        X[:, 0, :] = x0
        X_n = x0

        for n in range(n_steps):
            f_n = self.sde.drift(t[n], X_n, solver_interpretation='ito')
            g_n = self.sde.g(t[n], X_n)
            dW_n = dW[:, n, :]

            # X_{n+1} = X_n + dt * f_n + g_n @ dW_n
            diffusion = torch.matmul(g_n, dW_n.unsqueeze(-1)).squeeze(-1)
            X_n = X_n + dt[n] * f_n + diffusion
            X[:, n + 1, :] = X_n

        return X

    def compute_discrete_adjoint(self, X: torch.Tensor, t: torch.Tensor,
                                  p_N: torch.Tensor, dW: torch.Tensor,
                                  L: Optional[Callable] = None) -> torch.Tensor:
        """Compute discrete adjoint using LEFT-POINT evaluation (correct for Ito).

        Paper Reference: Summary Box in Section 2.1

        Adjoint recursion:
            p_n = [I + dt*(df/dx)^T + dW_n^T*(dg/dx)^T] * p_{n+1}

        Args:
            X: Forward path, shape (n_paths, n_steps+1, dim)
            t: Time grid
            p_N: Terminal adjoint (dPhi/dX_N), shape (n_paths, dim)
            dW: Brownian increments
            L: Optional running cost

        Returns:
            rho: Adjoint path, shape (n_paths, n_steps+1, dim)
                 rho[:, 0, :] gives the gradient wrt initial condition
        """
        n_steps = len(t) - 1
        rho = torch.zeros_like(X)
        rho[:, -1, :] = p_N
        dt = torch.diff(t)

        for n in range(n_steps - 1, -1, -1):
            X_n = X[:, n, :].requires_grad_(True)
            rho_next = rho[:, n+1, :]
            dW_n = dW[:, n, :]

            f_n = self.sde.drift(t[n], X_n, solver_interpretation='ito')
            g_n = self.sde.g(t[n], X_n)

            vjp_f = self._vjp(f_n, X_n, rho_next)
            vjp_g = self._vjp_diffusion(g_n, X_n, rho_next, dW_n)

            rho[:, n, :] = rho_next + dt[n] * vjp_f + vjp_g

            if L is not None:
                L_n = L(t[n], X_n)
                grad_L = torch.autograd.grad(L_n.sum(), X_n, retain_graph=True)[0]
                rho[:, n, :] += dt[n] * grad_L

        return rho

    def compute_naive_adjoint(self, X: torch.Tensor, t: torch.Tensor,
                               p_N: torch.Tensor, dW: torch.Tensor,
                               L: Optional[Callable] = None) -> torch.Tensor:
        """Compute naive adjoint using RIGHT-POINT evaluation (INCORRECT for Ito).

        Paper Reference: Section 3.1 (A Naive Attempt at Optimize-Discretize)

        This method evaluates Jacobians at (t_{n+1}, X_{n+1}) instead of (t_n, X_n),
        which introduces bias for SDEs with state-dependent diffusion (beta != 1).

        For Black-Scholes (beta=1), dg/dx = sigma (constant), so naive = discrete.
        For CEV (beta != 1), dg/dx is state-dependent, so naive != discrete.
        """
        n_steps = len(t) - 1
        rho = torch.zeros_like(X)
        rho[:, -1, :] = p_N
        dt = torch.diff(t)

        for n in range(n_steps - 1, -1, -1):
            X_np1 = X[:, n+1, :].requires_grad_(True)
            rho_next = rho[:, n+1, :]
            dW_n = dW[:, n, :]

            # RIGHT-POINT evaluation (at n+1 instead of n)
            f_np1 = self.sde.drift(t[n+1], X_np1, solver_interpretation='ito')
            g_np1 = self.sde.g(t[n+1], X_np1)

            vjp_f = self._vjp(f_np1, X_np1, rho_next)
            vjp_g = self._vjp_diffusion(g_np1, X_np1, rho_next, dW_n)

            rho[:, n, :] = rho_next + dt[n] * vjp_f + vjp_g

        return rho

    def _vjp(self, y: torch.Tensor, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Compute vector-Jacobian product: (dy/dx)^T @ v"""
        return torch.autograd.grad(y, x, grad_outputs=v,
                                    retain_graph=True, create_graph=False)[0]

    def _vjp_diffusion(self, g: torch.Tensor, x: torch.Tensor,
                       v: torch.Tensor, dW_n: torch.Tensor) -> torch.Tensor:
        """Compute dW-weighted VJP: sum_j dW_n[j] * (dg[:, j]/dx)^T @ v"""
        return dW_n.squeeze(-1).unsqueeze(-1) * self._vjp(g[..., 0], x, v)


# =============================================================================
# SECTION 4: HEUN METHOD (STRATONOVICH)
# =============================================================================

class HeunMethod:
    """Heun's method for Stratonovich SDEs.

    Predictor-corrector scheme (Paper Section 2.3):
        Predictor: X_tilde = X_n + dt * f_n + g_n * dW_n
        Corrector: X_{n+1} = X_n + (dt/2) * (f_n + f_tilde) + (1/2) * (g_n + g_tilde) * dW_n

    This is a trapezoidal scheme that converges to the Stratonovich SDE.

    Paper Reference: Summary Box in Section 2.3
    """

    def __init__(self, sde: CEV):
        self.sde = sde

    def forward(self, x0: torch.Tensor, t: torch.Tensor,
                dW: torch.Tensor) -> torch.Tensor:
        """Forward Heun integration (Stratonovich).

        Args:
            x0: Initial condition, shape (n_paths, dim)
            t: Time grid, shape (n_steps + 1,)
            dW: Brownian increments, shape (n_paths, n_steps, noise_dim)

        Returns:
            X: Solution path, shape (n_paths, n_steps + 1, dim)
        """
        n_steps = len(t) - 1
        n_paths, dim = x0.shape
        dt = torch.diff(t)

        # Pre-allocate output tensor for memory efficiency
        X = torch.zeros(n_paths, n_steps + 1, dim, dtype=x0.dtype, device=x0.device)
        X[:, 0, :] = x0
        X_n = x0

        for n in range(n_steps):
            f_n = self.sde.drift(t[n], X_n, solver_interpretation='stratonovich')
            g_n = self.sde.g(t[n], X_n)
            dW_n = dW[:, n, :]

            # Predictor step
            diff_pred = torch.matmul(g_n, dW_n.unsqueeze(-1)).squeeze(-1)
            X_pred = X_n + dt[n] * f_n + diff_pred

            # Corrector step
            f_pred = self.sde.drift(t[n+1], X_pred, solver_interpretation='stratonovich')
            g_pred = self.sde.g(t[n+1], X_pred)

            drift_update = 0.5 * dt[n] * (f_n + f_pred)
            diff_update = 0.5 * torch.matmul(g_n + g_pred, dW_n.unsqueeze(-1)).squeeze(-1)

            X_n = X_n + drift_update + diff_update
            X[:, n + 1, :] = X_n

        return X

    def compute_discretized_adjoint(self, X: torch.Tensor, t: torch.Tensor,
                                      p_N: torch.Tensor, dW: torch.Tensor,
                                      L: Optional[Callable] = None) -> torch.Tensor:
        """Compute discretized adjoint using Heun's method (optimize-discretize).

        This applies Heun's predictor-corrector discretization to the continuous
        adjoint equation, NOT the true discrete adjoint of the forward Heun scheme.

        Uses predictor-corrector structure:
        1. Right-point VJPs at (t_{n+1}, X_{n+1})
        2. Predict adjoint
        3. Left-point VJPs at (t_n, X_n)
        4. Midpoint aggregation

        Paper Reference: Section 3.3
        """
        n_steps = len(t) - 1
        rho = torch.zeros_like(X)
        rho[:, -1, :] = p_N
        dt = torch.diff(t)

        for n in range(n_steps - 1, -1, -1):
            # Right-point
            X_np1 = X[:, n+1, :].requires_grad_(True)
            rho_next = rho[:, n+1, :]
            dW_n = dW[:, n, :]

            f_next = self.sde.drift(t[n+1], X_np1, solver_interpretation='stratonovich')
            g_next = self.sde.g(t[n+1], X_np1)

            vjp_f_next = self._vjp(f_next, X_np1, rho_next)
            vjp_g_next = self._vjp_diffusion(g_next, X_np1, rho_next, dW_n)
            rho_pred = rho_next + dt[n] * vjp_f_next + vjp_g_next

            # Left-point
            X_n = X[:, n, :].requires_grad_(True)
            f_n = self.sde.drift(t[n], X_n, solver_interpretation='stratonovich')
            g_n = self.sde.g(t[n], X_n)

            vjp_f_pred = self._vjp(f_n, X_n, rho_pred)
            vjp_g_pred = self._vjp_diffusion(g_n, X_n, rho_pred, dW_n)

            # Midpoint
            rho[:, n, :] = (rho_next
                           + 0.5 * dt[n] * (vjp_f_next + vjp_f_pred)
                           + 0.5 * (vjp_g_next + vjp_g_pred))

            if L is not None:
                L_n = L(t[n], X_n)
                L_np1 = L(t[n+1], X_np1)
                grad_L_n = torch.autograd.grad(L_n.sum(), X_n, retain_graph=True)[0]
                grad_L_np1 = torch.autograd.grad(L_np1.sum(), X_np1, retain_graph=True)[0]
                rho[:, n, :] += 0.5 * dt[n] * (grad_L_n + grad_L_np1)

        return rho

    def _vjp(self, y: torch.Tensor, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return torch.autograd.grad(y, x, grad_outputs=v,
                                    retain_graph=True, create_graph=False)[0]

    def _vjp_diffusion(self, g: torch.Tensor, x: torch.Tensor,
                       v: torch.Tensor, dW_n: torch.Tensor) -> torch.Tensor:
        return dW_n.squeeze(-1).unsqueeze(-1) * self._vjp(g[..., 0], x, v)


# =============================================================================
# SECTION 5: ITO-STRATONOVICH CORRECTION
# =============================================================================

def stratonovich_drift_correction(sde: CEV, t: float, x: torch.Tensor) -> torch.Tensor:
    """Compute Stratonovich drift correction: (1/2) * g * dg/dx

    This correction converts between Ito and Stratonovich interpretations:
        f_Stratonovich = f_Ito - (1/2) * g * dg/dx
        f_Ito = f_Stratonovich + (1/2) * g * dg/dx

    For constant diffusion (dg/dx = 0), the correction is zero,
    so Ito and Stratonovich coincide.

    For Black-Scholes (g = sigma * x): correction = (1/2) * sigma^2 * x
    For CEV with beta != 1 (g = sigma * x^beta):
        dg/dx = beta * sigma * x^(beta-1)
        correction = (1/2) * sigma * x^beta * beta * sigma * x^(beta-1)
                   = (1/2) * beta * sigma^2 * x^(2*beta - 1)

    Paper Reference: Section 4.3, Eq. (4.1)
    """
    g_val = sde.g(t, x)
    g_dg_dx = sde.gvjp(t, x, v=g_val)
    return 0.5 * g_dg_dx
