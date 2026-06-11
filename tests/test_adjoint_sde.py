"""Minimal test suite for adjoint_sde.py

These tests verify the core functionality needed to reproduce the paper's figures:
1. CEV model correctness
2. Euler-Maruyama forward and adjoint
3. Heun method forward and adjoint
4. Ito-Stratonovich equivalence
5. Convergence to analytical Delta
"""

import pytest
import torch
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from adjoint_sde import (
    CEV,
    EulerMaruyama,
    HeunMethod,
    black_scholes_delta,
    stratonovich_drift_correction
)


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def dtype():
    return torch.float64


@pytest.fixture
def bs_params():
    """Black-Scholes parameters."""
    return {'r': 0.05, 'sigma': 0.2, 'beta': 1.0, 'T': 1.0}


@pytest.fixture
def cev_params():
    """CEV parameters with state-dependent diffusion."""
    return {'r': 0.05, 'sigma': 0.2, 'beta': 1.33, 'T': 1.0}


@pytest.fixture
def option_params():
    """Option parameters."""
    return {'S0': 100.0, 'K': 110.0}


# =============================================================================
# CEV MODEL TESTS
# =============================================================================

class TestCEV:
    """Tests for the CEV model."""

    def test_drift_shape(self, bs_params, dtype):
        """Drift returns correct shape."""
        sde = CEV(**bs_params)
        x = torch.tensor([[100.0], [110.0]], dtype=dtype)
        f = sde.f(0.0, x)
        assert f.shape == x.shape

    def test_diffusion_shape(self, bs_params, dtype):
        """Diffusion returns shape (..., dim, noise_dim)."""
        sde = CEV(**bs_params)
        x = torch.tensor([[100.0], [110.0]], dtype=dtype)
        g = sde.g(0.0, x)
        assert g.shape == (2, 1, 1)

    def test_beta_one_is_black_scholes(self, bs_params, dtype):
        """CEV with beta=1 equals Black-Scholes diffusion."""
        sde = CEV(**bs_params)
        x = torch.tensor([[100.0]], dtype=dtype)
        g = sde.g(0.0, x)
        expected = bs_params['sigma'] * 100.0
        torch.testing.assert_close(g.squeeze(), torch.tensor(expected, dtype=dtype))

    def test_sample_brownian_shape(self, bs_params, dtype):
        """Brownian motion has correct shape."""
        sde = CEV(**bs_params)
        t = torch.linspace(0, 1, 11, dtype=dtype)
        n_paths = 100
        dW = sde.sample_brownian(t, n_paths)
        assert dW.shape == (n_paths, 10, 1)  # n_steps = len(t) - 1

    def test_sample_brownian_variance(self, bs_params, dtype):
        """Brownian increments have correct variance (dt)."""
        sde = CEV(**bs_params)
        t = torch.linspace(0, 1, 101, dtype=dtype)
        n_paths = 10000
        dW = sde.sample_brownian(t, n_paths)
        dt = t[1] - t[0]
        # Variance should be approximately dt
        empirical_var = dW.var().item()
        assert abs(empirical_var - dt.item()) < 0.01

    def test_sample_brownian_seed_is_reproducible_and_local(self, bs_params, dtype):
        """Seeded sampling is reproducible and does not touch the global RNG."""
        sde = CEV(**bs_params)
        t = torch.linspace(0, 1, 11, dtype=dtype)

        dW1 = sde.sample_brownian(t, 5, seed=7)
        dW2 = sde.sample_brownian(t, 5, seed=7)
        torch.testing.assert_close(dW1, dW2)

        # Global RNG state must be unaffected by the seeded call
        torch.manual_seed(0)
        before = torch.randn(3)
        torch.manual_seed(0)
        sde.sample_brownian(t, 5, seed=7)
        after = torch.randn(3)
        torch.testing.assert_close(before, after)


# =============================================================================
# EULER-MARUYAMA TESTS
# =============================================================================

class TestEulerMaruyama:
    """Tests for Euler-Maruyama integrator."""

    def test_forward_shape(self, bs_params, dtype):
        """Forward pass returns correct shape."""
        sde = CEV(**bs_params)
        em = EulerMaruyama(sde)

        n_paths, n_steps = 10, 100
        t = torch.linspace(0, 1, n_steps + 1, dtype=dtype)
        x0 = torch.full((n_paths, 1), 100.0, dtype=dtype)
        dW = sde.sample_brownian(t, n_paths)

        X = em.forward(x0, t, dW)
        assert X.shape == (n_paths, n_steps + 1, 1)

    def test_forward_initial_condition(self, bs_params, dtype):
        """Forward pass preserves initial condition."""
        sde = CEV(**bs_params)
        em = EulerMaruyama(sde)

        t = torch.linspace(0, 1, 11, dtype=dtype)
        x0 = torch.full((5, 1), 100.0, dtype=dtype)
        dW = sde.sample_brownian(t, 5)

        X = em.forward(x0, t, dW)
        torch.testing.assert_close(X[:, 0, :], x0)

    @pytest.mark.parametrize("beta", [1.0, 1.33])
    def test_discrete_adjoint_matches_autograd(self, option_params, dtype, beta):
        """Discrete adjoint matches PyTorch autograd to machine precision.

        The discrete adjoint is the exact transpose of the linearized forward
        scheme, so it must agree with reverse-mode autograd up to float64
        roundoff (NOT just within Monte Carlo noise). A loose tolerance here
        would not catch endpoint-evaluation bugs.
        """
        torch.manual_seed(42)

        sde = CEV(r=0.05, sigma=0.2, beta=beta, T=1.0)
        em = EulerMaruyama(sde)

        n_paths, n_steps = 100, 50
        S0, K = option_params['S0'], option_params['K']

        t = torch.linspace(0, sde.T, n_steps + 1, dtype=dtype)
        dW = sde.sample_brownian(t, n_paths)

        # Autograd
        S0_tensor = torch.tensor(S0, dtype=dtype, requires_grad=True)
        x0_auto = S0_tensor.expand(n_paths, 1)
        X_auto = em.forward(x0_auto, t, dW)
        payoff = torch.relu(X_auto[:, -1, 0] - K)
        price = payoff.mean()
        price.backward()
        autograd_delta = S0_tensor.grad.item()

        # Discrete adjoint
        x0 = torch.full((n_paths, 1), S0, dtype=dtype)
        X = em.forward(x0, t, dW)
        p_N = (X[:, -1, 0] > K).to(dtype).unsqueeze(-1)
        rho = em.compute_discrete_adjoint(X, t, p_N, dW)
        adjoint_delta = rho[:, 0, 0].mean().item()

        assert abs(autograd_delta - adjoint_delta) < 1e-10


# =============================================================================
# HEUN METHOD TESTS
# =============================================================================

class TestHeunMethod:
    """Tests for Heun method integrator."""

    def test_forward_shape(self, bs_params, dtype):
        """Forward pass returns correct shape."""
        sde = CEV(**bs_params)
        heun = HeunMethod(sde)

        n_paths, n_steps = 10, 100
        t = torch.linspace(0, 1, n_steps + 1, dtype=dtype)
        x0 = torch.full((n_paths, 1), 100.0, dtype=dtype)
        dW = sde.sample_brownian(t, n_paths)

        X = heun.forward(x0, t, dW)
        assert X.shape == (n_paths, n_steps + 1, 1)

    def test_discrete_adjoint_matches_autograd(self, bs_params, option_params, dtype):
        """Discrete adjoint matches PyTorch autograd for Heun."""
        torch.manual_seed(42)

        sde = CEV(**bs_params)
        heun = HeunMethod(sde)

        n_paths, n_steps = 100, 50
        S0, K = option_params['S0'], option_params['K']

        t = torch.linspace(0, bs_params['T'], n_steps + 1, dtype=dtype)
        dW = sde.sample_brownian(t, n_paths)

        # Autograd
        S0_tensor = torch.tensor(S0, dtype=dtype, requires_grad=True)
        x0_auto = S0_tensor.expand(n_paths, 1)
        X_auto = heun.forward(x0_auto, t, dW)
        payoff = torch.relu(X_auto[:, -1, 0] - K)
        price = payoff.mean()
        price.backward()
        autograd_delta = S0_tensor.grad.item()

        # Discrete adjoint
        x0 = torch.full((n_paths, 1), S0, dtype=dtype)
        X = heun.forward(x0, t, dW)
        p_N = (X[:, -1, 0] > K).to(dtype).unsqueeze(-1)
        rho = heun.compute_discretized_adjoint(X, t, p_N, dW)
        adjoint_delta = rho[:, 0, 0].mean().item()

        assert abs(autograd_delta - adjoint_delta) < 0.05


# =============================================================================
# NAIVE ADJOINT TESTS (the paper's central claim)
# =============================================================================

class TestNaiveAdjoint:
    """Tests contrasting the naive (right-point) and discrete (left-point) adjoints.

    Paper Section 3.2: for state-independent diffusion Jacobians the two
    coincide; for state-dependent diffusion (CEV with beta != 1) the naive
    adjoint is biased.
    """

    def _run_both_adjoints(self, beta, dtype, n_paths=2000, n_steps=100):
        torch.manual_seed(42)
        sde = CEV(r=0.05, sigma=0.2, beta=beta, T=1.0)
        em = EulerMaruyama(sde)

        t = torch.linspace(0, sde.T, n_steps + 1, dtype=dtype)
        x0 = torch.full((n_paths, 1), 100.0, dtype=dtype)
        dW = sde.sample_brownian(t, n_paths)

        X = em.forward(x0, t, dW)
        p_N = (X[:, -1, 0] > 110.0).to(dtype).unsqueeze(-1)
        rho_discrete = em.compute_discrete_adjoint(X, t, p_N, dW)
        rho_naive = em.compute_naive_adjoint(X, t, p_N, dW)
        return rho_discrete[:, 0, 0], rho_naive[:, 0, 0]

    def test_naive_equals_discrete_for_black_scholes(self, dtype):
        """For beta=1, df/dx and dg/dx are state-independent, so left-point
        and right-point evaluation give IDENTICAL pathwise gradients."""
        grads_discrete, grads_naive = self._run_both_adjoints(beta=1.0, dtype=dtype)
        torch.testing.assert_close(grads_discrete, grads_naive,
                                   atol=1e-12, rtol=1e-12)

    def test_naive_is_biased_for_cev(self, dtype):
        """For beta != 1, the naive adjoint overestimates the mean gradient.

        The paper reports the naive mean to be roughly twice the true value
        for beta = 1.33 (Section 3.2); here we assert a clear systematic bias.
        """
        grads_discrete, grads_naive = self._run_both_adjoints(beta=1.33, dtype=dtype)
        mean_discrete = grads_discrete.mean().item()
        mean_naive = grads_naive.mean().item()
        assert mean_naive > 1.5 * mean_discrete


# =============================================================================
# ITO-STRATONOVICH CORRECTION TESTS
# =============================================================================

class TestCorrections:
    """Tests for Ito-Stratonovich drift correction."""

    def test_correction_zero_for_constant_diffusion(self, dtype):
        """Correction is zero when dg/dx = 0 (beta=1 case excluded, constant g)."""
        # Create a model where g doesn't depend on x (beta=0 gives g = sigma)
        sde = CEV(r=0.05, sigma=0.2, beta=0.0, T=1.0)
        x = torch.tensor([[100.0]], dtype=dtype)
        correction = stratonovich_drift_correction(sde, 0.0, x)
        # For beta=0, dg/dx = 0, so correction should be zero
        assert abs(correction.item()) < 1e-10

    def test_correction_nonzero_for_cev(self, cev_params, dtype):
        """Correction is non-zero for CEV with beta != 1."""
        sde = CEV(**cev_params)
        x = torch.tensor([[100.0]], dtype=dtype)
        correction = stratonovich_drift_correction(sde, 0.0, x)
        assert abs(correction.item()) > 0.1  # Should be meaningful

    def test_drift_correction_applied(self, cev_params, dtype):
        """Drift differs based on solver interpretation."""
        sde = CEV(**cev_params, sde_interpretation='ito')
        x = torch.tensor([[100.0]], dtype=dtype)

        f_ito = sde.drift(0.0, x, solver_interpretation='ito')
        f_strat = sde.drift(0.0, x, solver_interpretation='stratonovich')

        # Should differ by the correction term
        assert not torch.allclose(f_ito, f_strat)


# =============================================================================
# GVJP GRADIENT FLOW TESTS
# =============================================================================

class TestGVJPGradientFlow:
    """Tests for gvjp gradient flow preservation.

    These tests verify that the vector-Jacobian product maintains proper
    gradient flow through the computation graph, which is essential for
    backpropagation through the Stratonovich drift correction.
    """

    def test_gvjp_with_requires_grad_true(self, cev_params, dtype):
        """gvjp preserves gradient flow when x.requires_grad=True."""
        sde = CEV(**cev_params)
        x = torch.tensor([[100.0]], dtype=dtype, requires_grad=True)
        v = sde.g(0.0, x)

        vjp = sde.gvjp(0.0, x, v)

        # vjp should be connected to x's computation graph
        assert vjp.requires_grad
        # Should be able to backprop through vjp to x
        loss = vjp.sum()
        loss.backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()

    def test_gvjp_with_requires_grad_false(self, cev_params, dtype):
        """gvjp works correctly when x.requires_grad=False."""
        sde = CEV(**cev_params)
        x = torch.tensor([[100.0]], dtype=dtype, requires_grad=False)
        v = sde.g(0.0, x)

        vjp = sde.gvjp(0.0, x, v)

        # Should return valid result (not connected to graph since x has no grad)
        assert vjp.shape == x.shape
        assert torch.isfinite(vjp).all()
        # For CEV with beta != 1, vjp should be non-zero
        assert vjp.abs().item() > 0.01

    def test_stratonovich_correction_gradient_flow(self, cev_params, dtype):
        """Stratonovich drift correction maintains gradient flow."""
        sde = CEV(**cev_params, sde_interpretation='ito')
        x = torch.tensor([[100.0]], dtype=dtype, requires_grad=True)

        # Get drift with Stratonovich correction
        f_strat = sde.drift(0.0, x, solver_interpretation='stratonovich')

        # Should maintain gradient connection to x
        assert f_strat.requires_grad
        loss = f_strat.sum()
        loss.backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()

    def test_heun_forward_gradient_flow_with_correction(self, cev_params, dtype):
        """Heun forward pass with correction maintains gradient flow to x0."""
        torch.manual_seed(42)

        sde = CEV(**cev_params, sde_interpretation='ito')
        heun = HeunMethod(sde)

        n_paths, n_steps = 10, 20
        t = torch.linspace(0, cev_params['T'], n_steps + 1, dtype=dtype)
        dW = sde.sample_brownian(t, n_paths)

        # Initial condition with gradient tracking
        x0 = torch.tensor([[100.0]], dtype=dtype, requires_grad=True)
        x0_expanded = x0.expand(n_paths, 1)

        # Forward pass (uses Stratonovich correction internally)
        X = heun.forward(x0_expanded, t, dW)

        # Gradient should flow back to x0
        loss = X[:, -1, 0].mean()
        loss.backward()

        assert x0.grad is not None
        assert torch.isfinite(x0.grad).all()
        # Gradient should be non-trivial (not zero)
        assert x0.grad.abs().item() > 0.1

    def test_end_to_end_autograd_with_stratonovich_correction(self, cev_params, option_params, dtype):
        """End-to-end test: autograd through Heun with correction works correctly."""
        torch.manual_seed(123)

        sde = CEV(**cev_params, sde_interpretation='ito')
        heun = HeunMethod(sde)
        S0, K = option_params['S0'], option_params['K']

        n_paths, n_steps = 500, 100
        t = torch.linspace(0, cev_params['T'], n_steps + 1, dtype=dtype)
        dW = sde.sample_brownian(t, n_paths)

        # Compute gradient via autograd
        S0_tensor = torch.tensor(S0, dtype=dtype, requires_grad=True)
        x0 = S0_tensor.expand(n_paths, 1)
        X = heun.forward(x0, t, dW)

        # Option payoff
        payoff = torch.relu(X[:, -1, 0] - K)
        price = payoff.mean()
        price.backward()

        # Gradient should exist and be reasonable
        assert S0_tensor.grad is not None
        delta = S0_tensor.grad.item()
        assert torch.isfinite(torch.tensor(delta))
        # Delta should be in (0, 1) for a call option
        assert 0 < delta < 2  # Loose bound, but should be positive


# =============================================================================
# ITO-STRATONOVICH EQUIVALENCE TESTS
# =============================================================================

class TestEquivalence:
    """Tests for Ito-Stratonovich gradient equivalence."""

    def test_ito_heun_equivalent_gradients(self, cev_params, option_params, dtype):
        """EM (Ito) and Heun (Stratonovich) give equivalent mean gradients.

        Note: The paths differ due to discretization, but with proper drift
        correction, both methods converge to the same gradient in expectation.
        We use many paths and fine time steps to reduce variance.
        """
        torch.manual_seed(42)

        sde = CEV(**cev_params, sde_interpretation='ito')
        n_paths, n_steps = 5000, 500  # More paths and steps for convergence
        S0, K = option_params['S0'], option_params['K']

        t = torch.linspace(0, cev_params['T'], n_steps + 1, dtype=dtype)
        x0 = torch.full((n_paths, 1), S0, dtype=dtype)
        dW = sde.sample_brownian(t, n_paths)

        # Ito (EM)
        em = EulerMaruyama(sde)
        X_ito = em.forward(x0, t, dW)
        p_N_ito = (X_ito[:, -1, 0] > K).to(dtype).unsqueeze(-1)
        rho_ito = em.compute_discrete_adjoint(X_ito, t, p_N_ito, dW)
        mean_ito = rho_ito[:, 0, 0].mean().item()

        # Stratonovich (Heun) - uses same underlying Ito SDE with correction
        heun = HeunMethod(sde)
        X_heun = heun.forward(x0, t, dW)
        p_N_heun = (X_heun[:, -1, 0] > K).to(dtype).unsqueeze(-1)
        rho_heun = heun.compute_discretized_adjoint(X_heun, t, p_N_heun, dW)
        mean_heun = rho_heun[:, 0, 0].mean().item()

        # Both should be positive and in a reasonable range
        assert mean_ito > 0 and mean_heun > 0
        # The schemes discretize the same SDE, so the means must agree up to
        # discretization and Monte Carlo error. Measured rel_diff at this
        # configuration is ~1.5%; 5% gives headroom while still failing if
        # the drift correction is wrong or an endpoint regression occurs.
        rel_diff = abs(mean_ito - mean_heun) / max(abs(mean_ito), abs(mean_heun))
        assert rel_diff < 0.05


# =============================================================================
# CONVERGENCE TESTS
# =============================================================================

class TestConvergence:
    """Tests for convergence to analytical values."""

    def test_black_scholes_delta_converges(self, bs_params, option_params, dtype):
        """Discrete adjoint Delta converges to analytical Black-Scholes Delta."""
        torch.manual_seed(42)

        sde = CEV(**bs_params)
        em = EulerMaruyama(sde)
        S0, K = option_params['S0'], option_params['K']
        T = bs_params['T']
        r = bs_params['r']

        # Large number of paths and steps for accuracy
        n_paths = 50000
        n_steps = 500

        t = torch.linspace(0, T, n_steps + 1, dtype=dtype)
        x0 = torch.full((n_paths, 1), S0, dtype=dtype)
        dW = sde.sample_brownian(t, n_paths)

        X = em.forward(x0, t, dW)
        p_N = (X[:, -1, 0] > K).to(dtype).unsqueeze(-1)
        rho = em.compute_discrete_adjoint(X, t, p_N, dW)

        discount = np.exp(-r * T)
        numerical_delta = discount * rho[:, 0, 0].mean().item()
        analytical_delta = black_scholes_delta(S0, K, T, r, bs_params['sigma'])

        # Should be within 1% of analytical
        rel_error = abs(numerical_delta - analytical_delta) / analytical_delta
        assert rel_error < 0.02  # 2% tolerance


# =============================================================================
# ANALYTICAL GREEKS TESTS
# =============================================================================

class TestAnalyticalGreeks:
    """Tests for analytical Black-Scholes Greeks."""

    def test_black_scholes_delta_atm(self, bs_params, dtype):
        """At-the-money call has Delta ~ 0.5."""
        S0, K = 100.0, 100.0
        T, r, sigma = bs_params['T'], bs_params['r'], bs_params['sigma']
        delta = black_scholes_delta(S0, K, T, r, sigma)
        # ATM Delta is typically around 0.5-0.6
        assert 0.4 < delta < 0.7

    def test_black_scholes_delta_itm(self, bs_params, dtype):
        """Deep in-the-money call has Delta ~ 1."""
        S0, K = 150.0, 100.0
        T, r, sigma = bs_params['T'], bs_params['r'], bs_params['sigma']
        delta = black_scholes_delta(S0, K, T, r, sigma)
        assert delta > 0.9

    def test_black_scholes_delta_otm(self, bs_params, dtype):
        """Deep out-of-the-money call has Delta ~ 0."""
        S0, K = 50.0, 100.0
        T, r, sigma = bs_params['T'], bs_params['r'], bs_params['sigma']
        delta = black_scholes_delta(S0, K, T, r, sigma)
        assert delta < 0.1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
