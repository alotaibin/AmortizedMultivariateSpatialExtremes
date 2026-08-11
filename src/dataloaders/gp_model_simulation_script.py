# -*- coding: utf-8 -*-
"""
GP simulator for spatial dependence inference
Generates bivariate Gaussian random fields
"""

import jax.numpy as jnp
import jax
from functools import partial

jax.config.update("jax_enable_x64", True)


# ----------------------------------------------------------------
# Covariance matrix for the latent Gaussian process
# ----------------------------------------------------------------
@jax.jit
def compute_covariance_matrix(S, phi1, phi2, phi12, rho12, numerical_jitter=1e-6):
    """Compute 2x2 block covariance matrix for bivariate GP."""
    dist_matrix = jnp.linalg.norm(S[:, None, :] - S[None, :, :], axis=2)
    cov_Y1 = jnp.exp(-dist_matrix * phi1)
    cov_Y2 = jnp.exp(-dist_matrix * phi2)
    cross_cov = rho12 * jnp.exp(-dist_matrix * phi12)
    cov = jnp.block([[cov_Y1, cross_cov], [cross_cov, cov_Y2]])
    cov += numerical_jitter * jnp.eye(len(cov))
    return cov


# ----------------------------------------------------------------
# Prior over GP parameters only (4 parameters)
# ----------------------------------------------------------------
@partial(jax.jit, static_argnames=('bounds_tuple',))
def sample_prior(key, bounds_tuple):
    """
    Sample prior for GP parameters: φ₁, φ₂, φ₁₂, ρ₁₂
    
    Args:
        key: JAX random key
        bounds_tuple: ((phi1_min, phi1_max), (phi2_min, phi2_max), phi12_min)
                      Note: rho12 has no explicit bounds (depends on phi1, phi2, phi12)
    
    Returns:
        Array [phi1, phi2, phi12, rho12]
    """
    key, k1, k2, k3, k4 = jax.random.split(key, 5)
    
    # Unpack bounds
    phi1_bounds, phi2_bounds, phi12_min = bounds_tuple
    
    # Sample phi1, phi2 independently
    phi1 = jax.random.uniform(k1, (), minval=phi1_bounds[0], maxval=phi1_bounds[1])
    phi2 = jax.random.uniform(k2, (), minval=phi2_bounds[0], maxval=phi2_bounds[1])
    
    # Sample phi12 constrained by min(phi1, phi2)
    phi12 = jax.random.uniform(k3, (), minval=phi12_min, maxval=jnp.minimum(phi1, phi2))
    
    # Sample rho12 within valid bounds
    rho_bound = (phi12 ** 2) / (phi1 * phi2)
    rho12 = jax.random.uniform(k4, (), minval=-rho_bound, maxval=rho_bound)
    
    return jnp.array([phi1, phi2, phi12, rho12])


# Vectorized version
vectorized_sample_prior = jax.jit(
    jax.vmap(sample_prior, in_axes=(0, None)), 
    static_argnames=('bounds_tuple',)
)


# ----------------------------------------------------------------
# GP Simulator (NO marginal transformations)
# ----------------------------------------------------------------
@partial(jax.jit, static_argnames=('GRID_SIZE', 'min_nr_replicates', 'max_nr_replicates'))
def simulator(params, key, GRID_SIZE, min_nr_replicates, max_nr_replicates):
    """
    Simulate bivariate Gaussian random fields on a spatial grid.
    
    Args:
        params: [phi1, phi2, phi12, rho12] - GP parameters
        key: JAX random key
        GRID_SIZE: Spatial grid dimension (e.g., 16 for 16x16 grid)
        min_nr_replicates: Minimum number of replicates
        max_nr_replicates: Maximum number of replicates
    
    Returns:
        data: Array of shape (GRID_SIZE, GRID_SIZE, 2 * max_nr_replicates)
              First max_nr_replicates channels: Z1 (field 1)
              Last max_nr_replicates channels: Z2 (field 2)
              Unused replicates are zero-padded
    """
    phi1, phi2, phi12, rho12 = params
    
    # Create spatial grid
    x = jnp.linspace(0, 1, GRID_SIZE)
    y = jnp.linspace(0, 1, GRID_SIZE)
    X, Y = jnp.meshgrid(x, y)
    S = jnp.vstack([X.ravel(), Y.ravel()]).T  # (N_POINTS, 2)
    
    # Compute covariance matrix and Cholesky decomposition
    cov_matrix = compute_covariance_matrix(S, phi1, phi2, phi12, rho12)
    L = jnp.linalg.cholesky(cov_matrix)
    
    N_POINTS = GRID_SIZE * GRID_SIZE
    key, subkey = jax.random.split(key)
    
    # Generate all random samples at once
    z = jax.random.normal(subkey, shape=(max_nr_replicates, 2 * N_POINTS))
    
    # Apply Cholesky factor: samples = z @ L.T
    samples = jnp.dot(z, L.T)  # (max_nr_replicates, 2 * N_POINTS)
    
    # Split into two fields
    W1 = samples[:, :N_POINTS]   # (max_nr_replicates, N_POINTS)
    W2 = samples[:, N_POINTS:]   # (max_nr_replicates, N_POINTS)
    
    # Reshape to spatial grid + add channel dimension
    Z1 = W1.reshape(max_nr_replicates, GRID_SIZE, GRID_SIZE, 1)
    Z2 = W2.reshape(max_nr_replicates, GRID_SIZE, GRID_SIZE, 1)
    
    # Stack the two fields
    img = jnp.concatenate([Z1, Z2], axis=-1)  # (max_nr_replicates, G, G, 2)
    
    # Random number of replicates
    key, subkey = jax.random.split(key)
    num_reps = jax.random.randint(subkey, (), min_nr_replicates, max_nr_replicates + 1)
    
    # Zero-out unused replicates
    mask = (jnp.arange(max_nr_replicates) < num_reps).reshape(-1, 1, 1, 1)
    img = img * mask
    
    # Reshape to (G, G, 2 * max_nr_replicates)
    data = img.transpose(1, 2, 0, 3).reshape(GRID_SIZE, GRID_SIZE, -1)
    
    return data


# Vectorized simulator
vec_simulator = jax.jit(
    jax.vmap(simulator, in_axes=(0, 0, None, None, None)),
    static_argnames=('GRID_SIZE', 'min_nr_replicates', 'max_nr_replicates')
)


# ----------------------------------------------------------------
# Test/Example
# ----------------------------------------------------------------
if __name__ == '__main__':
    import time
    
    def block(tree):
        return jax.tree_util.tree_map(lambda x: x.block_until_ready(), tree)
    
    # Setup
    key = jax.random.PRNGKey(42)
    vec_key = jax.random.split(key, 64)
    min_nr_replicates = 400
    max_nr_replicates = 500
    GRID_SIZE = 16
    
    # GP bounds: phi1, phi2, phi12_min
    # Note: rho12 is computed based on other params
    bounds_tuple = ((0.1, 10.0), (0.1, 10.0), 0.01)
    
    # Sample parameters
    theta = sample_prior(key, bounds_tuple)
    vec_theta = vectorized_sample_prior(vec_key, bounds_tuple)
    
    print(f"Single theta: {theta}")
    print(f"Batch theta shape: {vec_theta.shape}")
    
    # Single simulation
    print("\n=== Single Simulation ===")
    t0 = time.time()
    y = simulator(theta, key, GRID_SIZE, min_nr_replicates, max_nr_replicates)
    block(y)
    t1 = time.time()
    print(f"Output shape: {y.shape}")
    print(f"Time (with compile): {t1 - t0:.4f}s")
    
    t0 = time.time()
    y = simulator(theta, key, GRID_SIZE, min_nr_replicates, max_nr_replicates)
    block(y)
    t1 = time.time()
    print(f"Time (compiled): {t1 - t0:.4f}s")
    
    # Batched simulation
    print("\n=== Batched Simulation (64 samples) ===")
    t0 = time.time()
    y = vec_simulator(vec_theta, vec_key, GRID_SIZE, min_nr_replicates, max_nr_replicates)
    block(y)
    t1 = time.time()
    print(f"Output shape: {y.shape}")
    print(f"Any NaN/Inf: {jnp.isnan(y).any() or jnp.isinf(y).any()}")
    print(f"Time (with compile): {t1 - t0:.4f}s")
    
    t0 = time.time()
    y = vec_simulator(vec_theta, vec_key, GRID_SIZE, min_nr_replicates, max_nr_replicates)
    block(y)
    t1 = time.time()
    print(f"Time (compiled): {t1 - t0:.4f}s")