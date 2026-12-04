# -*- coding: utf-8 -*-
"""
Created on Tue Nov 11 20:32:12 2025

@author: leonted
"""
import jax.numpy as jnp
import jax
from jax import lax
from jax.scipy.stats import norm
from src.dataloaders.marginal_CDF_helper import fxi_negative, fxi_positive
from functools import partial
from jax.scipy.special import logsumexp
from types import MappingProxyType

jax.config.update("jax_enable_x64", True)

# Double precision is used throughout (twice the memory of JAX's default float32)


# ----------------------------------------------------------------
# Covariance matrix for the latent Gaussian process
# ----------------------------------------------------------------
@jax.jit
def compute_covariance_matrix(S, phi1, phi2, phi12, rho12, numerical_jitter = 1e-6):
    """Compute 2x2 block covariance matrix for bivariate GP."""
    dist_matrix =jnp.linalg.norm(S[:, None, :] - S[None, :, :], axis=2)
    cov_Y1 = jnp.exp(-dist_matrix * phi1)
    cov_Y2 = jnp.exp(-dist_matrix * phi2)
    cross_cov = rho12 * jnp.exp(-dist_matrix * phi12)
    cov = jnp.block([[cov_Y1, cross_cov], [cross_cov, cov_Y2]])
    cov += numerical_jitter * jnp.eye(len(cov))
    return cov


# ----------------------------------------------------------------
# Prior over all 10 parameters
# ----------------------------------------------------------------
@partial(jax.jit, static_argnames = ('bounds_tuple',))
def sample_prior(key, bounds_tuple):
    """Sample prior for φ₁, φ₂, φ₁₂, ρ₁₂, du, dl, α₁, α₂, γ₁, γ₂."""
    key, k1, k2, k3, k4, k5, k6, k7, k8, k9, k10 = jax.random.split(key, 11)

    # The bounds are passed as a tuple of tuples, which is hashable (needed for a static jit argument)
    phi1_bounds, phi2_bounds, phi12_min, du_bounds, dl_bounds,\
        alpha1_bounds, alpha2_bounds, gamma1_bounds, gamma2_bounds = bounds_tuple


    phi1 = jax.random.uniform(k1, (), minval=phi1_bounds[0], maxval=phi1_bounds[1])
    phi2 = jax.random.uniform(k2, (), minval=phi2_bounds[0], maxval=phi2_bounds[1])
    phi12 = jax.random.uniform(k3, (), minval= phi12_min, maxval=jnp.minimum(phi1, phi2))
    rho_bound = (phi12 ** 2) / (phi1 * phi2)
    rho12 = jax.random.uniform(k4, (), minval=-rho_bound, maxval=rho_bound)

    du = jax.random.uniform(k5, (), minval = du_bounds[0], maxval = du_bounds[1])
    dl = jax.random.uniform(k6, (), minval = dl_bounds[0], maxval = dl_bounds[1])
    alpha1 = jax.random.uniform(k7, (), minval=alpha1_bounds[0], maxval=alpha1_bounds[1])
    alpha2 = jax.random.uniform(k8, (), minval=alpha2_bounds[0], maxval=alpha2_bounds[1])
    gamma1 = jax.random.uniform(k9, (),  minval=gamma1_bounds[0], maxval=gamma1_bounds[1])
    gamma2 = jax.random.uniform(k10, (), minval=gamma2_bounds[0], maxval=gamma2_bounds[1])

    return jnp.array([phi1, phi2, phi12, rho12, du, dl, alpha1, alpha2, gamma1, gamma2])


vectorized_sample_prior = jax.jit(jax.vmap(sample_prior, in_axes = (0,None)),static_argnames=('bounds_tuple'))

########################################################################################
#  Simulator for the model of Gong & Huser (2022)
########################################################################################

# ------------------------
# Transformation to Laplace margins
# ------------------------

def trans_laplace_stable(W):
    """
    Transform standard normal W to standard Laplace margins, L(Phi(W)), where L is
    the Laplace quantile function. The computation is done on the log scale, so that
    Phi(W) never has to be clipped away from 0 and 1.
    """
    # log(Phi(W)), computed directly for numerical stability
    log_cdf = jax.scipy.stats.norm.logcdf(W)

    # log(U), where U = Phi(W)
    # Need to compute L(U) = log(2*U) or -log(2*(1-U))

    # For the Laplace transform:
    # If U < 0.5: L(U) = log(2*U) = log(2) + log(U) = log(2) + log_cdf
    # If U >= 0.5: L(U) = -log(2*(1-U)) = -log(2) - log(1-U)
    #            where log(1-U) = log(1 - exp(log_cdf))

    # Determine which regime using the log values
    # U < 0.5 iff log(U) < log(0.5) = -log(2) ≈ -0.693

    log_2 = jnp.log(2.0)

    # Regime 1: U < 0.5 (equivalently, log_cdf < -log(2))
    result_1 = log_2 + log_cdf

    # Regime 2: U >= 0.5 (equivalently, log_cdf >= -log(2))
    # log(1 - exp(x)) for x close to 0 is tricky
    # Use: log(1 - exp(log_cdf)) = log(1 - U)
    # log1p keeps this accurate for log_cdf in [-log(2), 0]
    log_1_minus_U = jnp.log1p(-jnp.exp(log_cdf))
    result_2 = -log_2 - log_1_minus_U

    # Select the regime
    result = jnp.where(log_cdf < -log_2, result_1, result_2)

    return result


# ------------------------
# Marginal CDF
# ------------------------
@jax.jit
def Fxi(x, du, dl, alpha, gamma):
    """
    Main function that combines negative and positive cases.
    Works with arrays or scalars. Care needs to be taken
    when vectorizing this over the parameters
    to ensure that the correct branch is applied

    du,dl, alpha, gamma: scalars
    x: vector corresponding to one set of parameters only
    """
    val_neg = fxi_negative(x, du, dl, alpha, gamma)
    val_pos = fxi_positive(x, du, dl, alpha, gamma)
    return jnp.where(x < 0, val_neg, val_pos)


# Inputs to the jitted functions below should already be jnp arrays.

@partial(jax.jit, static_argnames = ('GRID_SIZE','min_nr_replicates','max_nr_replicates'))
def simulator(params, key, GRID_SIZE, min_nr_replicates, max_nr_replicates):
    """
    Simulate one dataset with a random number of replicates between min_nr_replicates
    and max_nr_replicates; unused replicates are set to zero.
    Returns an array of shape (GRID_SIZE, GRID_SIZE, 2 * max_nr_replicates).
    """
    phi1, phi2, phi12, rho12, du, dl, alpha1, alpha2, gamma1, gamma2 = params

    x = jnp.linspace(0, 1, GRID_SIZE)
    y = jnp.linspace(0, 1, GRID_SIZE)
    X, Y = jnp.meshgrid(x, y)
    S = jnp.vstack([X.ravel(), Y.ravel()]).T
    cov_matrix = compute_covariance_matrix(S, phi1, phi2, phi12, rho12)
    L = jnp.linalg.cholesky(cov_matrix)

    N_POINTS = GRID_SIZE * GRID_SIZE
    key, subkey= jax.random.split(key)

    # Generate all random samples at once
    z = jax.random.normal(subkey, shape=(max_nr_replicates, 2 * N_POINTS))

    # Apply L to all replicates at once: L is (2*N_POINTS, 2*N_POINTS)
    samples = jnp.dot(z, L.T)

    # Split into W1 and W2
    W1 = samples[:, :N_POINTS]
    W2 = samples[:, N_POINTS:]


    # Laplace margins (norm.cdf can return exactly 0 or 1, hence the log-scale version)

    W1_trans = trans_laplace_stable(W1)
    W2_trans = trans_laplace_stable(W2)


    # Generate exponential random variables
    key, subkey = jax.random.split(key)
    exponentials =  jax.random.exponential(subkey, shape=(6, max_nr_replicates, 1))
    Ru0, Ru1, Ru2, Rl0, Rl1, Rl2 = exponentials

    # Compute constants
    const1 = alpha1 * (gamma1 * (du * Ru0 + (1 - du) * Ru1) - (1 - gamma1) * (dl * Rl0 + (1 - dl) * Rl1))
    const2 = alpha2 * (gamma2 * (du * Ru0 + (1 - du) * Ru2) - (1 - gamma2) * (dl * Rl0 + (1 - dl) * Rl2))

    X1 = (const1 + W1_trans).reshape(max_nr_replicates, GRID_SIZE, GRID_SIZE, 1)
    X2 = (const2 + W2_trans).reshape(max_nr_replicates, GRID_SIZE, GRID_SIZE, 1)

    # Apply marginal CDF transformation to get Uniform(0,1)
    U1 = Fxi(X1.squeeze(-1), du, dl, alpha1, gamma1)
    U2 = Fxi(X2.squeeze(-1), du, dl, alpha2, gamma2)

    # Then apply inverse normal CDF to get N(0,1)
    Z1 = norm.ppf(U1)
    Z2 = norm.ppf(U2)

    # Reshape back to original image format
    Z1 = Z1.reshape(max_nr_replicates, GRID_SIZE, GRID_SIZE, 1)
    Z2 = Z2.reshape(max_nr_replicates, GRID_SIZE, GRID_SIZE, 1)

    # Stack, reshape
    img = jnp.concatenate([Z1, Z2], axis=-1)

    # Random number of replicates
    key, subkey = jax.random.split(key)
    num_reps = jax.random.randint(subkey, (), min_nr_replicates, max_nr_replicates + 1)

    #  zero-out unused replicates: mask shape (max_nr_replicates, 1, 1, 1)
    mask = (jnp.arange(max_nr_replicates) < num_reps).reshape(-1,1,1,1)
    img = img * mask

    # reshape to (G, G, 2*max_nr_replicates)
    data = img.transpose(1,2,0,3).reshape(GRID_SIZE, GRID_SIZE, -1)

    return data

vec_simulator = jax.jit(jax.vmap(simulator, in_axes = (0, 0,None,None,None)),static_argnames = ('GRID_SIZE','min_nr_replicates','max_nr_replicates'))

if __name__ == '__main__':

    # Example usage
    import time
    def block(tree):
        return jax.tree_util.tree_map(lambda x: x.block_until_ready(), tree)

    key = jax.random.PRNGKey(91321999) # set seed
    vec_key = jax.random.split(key,64)
    min_nr_replicates = 400
    max_nr_replicates = 500
    GRID_SIZE = 16

    bounds_tuple =  ((0.1, 0.6), (0.1, 0.6), 0.01, (0.0, 1.0),  (0.0, 1.0), (0.0, 10.0),
      (0.0, 10.0),  (0.0, 1.0),   (0.0, 1.0))


    theta = sample_prior(key, bounds_tuple)
    vec_theta = vectorized_sample_prior(vec_key,bounds_tuple)


    # Run twice: the first call includes the compilation time
    t0 = time.time()
    y = simulator(theta, key, GRID_SIZE, min_nr_replicates, max_nr_replicates)
    block(y)
    t1 = time.time()

    print("Time:", t1 - t0)

    t0 = time.time()
    y = simulator(theta, key, GRID_SIZE,min_nr_replicates,  max_nr_replicates)
    block(y)
    t1 = time.time()

    print("Time:", t1 - t0)
    # Same for the batched simulator (similar time per call on a GPU)
    t0 = time.time()
    y = vec_simulator(vec_theta, vec_key, GRID_SIZE, min_nr_replicates , max_nr_replicates)
    block(y)
    t1 = time.time()

    print(jnp.isinf(y).sum())

    print("Time:", t1 - t0)

    t0 = time.time()
    y = vec_simulator(vec_theta, vec_key, GRID_SIZE, min_nr_replicates, max_nr_replicates)
    block(y)
    t1 = time.time()

    print("Time:", t1 - t0)
