import jax
import jax.numpy as jnp
from jax.nn import sigmoid
from jax.scipy.special import logit
from src.dataloaders.yan_model_simulation_script import sample_prior

jax.config.update("jax_enable_x64", True)


def constrained_to_unconstrained_yan(params, bounds_tuple):
    """
    Transform constrained parameters to unconstrained R^10.
    
    Args:
        params: [phi1, phi2, phi12, rho12, du, dl, alpha1, alpha2, gamma1, gamma2]
        bounds_dict: Dictionary with keys given by param names
                     Each value is a tuple (min, max), a number, or None 
    
    Returns:
        unconstrained_params: Array in R^10
    """
    
    EPS = 1e-14


    # parameters that are supported on (a,b) and have no other constraints
    # can be trivially mapped to unbounded space as follows
    # logit: (a, b) -> R via logit((x - a) / (b - a))
    
    # parameters that are constrained in terms of other parameter values
    # will first be mapped as a ratio to (0,1) and then to R
    
    phi1, phi2, phi12, rho12, du, dl, alpha1, alpha2, gamma1, gamma2 = params
    
    #phi1_min, phi1_max = bounds_dict['phi1']
    #phi2_min, phi2_max = bounds_dict['phi2']
    #phi12_min = bounds_dict['phi12']
    #du_min, du_max = bounds_dict['du']
    #dl_min, dl_max = bounds_dict['dl']
    #alpha1_min, alpha1_max = bounds_dict['alpha1']
    #alpha2_min, alpha2_max = bounds_dict['alpha2']
    #gamma1_min, gamma1_max = bounds_dict['gamma1']
    #gamma2_min, gamma2_max = bounds_dict['gamma2']
    (phi1_min, phi1_max), (phi2_min, phi2_max), phi12_min, (du_min, du_max), (dl_min, dl_max),\
        (alpha1_min, alpha1_max), (alpha2_min, alpha2_max), (gamma1_min, gamma1_max), (gamma2_min, gamma2_max) = bounds_tuple


    # Transform phi12 as a fraction of its maximum possible value
    # phi12 is in the interval [phi12_min, min(phi1, phi2)] by defining
    # r = (phi12 - phi12_min) / (min(phi1, phi2) - phi12_min) ∈ [0, 1]
    # and then map r to unbounded
    phi_min_current = jnp.minimum(phi1, phi2)
    r_phi12 = (phi12 - phi12_min) / (phi_min_current - phi12_min)
    r_phi12 = jnp.clip(r_phi12, EPS, 1 - EPS)
    u_phi12 = logit(r_phi12)
    
    # Again, transform rho12 as a fraction of its bounds
    # rho12 is in [-rho_bound, rho_bound] where rho_bound = phi12^2 / (phi1 * phi2)
    rho_bound = (phi12 ** 2) / (phi1 * phi2)
    # Map to [0, 1]: s = (rho12 + rho_bound) / (2 * rho_bound)
    s_rho12 = (rho12 + rho_bound) / (2 * rho_bound)
    s_rho12 = jnp.clip(s_rho12, EPS, 1 - EPS)
    u_rho12 = logit(s_rho12)
    
    # Transform remaining parameters independentl
    
    # Clip all normalized parameters to [EPS, 1-EPS] before logit
    phi1_norm = jnp.clip((phi1 - phi1_min) / (phi1_max - phi1_min), EPS, 1 - EPS)
    phi2_norm = jnp.clip((phi2 - phi2_min) / (phi2_max - phi2_min), EPS, 1 - EPS)
    du_norm = jnp.clip((du - du_min) / (du_max - du_min), EPS, 1 - EPS)
    dl_norm = jnp.clip((dl - dl_min) / (dl_max - dl_min), EPS, 1 - EPS)
    alpha1_norm = jnp.clip((alpha1 - alpha1_min) / (alpha1_max - alpha1_min), EPS, 1 - EPS)
    alpha2_norm = jnp.clip((alpha2 - alpha2_min) / (alpha2_max - alpha2_min), EPS, 1 - EPS)
    gamma1_norm = jnp.clip((gamma1 - gamma1_min) / (gamma1_max - gamma1_min), EPS, 1 - EPS)
    gamma2_norm = jnp.clip((gamma2 - gamma2_min) / (gamma2_max - gamma2_min), EPS, 1 - EPS)
    
    u_phi1 = logit(phi1_norm)
    u_phi2 = logit(phi2_norm)
    u_du = logit(du_norm)
    u_dl = logit(dl_norm)
    u_alpha1 = logit(alpha1_norm)
    u_alpha2 = logit(alpha2_norm)
    u_gamma1 = logit(gamma1_norm)
    u_gamma2 = logit(gamma2_norm)
    
    return jnp.array([u_phi1, u_phi2, u_phi12, u_rho12, u_du, u_dl, 
                      u_alpha1, u_alpha2, u_gamma1, u_gamma2])


def unconstrained_to_constrained_yan(unconstrained_params, bounds_tuple):
    """
    Transform unconstrained R^10 parameters back to constrained space.
    
    Args:
        unconstrained_params: Array in R^10
        bounds_dict: Dictionary with keys given by param names
                     Each value is a tuple (min, max), a number, or None
    
    Returns:
        constrained_params: [phi1, phi2, phi12, rho12, du, dl, alpha1, alpha2, gamma1, gamma2]
    """
    
    EPS = 1e-14

    
    # parameters that are supported on (a,b) and have no other constraints
    # are mapped back via sigmoid: R -> (0,1) then scale to (a,b)
    # x = a + (b - a) * sigmoid(u)
    
    # parameters that are constrained in terms of other parameter values
    # are first mapped to (0,1) via sigmoid, then scaled to their valid range
    
    u_phi1, u_phi2, u_phi12, u_rho12, u_du, u_dl, u_alpha1, u_alpha2, u_gamma1, u_gamma2 = unconstrained_params
    
    # Transform independent parameters back using sigmoid
    #phi1_min, phi1_max = bounds_dict['phi1']
    #phi2_min, phi2_max = bounds_dict['phi2']
    #phi12_min = bounds_dict['phi12']
    #du_min, du_max = bounds_dict['du']
    #dl_min, dl_max = bounds_dict['dl']
    #alpha1_min, alpha1_max = bounds_dict['alpha1']
    #alpha2_min, alpha2_max = bounds_dict['alpha2']
    #gamma1_min, gamma1_max = bounds_dict['gamma1']
    #gamma2_min, gamma2_max = bounds_dict['gamma2']
    (phi1_min, phi1_max), (phi2_min, phi2_max), phi12_min, (du_min, du_max), (dl_min, dl_max),\
        (alpha1_min, alpha1_max), (alpha2_min, alpha2_max), (gamma1_min, gamma1_max), (gamma2_min, gamma2_max) = bounds_tuple

    
    # phi1 = phi1_min + (phi1_max - phi1_min) * sigmoid(u_phi1)
    # phi2 = phi2_min + (phi2_max - phi2_min) * sigmoid(u_phi2)
    
    # phi1_norm = jnp.clip(sigmoid(u_phi1), EPS, 1 - EPS) # not used
    # phi2_norm = jnp.clip(sigmoid(u_phi2), EPS, 1 - EPS) # not used

    phi1_norm = jnp.clip(sigmoid(u_phi1), EPS, 1 - EPS)
    phi2_norm = jnp.clip(sigmoid(u_phi2), EPS, 1 - EPS)

    phi1 = phi1_min + (phi1_max - phi1_min) * phi1_norm
    phi2 = phi2_min + (phi2_max - phi2_min) * phi2_norm
    
    
    # Transform phi12 back
    # First get r ∈ (0,1) via sigmoid, then scale to [phi12_min, min(phi1, phi2)]
    phi_min_current = jnp.minimum(phi1, phi2)
    r_phi12 = jnp.clip(sigmoid(u_phi12), EPS, 1 - EPS)
    phi12 = phi12_min + r_phi12 * (phi_min_current - phi12_min)
    
    # Transform rho12 back
    # First get s ∈ (0,1) via sigmoid, then scale to [-rho_bound, rho_bound]
    rho_bound = (phi12 ** 2) / (phi1 * phi2)
    s_rho12 = jnp.clip(sigmoid(u_rho12), EPS, 1 - EPS)
    rho12 = -rho_bound + 2 * rho_bound * s_rho12
    
    # Transform remaining independent parameters back

    
    du_norm = jnp.clip(sigmoid(u_du), EPS, 1 - EPS)
    dl_norm = jnp.clip(sigmoid(u_dl), EPS, 1 - EPS)
    alpha1_norm = jnp.clip(sigmoid(u_alpha1), EPS, 1 - EPS)
    alpha2_norm = jnp.clip(sigmoid(u_alpha2), EPS, 1 - EPS)
    gamma1_norm = jnp.clip(sigmoid(u_gamma1), EPS, 1 - EPS)
    gamma2_norm = jnp.clip(sigmoid(u_gamma2), EPS, 1 - EPS)
    
    du = du_min + (du_max - du_min) * du_norm
    dl = dl_min + (dl_max - dl_min) * dl_norm
    alpha1 = alpha1_min + (alpha1_max - alpha1_min) * alpha1_norm
    alpha2 = alpha2_min + (alpha2_max - alpha2_min) * alpha2_norm
    gamma1 = gamma1_min + (gamma1_max - gamma1_min) * gamma1_norm
    gamma2 = gamma2_min + (gamma2_max - gamma2_min) * gamma2_norm
    
    return jnp.array([phi1, phi2, phi12, rho12, du, dl, alpha1, alpha2, gamma1, gamma2])

def constrained_to_unconstrained_du_dl(params, bounds_tuple):
    """
    Transform only du and dl from constrained to unconstrained space.
    
    Args:
        params: [du, dl] in constrained space
        bounds_tuple: Full bounds tuple (we extract du, dl bounds)
    
    Returns:
        unconstrained_params: [u_du, u_dl]
    """
    EPS = 1e-14
    
    du, dl = params[0], params[1]
    
    # Extract du, dl bounds (indices 3, 4 in full bounds_tuple)
    du_min, du_max = bounds_tuple[3]
    dl_min, dl_max = bounds_tuple[4]
    
    # Normalize to [0, 1]
    du_norm = jnp.clip((du - du_min) / (du_max - du_min), EPS, 1 - EPS)
    dl_norm = jnp.clip((dl - dl_min) / (dl_max - dl_min), EPS, 1 - EPS)
    
    # Apply logit
    u_du = jnp.log(du_norm / (1 - du_norm))
    u_dl = jnp.log(dl_norm / (1 - dl_norm))
    
    return jnp.array([u_du, u_dl])

def unconstrained_to_constrained_du_dl(theta_unconstrained, bounds_tuple):
    EPS = 1e-14
    
    u_du, u_dl = theta_unconstrained[0], theta_unconstrained[1]
    
    du_min, du_max = bounds_tuple[3]
    dl_min, dl_max = bounds_tuple[4]
    
    # Apply sigmoid with clipping (to match full function exactly)
    du_norm = jnp.clip(jax.nn.sigmoid(u_du), EPS, 1 - EPS)
    dl_norm = jnp.clip(jax.nn.sigmoid(u_dl), EPS, 1 - EPS)
    
    du = du_min + (du_max - du_min) * du_norm
    dl = dl_min + (dl_max - dl_min) * dl_norm
    
    return jnp.array([du, dl])

def constrained_to_unconstrained_gp(params, bounds_tuple):
    """
    Transform GP parameters (phi1, phi2, phi12, rho12) from constrained to unconstrained space.
    
    Args:
        params: [phi1, phi2, phi12, rho12] in constrained space
        bounds_tuple: Full bounds tuple (we extract phi1, phi2, phi12 bounds)
    
    Returns:
        unconstrained_params: [u_phi1, u_phi2, u_phi12, u_rho12]
    """
    EPS = 1e-14
    
    phi1, phi2, phi12, rho12 = params
    
    # Extract bounds from bounds_tuple
    # bounds_tuple = ((phi1_min, phi1_max), (phi2_min, phi2_max), phi12_min, ...)
    phi1_min, phi1_max = bounds_tuple[0]
    phi2_min, phi2_max = bounds_tuple[1]
    phi12_min = bounds_tuple[2]
    
    # Transform phi1, phi2 (independent parameters)
    phi1_norm = jnp.clip((phi1 - phi1_min) / (phi1_max - phi1_min), EPS, 1 - EPS)
    phi2_norm = jnp.clip((phi2 - phi2_min) / (phi2_max - phi2_min), EPS, 1 - EPS)
    
    u_phi1 = logit(phi1_norm)
    u_phi2 = logit(phi2_norm)
    
    # Transform phi12 as a fraction of its maximum possible value
    # phi12 ∈ [phi12_min, min(phi1, phi2)]
    phi_min_current = jnp.minimum(phi1, phi2)
    r_phi12 = (phi12 - phi12_min) / (phi_min_current - phi12_min)
    r_phi12 = jnp.clip(r_phi12, EPS, 1 - EPS)
    u_phi12 = logit(r_phi12)
    
    # Transform rho12 as a fraction of its bounds
    # rho12 ∈ [-rho_bound, rho_bound] where rho_bound = phi12² / (phi1 * phi2)
    rho_bound = (phi12 ** 2) / (phi1 * phi2)
    # Map to [0, 1]: s = (rho12 + rho_bound) / (2 * rho_bound)
    s_rho12 = (rho12 + rho_bound) / (2 * rho_bound)
    s_rho12 = jnp.clip(s_rho12, EPS, 1 - EPS)
    u_rho12 = logit(s_rho12)
    
    return jnp.array([u_phi1, u_phi2, u_phi12, u_rho12])


def unconstrained_to_constrained_gp(theta_unconstrained, bounds_tuple):
    """
    Transform GP parameters from unconstrained back to constrained space.
    
    Args:
        theta_unconstrained: [u_phi1, u_phi2, u_phi12, u_rho12]
        bounds_tuple: Full bounds tuple (we extract phi1, phi2, phi12 bounds)
    
    Returns:
        constrained_params: [phi1, phi2, phi12, rho12]
    """
    EPS = 1e-14
    
    u_phi1, u_phi2, u_phi12, u_rho12 = theta_unconstrained
    
    # Extract bounds from bounds_tuple
    phi1_min, phi1_max = bounds_tuple[0]
    phi2_min, phi2_max = bounds_tuple[1]
    phi12_min = bounds_tuple[2]
    
    # Transform phi1, phi2 back (independent parameters)
    phi1_norm = jnp.clip(sigmoid(u_phi1), EPS, 1 - EPS)
    phi2_norm = jnp.clip(sigmoid(u_phi2), EPS, 1 - EPS)
    
    phi1 = phi1_min + (phi1_max - phi1_min) * phi1_norm
    phi2 = phi2_min + (phi2_max - phi2_min) * phi2_norm
    
    # Transform phi12 back
    # First get r ∈ (0,1) via sigmoid, then scale to [phi12_min, min(phi1, phi2)]
    phi_min_current = jnp.minimum(phi1, phi2)
    r_phi12 = jnp.clip(sigmoid(u_phi12), EPS, 1 - EPS)
    phi12 = phi12_min + r_phi12 * (phi_min_current - phi12_min)
    
    # Transform rho12 back
    # First get s ∈ (0,1) via sigmoid, then scale to [-rho_bound, rho_bound]
    rho_bound = (phi12 ** 2) / (phi1 * phi2)
    s_rho12 = jnp.clip(sigmoid(u_rho12), EPS, 1 - EPS)
    rho12 = -rho_bound + 2 * rho_bound * s_rho12
    
    return jnp.array([phi1, phi2, phi12, rho12])
    
if __name__ == '__main__':

    #BOUNDS_TUPLE = (
    #    ('phi1', (0.1, 0.6)),
    #    ('phi2', (0.1, 0.6)),
    #    ('phi12', 0.01),
    #    ('du', (0.0, 1.0)),
    #    ('dl', (0.0, 1.0)),
    #    ('alpha1', (0.0, 10.0)),
    #    ('alpha2', (0.0, 10.0)),
    #    ('gamma1', (0.0, 1.0)),
    #    ('gamma2', (0.0, 1.0)),
    #)
        
    key = jax.random.PRNGKey(34412)
    BOUNDS_TUPLE = ((0.1, 0.6), (0.1, 0.6), 0.01, (0.0, 1.0),  (0.0, 1.0), (0.0, 10.0),
     (0.0, 10.0),  (0.0, 1.0),   (0.0, 1.0))
   
    
    # Test the transformation

    # Sample from prior
    params = sample_prior(key,BOUNDS_TUPLE)
        
    # Transform to unconstrained
    unconstrained = constrained_to_unconstrained_yan(params, BOUNDS_TUPLE)
        
    # Transform back
    reconstructed = unconstrained_to_constrained_yan(unconstrained, BOUNDS_TUPLE)
        
    # Check if bijection holds
    error = jnp.max(jnp.abs(params - reconstructed))
    print(error)
    
