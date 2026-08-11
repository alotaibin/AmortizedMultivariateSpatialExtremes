# -*- coding: utf-8 -*-
"""
Created on Tue Nov 18 00:39:45 2025

@author: leonted
"""
import jax
import jax.numpy as jnp
import numpy as np
import bayesflow as bf
from src.dataloaders.yan_model_simulation_script import vec_simulator as vec_yan_simulator
from src.dataloaders.yan_model_simulation_script import vectorized_sample_prior 
from src.utils.transform_bounded_to_unbounded_and_reverse import constrained_to_unconstrained_yan
jax.config.update("jax_enable_x64", True)
from src.dataloaders.gp_model_simulation_script import (
    vec_simulator as vec_gp_simulator,
    vectorized_sample_prior as vectorized_sample_prior_gp
)

#vmapped_constrained_to_unconstrained_yan =  jax.jit(jax.vmap(constrained_to_unconstrained_yan, in_axes=(0, None)),
#                                                    static_argnames=('bounds_tuple',))
vmapped_constrained_to_unconstrained_yan =  jax.vmap(constrained_to_unconstrained_yan, in_axes=(0, None))
                                                    

   
    
#### HACK to use jax pseudorandomn numbers in bayesflow #### 
class KeyManager:
    def __init__(self, master_key):
        self.master_key = master_key

    def next(self, n=1):
        # Convert batch_shape tuple → integer
        if isinstance(n, tuple):
            if len(n) != 1:
                raise ValueError(f"Expected batch_shape=(N,), got {n}")
            n = n[0]

        # Split keys
        self.master_key, *subkeys = jax.random.split(self.master_key, n + 1)
        return jnp.stack(subkeys)


def get_bf_simulator(config_file, train_only_dl_du=False):
    """
    Returns a BayesFlow 2.0 compatible simulator
    
    Args:
        train_only_dl_du: If True AND model_type='yan', train only du, dl (Yan marginals)
    
    Model types:
        - 'yan': Full Yan model (10 params) or du/dl subset (2 params)
        - 'gp': GP-only model (4 params: phi1, phi2, phi12, rho12)
    """
    
    model_config = config_file['model_config']
    simulation_config = config_file['simulation_config']
    
    model_type = model_config['model_type']
    GRID_SIZE = simulation_config['GRID_SIZE']
    MAX_nr_replicates = simulation_config['MAX_nr_replicates']
    MIN_nr_replicates = simulation_config['MIN_nr_replicates']
    
    # Key managers
    prior_key_manager = KeyManager(jax.random.PRNGKey(config_file['prng_key']))
    likelihood_key_manager = KeyManager(jax.random.PRNGKey(config_file['prng_key'] + 1000))
    
    # =====================================================================
    # MODEL TYPE 1: GP-only (4 parameters)
    # =====================================================================
    if model_type == 'gp':
        print("[SIMULATOR] Model type: GP (phi1, phi2, phi12, rho12)")
        
        bounds_list = config_file['model_config']['bounds_list']
        
        # Extract GP bounds (first 3 entries in bounds_list)
        phi1_bounds = bounds_list[0][1]  # [0.1, 10]
        phi2_bounds = bounds_list[1][1]  # [0.1, 10]
        phi12_min = bounds_list[2][1]    # 0.01
        
        # Convert lists to tuples (JAX jit requires hashable static args)
        phi1_bounds_tuple = tuple(phi1_bounds) if isinstance(phi1_bounds, list) else phi1_bounds
        phi2_bounds_tuple = tuple(phi2_bounds) if isinstance(phi2_bounds, list) else phi2_bounds
        gp_bounds_tuple = (phi1_bounds_tuple, phi2_bounds_tuple, phi12_min)
        
        def batched_gp_sampler(batch_shape):
            batch_size = batch_shape[0]
            
            while True:
                prior_keys = prior_key_manager.next(batch_size)
                likelihood_keys = likelihood_key_manager.next(batch_size)
                
                # Sample GP parameters
                vec_params = vectorized_sample_prior_gp(jnp.array(prior_keys), gp_bounds_tuple)
                
                # Generate data using GP simulator
                data = vec_gp_simulator(
                    vec_params, 
                    jnp.array(likelihood_keys), 
                    GRID_SIZE, 
                    MIN_nr_replicates, 
                    MAX_nr_replicates
                )
                
                x = np.array(data)
                
                if np.isnan(x).any() or np.isinf(x).any():
                    print("[SIM] Bad sample detected → resampling...")
                    continue
                
                break
            
            # Transform to unconstrained space
            from src.utils.transform_bounded_to_unbounded_and_reverse import (
                constrained_to_unconstrained_gp
            )
            
            # Need full bounds tuple for transformation
            full_bounds_list = config_file['model_config']['bounds_list']
            full_bounds_tuple = tuple(tuple(v) if isinstance(v, list) else v for _, v in full_bounds_list)
            
            vmapped_transform = jax.jit(jax.vmap(
                constrained_to_unconstrained_gp, in_axes=(0, None)
            ))
            
            transformed_theta = vmapped_transform(vec_params, full_bounds_tuple)
            
            return {'theta': np.array(transformed_theta), 'x': np.array(data)}
        
        return bf.simulators.LambdaSimulator(batched_gp_sampler, is_batched=True)
    
    # =====================================================================
    # MODEL TYPE 2: Yan model (10 params or 2 params if train_only_dl_du)
    # =====================================================================
    elif model_type == 'yan':
        if train_only_dl_du:
            print("[SIMULATOR] Model type: Yan (du, dl only)")
        else:
            print("[SIMULATOR] Model type: Yan (all 10 parameters)")
        
        bounds_list = config_file['model_config']['bounds_list']
        
        # Validate
        expected = ['phi1', 'phi2', 'phi12', 'du', 'dl', 'alpha1', 'alpha2', 'gamma1', 'gamma2']
        assert [k for k, _ in bounds_list] == expected, f"Key order mismatch!"
        
        bounds_tuple = tuple(tuple(v) if isinstance(v, list) else v for _, v in bounds_list)
        
        def batched_yan_sampler(batch_shape):
            batch_size = batch_shape[0]
            
            while True:
                prior_keys = prior_key_manager.next(batch_size)
                likelihood_keys = likelihood_key_manager.next(batch_size)
                
                vec_params = vectorized_sample_prior(jnp.array(prior_keys), bounds_tuple)
                data = vec_yan_simulator(
                    vec_params, 
                    jnp.array(likelihood_keys), 
                    GRID_SIZE,
                    MIN_nr_replicates, 
                    MAX_nr_replicates
                )
                
                x = np.array(data)
                
                if np.isnan(x).any() or np.isinf(x).any():
                    print("[SIM] Bad sample detected → resampling...")
                    continue
                
                break
            
            # Transform to unconstrained space
            transformed_theta = vmapped_constrained_to_unconstrained_yan(vec_params, bounds_tuple)
            
            # Extract subset if training only du, dl
            if train_only_dl_du:
                theta_subset = np.array(transformed_theta)[:, 4:6]
                return {'theta': theta_subset, 'x': np.array(data)}
            else:
                return {'theta': np.array(transformed_theta), 'x': np.array(data)}
        
        return bf.simulators.LambdaSimulator(batched_yan_sampler, is_batched=True)
    
    else:
        raise ValueError(f'Unknown model_type: {model_type}. Use "yan" or "gp".')

# def get_bf_simulator(config_file, train_only_dl_du=False):
#     """
#     Returns a BayesFlow 2.0 compatible simulator using BATCHED functions
    
#     Args:
#         train_only_dl_du: If True, only return dl and du parameters (indices 4, 5)
#     """
#     model_config = config_file['model_config']
#     simulation_config = config_file['simulation_config']
#     bounds_list = config_file['model_config']['bounds_list']
    
#     model_name = model_config['model_type']
#     parameter_names = model_config['parameter_names']
#     GRID_SIZE = simulation_config['GRID_SIZE']
#     MAX_nr_replicates = simulation_config['MAX_nr_replicates']
#     MIN_nr_replicates = simulation_config['MIN_nr_replicates']

#     # Key managers
#     prior_key_manager = KeyManager(jax.random.PRNGKey(config_file['prng_key']))
#     likelihood_key_manager = KeyManager(jax.random.PRNGKey(config_file['prng_key'] + 1000))
    

#     if model_name == 'yan':
        
#         # Validate
#         expected = ['phi1', 'phi2', 'phi12', 'du', 'dl', 'alpha1', 'alpha2', 'gamma1', 'gamma2']
#         assert [k for k, _ in bounds_list] == expected, f"Key order mismatch! Got: {[k for k, _ in bounds_list]}"
#         bounds_tuple = tuple(tuple(v) if isinstance(v, list) else v for _, v in bounds_list)


#         def batched_bf_sampler(batch_shape):
#             batch_size = batch_shape[0]

#             while True:
#                 prior_keys = prior_key_manager.next(batch_size)
#                 likelihood_keys = likelihood_key_manager.next(batch_size)
            
#                 vec_params = vectorized_sample_prior(jnp.array(prior_keys), bounds_tuple)            
#                 data = vec_yan_simulator(vec_params, jnp.array(likelihood_keys), GRID_SIZE, 
#                                      MIN_nr_replicates, MAX_nr_replicates)
            
#                 x = np.array(data)
            
#                 if np.isnan(x).any() or np.isinf(x).any():
#                     print("[SIM] Bad sample detected → resampling...")
#                     bad_mask = np.isnan(x).any(axis=(1,2,3)) | np.isinf(x).any(axis=(1,2,3))
#                     print(" Bad θ detected at indices:", np.where(bad_mask)[0])
#                     print(" Bad θ values:\n", np.array(vec_params)[bad_mask])
#                     continue

#                 break

#             # Transform to unconstrained space
#             transformed_theta = vmapped_constrained_to_unconstrained_yan(vec_params, bounds_tuple)     
            
#             # Extract only dl, du if requested (indices 4th, 5th)
#             if train_only_dl_du:
#                 theta_subset = np.array(transformed_theta)[:, 4:6]  # Shape: (batch_size, 2)
#                 return {'theta': theta_subset, 'x': np.array(data)}
#             else:
#                 return {'theta': np.array(transformed_theta), 'x': np.array(data)}

              
#     elif model_name == 'GP':
#         raise NotImplementedError('GP model not yet implemented')
              
#     else:
#         raise ValueError(f'Model {model_name} not implemented')
                  
#     return bf.simulators.LambdaSimulator(batched_bf_sampler, is_batched=True)



# -----------------
# USAGE EXAMPLE
# -----------------
if __name__ == '__main__':
    import bayesflow as bf
    
    # Your config
    config = {
        'model_config': {
            'model_type': 'yan',
            'parameter_names': ['phi1', 'phi2', 'phi12', 'rho12', 'du', 'dl', 
                               'alpha1', 'alpha2', 'gamma1', 'gamma2'],
            'bounds_list': [
                ['phi1', [0.1, 0.6]],
                ['phi2', [0.1, 0.6]],
                ['phi12', 0.01],
                ['du', [0.01, 1.0]],
                ['dl', [0.01, 1.0]],
                ['alpha1', [0.01, 10.0]],
                ['alpha2', [0.01, 10.0]],
                ['gamma1', [0.01, 0.99]],
                ['gamma2', [0.01, 0.99]]
            ]
        },
        'simulation_config': {
            'GRID_SIZE': 16,
            'MIN_nr_replicates': 250,
            'MAX_nr_replicates': 500
        },
        'prng_key': 42
    }
    # Get the generative model
    bf_simulator = get_bf_simulator(config)
    
    # Sample a batch - now using VECTORIZED operations!
    batch_size = 640
    bf_simulator.sample(batch_size)
    #batch_size, griud_size,grid_size, num_replicates