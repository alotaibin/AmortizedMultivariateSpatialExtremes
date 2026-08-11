# src/utils/evaluation.py
# Central evaluation utilities for BayesFlow v2 Yan model (JAX backend)

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import bayesflow as bf
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import shutil
import yaml



from src.dataloaders.yan_model_simulation_script import vec_simulator as yan_simulator
from src.utils.plot_posteriors import plot_all_posteriors
from src.utils.transform_bounded_to_unbounded_and_reverse import (
    unconstrained_to_constrained_yan,
    unconstrained_to_constrained_du_dl,
    constrained_to_unconstrained_du_dl
)
from src.dataloaders.yan_model_simulation_script import vectorized_sample_prior
from src.utils.bayesflow_diagnostics_functions import create_bayesflow_diagnostics_robust


# Add these imports after the Yan imports (around line 20):
from src.dataloaders.gp_model_simulation_script import (
    vec_simulator as gp_simulator,
    vectorized_sample_prior as vectorized_sample_prior_gp
)
from src.utils.transform_bounded_to_unbounded_and_reverse import (
    unconstrained_to_constrained_yan,
    unconstrained_to_constrained_du_dl,
    constrained_to_unconstrained_du_dl,
    unconstrained_to_constrained_gp,  # NEW!
    constrained_to_unconstrained_gp    # NEW!
)


# vmapped full Yan transformations 
vmapped_unconstrained_to_constrained_yan = jax.jit(
    jax.vmap(unconstrained_to_constrained_yan, in_axes=(0, None))
)

# vmapped Yan_only deltas  transformations 
vmapped_unconstrained_to_constrained_du_dl = jax.jit(
    jax.vmap(unconstrained_to_constrained_du_dl, in_axes=(0, None))
)

vmapped_constrained_to_unconstrained_du_dl = jax.jit(
    jax.vmap(constrained_to_unconstrained_du_dl, in_axes=(0, None))
)

# vmapped GP transformations 
vmapped_unconstrained_to_constrained_gp = jax.jit(
    jax.vmap(unconstrained_to_constrained_gp, in_axes=(0, None))
)

vmapped_constrained_to_unconstrained_gp = jax.jit(
    jax.vmap(constrained_to_unconstrained_gp, in_axes=(0, None))
)

# ---------------------------------------------------------------------
# 0. Directory helper
# ---------------------------------------------------------------------
def get_output_dirs(base_dir="output"):
    """
    Create and return (model_dir, results_dir, plots_dir) under base_dir.
    Structure:
        output/
          models/
          results/
          plots/
    """
    model_dir = os.path.join(base_dir, "models")
    results_dir = os.path.join(base_dir, "results")
    plots_dir = os.path.join(base_dir, "plots")

    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    return model_dir, results_dir, plots_dir


# ---------------------------------------------------------------------
# NaN Filter Function
# ---------------------------------------------------------------------
def filter_nans_from_posteriors(posteriors_dict, verbose=True):
    """
    Filter NaN/Inf from posteriors before metrics.
    Includes NaN percentage monitoring to diagnose numerical issues.
    """
    posteriors_cleaned = {}
    
    for dataset_name, samples in posteriors_dict.items():
        samples_clean = np.array(samples, copy=True)
        nan_mask = np.isnan(samples_clean)
        inf_mask = np.isinf(samples_clean)
        nan_count = nan_mask.sum()
        inf_count = inf_mask.sum()
        
        # Calculate NaN percentage
        nan_percentage = (nan_count / samples_clean.size) * 100
        
        if nan_count > 0 or inf_count > 0:
            if verbose:
                print(f"\n[NAN-CHECK] {dataset_name}:")
                print(f"  Total NaN values: {nan_count}")
                print(f"  Total Inf values: {inf_count}")
                
                # NEW: NaN Health Check
                if nan_percentage > 5:
                    print(f"⚠️  WARNING: {nan_percentage:.2f}% of samples are NaN!")
                    print(f"     Consider checking your parameter bounds")
                    print(f"     Extremely high NaN rate suggests numerical instability")
                elif nan_percentage > 1:
                    print(f"ℹ️  {nan_percentage:.2f}% NaN (normal for extreme phi values)")
                    print(f"     Filter will handle this")
                else:
                    print(f"✓ {nan_percentage:.4f}% NaN (very clean)")
            
            n_params = samples_clean.shape[-1]
            for p_idx in range(n_params):
                param_data = samples_clean[:, :, p_idx]
                param_nan = np.isnan(param_data).sum()
                param_inf = np.isinf(param_data).sum()
                
                if param_nan > 0 or param_inf > 0:
                    if verbose:
                        print(f"  Parameter {p_idx}: {param_nan} NaNs, {param_inf} Infs")
                    
                    valid_mask = ~(np.isnan(param_data) | np.isinf(param_data))
                    valid_values = param_data[valid_mask]
                    
                    if len(valid_values) > 0:
                        replacement = np.median(valid_values)
                        param_data[~valid_mask] = replacement
                        if verbose:
                            print(f"    → Replaced with median = {replacement:.6f}")
                    else:
                        param_data[~valid_mask] = 0.0
                        if verbose:
                            print(f"    → NO valid values! Using 0.0 (extreme fallback)")
        else:
            if verbose:
                print(f"[NAN-CHECK] {dataset_name}: ✓ No NaN/Inf detected (0% NaN)")
        
        posteriors_cleaned[dataset_name] = samples_clean
    
    return posteriors_cleaned

# ---------------------------------------------------------------------
# 1. Save trained BF2 model
# ---------------------------------------------------------------------
def save_model(approximator, model_dir, model_name="Yan_BF2"):
    """
    Save the trained ContinuousApproximator as a .keras file.
    """
    os.makedirs(model_dir, exist_ok=True)
    out_path = os.path.join(model_dir, f"{model_name}.keras")
    approximator.save(out_path)
    print(f"[SAVE] Model saved → {out_path}")
    return out_path


# ---------------------------------------------------------------------
# 2. Save training loss curve
# ---------------------------------------------------------------------
def save_training_loss(history, plots_dir, drop_first=5000, ma_window=100):
    """
    Save:
      i) raw loss values
      ii) original BayesFlow loss plot
      iii) moving-average plot (with accurate x-axis)
    """

    os.makedirs(plots_dir, exist_ok=True)

    # i) Save raw losses
    losses = np.array(history.history["loss"])
    raw_loss_path = os.path.join(plots_dir, "raw_losses.npy")
    np.save(raw_loss_path, losses)
    print(f"[SAVE] Raw loss values → {raw_loss_path}")

    # ii) Original BayesFlow loss plot
    fig = bf.diagnostics.plots.loss(history=history)
    out_path = os.path.join(plots_dir, "training_loss.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[SAVE] Original training loss plot → {out_path}")

    # iii) Moving Average (if enough data)

    required_len = drop_first + ma_window

    if len(losses) > required_len:

        # Trim early values
        trimmed = losses[drop_first:]

        # Compute moving average
        kernel = np.ones(ma_window) / ma_window
        moving_avg = np.convolve(trimmed, kernel, mode="valid")
        start_iter = drop_first + (ma_window - 1)
        x_vals = np.arange(start_iter, start_iter + len(moving_avg))

        # Plot
        plt.figure(figsize=(10, 5))
        plt.plot(x_vals, moving_avg, label=f"Moving Avg (window={ma_window})")
        plt.title(f"Smoothed Training Loss (after discarding first {drop_first})")
        plt.xlabel("Iteration")
        plt.ylabel("Loss")
        plt.legend()

        ma_plot_path = os.path.join(plots_dir, "training_loss_moving_avg.png")
        plt.savefig(ma_plot_path, dpi=300)
        plt.close()
        print(f"[SAVE] Moving-average smoothed loss plot → {ma_plot_path}")

        # Save smoothed values
        ma_values_path = os.path.join(plots_dir, "smoothed_losses.npy")
        np.save(ma_values_path, moving_avg)
        print(f"[SAVE] Smoothed loss values → {ma_values_path}")

    else:
        print(f"[SKIP] Not enough data to compute moving average. "
              f"Need > {required_len}, got {len(losses)}.")
        ma_plot_path = None
        ma_values_path = None

    return {
        "raw_loss_file": raw_loss_path,
        "original_plot": out_path,
        "smoothed_plot": ma_plot_path,
        "smoothed_values": ma_values_path,
    }



# ---------------------------------------------------------------------
# 3. Random-R test data using BF2 simulator
# ---------------------------------------------------------------------
# def simulate_randomR(simulator, n_test, config_file=None, train_only_dl_du=False):
#     """
#     Use the BayesFlow LambdaSimulator to generate test data with random replicates.
    
#     If train_only_dl_du=True:
#         - Sample full 10 params using vectorized_sample_prior
#         - Generate X using full params
#         - Return only du, dl (indices 4, 5) as true_params
    
#     Returns:
#         true_params: (n_test, 2) if train_only_dl_du else (n_test, 10)
#         Xrand: (n_test, G, G, 2 * MAX_nr_replicates)
#         true_params_full: (n_test, 10) - always return full params for simulation
#     """
#     if train_only_dl_du and config_file is not None:
#         # Sample full 10 parameters directly in CONSTRAINED space
#         bounds_list = config_file["model_config"]["bounds_list"]
#         bounds_tuple = tuple(tuple(v) if isinstance(v, list) else v for _, v in bounds_list)
        
#         GRID_SIZE = config_file["simulation_config"]["GRID_SIZE"]
#         MIN_nr_reps = config_file["simulation_config"]["MIN_nr_replicates"]
#         MAX_nr_reps = config_file["simulation_config"]["MAX_nr_replicates"]
        
#         # Generate keys and sample full params
#         key = jax.random.PRNGKey(42)  # Or use config seed
#         keys = jax.random.split(key, n_test)
        
#         # Sample full 10 parameters (constrained space)
#         true_params_full = np.array(
#             vectorized_sample_prior(keys, bounds_tuple)
#         )  # Shape: (n_test, 10)
        
#         # Generate X using full params
#         Xrand = np.array(
#             yan_simulator(
#                 jnp.array(true_params_full),
#                 keys,
#                 GRID_SIZE,
#                 MIN_nr_reps,
#                 MAX_nr_reps
#             )
#         )
        
#         # Extract only du, dl (indices 4, 5)
#         true_params_subset = true_params_full[:, 4:6]  # Shape: (n_test, 2)
        
#         print(f"[EVAL] true_params_subset shape (du, dl): {true_params_subset.shape}")
#         print(f"[EVAL] true_params_full shape: {true_params_full.shape}")
#         print(f"[EVAL] Xrand shape: {Xrand.shape}")
        
#         return true_params_subset, Xrand, true_params_full
    
#     else:
#         # Standard case: use simulator
#         sim_data = simulator.sample(n_test)
#         true_params = np.array(sim_data["theta"])
#         Xrand = np.array(sim_data["x"])
        
#         print(f"[EVAL] true_params shape: {true_params.shape}")
#         print(f"[EVAL] Xrand shape: {Xrand.shape}")
        
#         return true_params, Xrand, true_params


# ---------------------------------------------------------------------
# 3. Random-R test data using BF2 simulator (WITH BATCHING)
# ---------------------------------------------------------------------
# def simulate_randomR(simulator, n_test, config_file=None, train_only_dl_du=False, batch_size=100):
#     """
#     Use the BayesFlow LambdaSimulator to generate test data with random replicates.
#     NOW WITH BATCHING to avoid OOM for large replicates.
    
#     Parameters
#     ----------
#     batch_size : int
#         Number of samples to generate at once (default: 100)
#     """
    
#     print(f"[SIMULATE] Generating {n_test} test samples in batches of {batch_size}...")
    
#     if train_only_dl_du and config_file is not None:
#         # Sample full 10 parameters directly in CONSTRAINED space
#         bounds_list = config_file["model_config"]["bounds_list"]
#         bounds_tuple = tuple(tuple(v) if isinstance(v, list) else v for _, v in bounds_list)
        
#         GRID_SIZE = config_file["simulation_config"]["GRID_SIZE"]
#         MIN_nr_reps = config_file["simulation_config"]["MIN_nr_replicates"]
#         MAX_nr_reps = config_file["simulation_config"]["MAX_nr_replicates"]
        
#         print(f"[SIMULATE] Mode: du, dl only | R ~ Uniform({MIN_nr_reps}, {MAX_nr_reps})")
        
#         # Generate in batches to avoid OOM
#         all_params_full = []
#         all_params_subset = []
#         all_Xrand = []
        
#         key = jax.random.PRNGKey(42)
        
#         for i in range(0, n_test, batch_size):
#             batch_n = min(batch_size, n_test - i)
#             batch_num = (i // batch_size) + 1
#             total_batches = (n_test - 1) // batch_size + 1
            
#             print(f"[SIMULATE] Batch {batch_num}/{total_batches}: Generating {batch_n} samples...")
            
#             # Generate keys for this batch
#             key, subkey = jax.random.split(key)
#             batch_keys = jax.random.split(subkey, batch_n)
            
#             # Sample full 10 parameters (constrained space)
#             batch_params_full = np.array(
#                 vectorized_sample_prior(batch_keys, bounds_tuple)
#             )
            
#             # Generate X using full params
#             batch_X = np.array(
#                 yan_simulator(
#                     jnp.array(batch_params_full),
#                     batch_keys,
#                     GRID_SIZE,
#                     MIN_nr_reps,
#                     MAX_nr_reps
#                 )
#             )
            
#             # Extract only du, dl (indices 4, 5)
#             batch_params_subset = batch_params_full[:, 4:6]
            
#             all_params_full.append(batch_params_full)
#             all_params_subset.append(batch_params_subset)
#             all_Xrand.append(batch_X)
            
#             print(f"[SIMULATE] ✓ Batch {batch_num}/{total_batches} complete | X shape: {batch_X.shape}")
        
#         # Concatenate all batches
#         true_params_full = np.vstack(all_params_full)
#         true_params_subset = np.vstack(all_params_subset)
#         Xrand = np.vstack(all_Xrand)
        
#         print(f"[SIMULATE] ✓ All batches complete!")
#         print(f"[SIMULATE] true_params_subset (du, dl): {true_params_subset.shape}")
#         print(f"[SIMULATE] true_params_full: {true_params_full.shape}")
#         print(f"[SIMULATE] Xrand: {Xrand.shape}")
        
#         return true_params_subset, Xrand, true_params_full
    
#     else:
#         # Standard case: full parameters with batching
#         print(f"[SIMULATE] Mode: all parameters")
        
#         all_theta = []
#         all_X = []
        
#         for i in range(0, n_test, batch_size):
#             batch_n = min(batch_size, n_test - i)
#             batch_num = (i // batch_size) + 1
#             total_batches = (n_test - 1) // batch_size + 1
            
#             print(f"[SIMULATE] Batch {batch_num}/{total_batches}: Generating {batch_n} samples...")
            
#             sim_data = simulator.sample(batch_n)  # ← Generate small batch
#             batch_theta = np.array(sim_data["theta"])
#             batch_X = np.array(sim_data["x"])
            
#             all_theta.append(batch_theta)
#             all_X.append(batch_X)
            
#             print(f"[SIMULATE] ✓ Batch {batch_num}/{total_batches} complete | X shape: {batch_X.shape}")
        
#         true_params = np.vstack(all_theta)
#         Xrand = np.vstack(all_X)
        
#         print(f"[SIMULATE] ✓ All batches complete!")
#         print(f"[SIMULATE] true_params: {true_params.shape}")
#         print(f"[SIMULATE] Xrand: {Xrand.shape}")
        
#         return true_params, Xrand, true_params
def simulate_randomR(simulator, n_test, config_file=None, train_only_dl_du=False, batch_size=100):
    """
    Use the BayesFlow LambdaSimulator to generate test data with random replicates.
    NOW WITH BATCHING to avoid OOM for large replicates.
    
    Supports 3 modes:
    - Yan full (10 params)
    - Yan du/dl only (2 params)
    - GP (4 params)
    """
    
    print(f"[SIMULATE] Generating {n_test} test samples in batches of {batch_size}...")
    
    model_type = config_file["model_config"]["model_type"]
    
    # =====================================================================
    # MODE 1: GP model (4 parameters)
    # =====================================================================
    if model_type == 'gp':
        print(f"[SIMULATE] Mode: GP (phi1, phi2, phi12, rho12)")
        
        bounds_list = config_file["model_config"]["bounds_list"]
        GRID_SIZE = config_file["simulation_config"]["GRID_SIZE"]
        MIN_nr_reps = config_file["simulation_config"]["MIN_nr_replicates"]
        MAX_nr_reps = config_file["simulation_config"]["MAX_nr_replicates"]
        
        # Extract GP bounds 
        gp_bounds_tuple = tuple(
            tuple(v) if isinstance(v, list) else v 
            for _, v in bounds_list[:3]
        )
        
        # Generate in batches
        all_params = []
        all_Xrand = []
        
        key = jax.random.PRNGKey(42)
        
        for i in range(0, n_test, batch_size):
            batch_n = min(batch_size, n_test - i)
            batch_num = (i // batch_size) + 1
            total_batches = (n_test - 1) // batch_size + 1
            
            print(f"[SIMULATE] Batch {batch_num}/{total_batches}: Generating {batch_n} samples...")
            
            # Generate keys
            key, subkey = jax.random.split(key)
            batch_keys = jax.random.split(subkey, batch_n)
            
            # Sample GP parameters (constrained space)
            batch_params = np.array(
                vectorized_sample_prior_gp(batch_keys, gp_bounds_tuple)
            )  # Shape: (batch_n, 4)
            
            # Generate X using GP simulator
            batch_X = np.array(
                gp_simulator(
                    jnp.array(batch_params),
                    batch_keys,
                    GRID_SIZE,
                    MIN_nr_reps,
                    MAX_nr_reps
                )
            )
            
            all_params.append(batch_params)
            all_Xrand.append(batch_X)
            
            print(f"[SIMULATE] ✓ Batch {batch_num}/{total_batches} complete | X shape: {batch_X.shape}")
        
        # Concatenate all batches
        true_params_gp = np.vstack(all_params)  # (n_test, 4) CONSTRAINED
        Xrand = np.vstack(all_Xrand)
        
        print(f"[SIMULATE] ✓ All batches complete!")
        print(f"[SIMULATE] true_params_gp: {true_params_gp.shape}")
        print(f"[SIMULATE] Xrand: {Xrand.shape}")
        
        return true_params_gp, Xrand, true_params_gp
    
    # =====================================================================
    # MODE 2: Yan model - du/dl only
    # =====================================================================
    elif train_only_dl_du and config_file is not None:
        print(f"[SIMULATE] Mode: Yan (du, dl only)")
        
        bounds_list = config_file["model_config"]["bounds_list"]
        bounds_tuple = tuple(tuple(v) if isinstance(v, list) else v for _, v in bounds_list)
        
        GRID_SIZE = config_file["simulation_config"]["GRID_SIZE"]
        MIN_nr_reps = config_file["simulation_config"]["MIN_nr_replicates"]
        MAX_nr_reps = config_file["simulation_config"]["MAX_nr_replicates"]
        
        # Generate in batches
        all_params_full = []
        all_params_subset = []
        all_Xrand = []
        
        key = jax.random.PRNGKey(42)
        
        for i in range(0, n_test, batch_size):
            batch_n = min(batch_size, n_test - i)
            batch_num = (i // batch_size) + 1
            total_batches = (n_test - 1) // batch_size + 1
            
            print(f"[SIMULATE] Batch {batch_num}/{total_batches}: Generating {batch_n} samples...")
            
            key, subkey = jax.random.split(key)
            batch_keys = jax.random.split(subkey, batch_n)
            
            # Sample full 10 parameters (constrained)
            batch_params_full = np.array(
                vectorized_sample_prior(batch_keys, bounds_tuple)
            )
            
            # Generate X using Yan simulator
            batch_X = np.array(
                yan_simulator(
                    jnp.array(batch_params_full),
                    batch_keys,
                    GRID_SIZE,
                    MIN_nr_reps,
                    MAX_nr_reps
                )
            )
            
            # Extract du, dl (indices 4, 5)
            batch_params_subset = batch_params_full[:, 4:6]
            
            all_params_full.append(batch_params_full)
            all_params_subset.append(batch_params_subset)
            all_Xrand.append(batch_X)
            
            print(f"[SIMULATE] ✓ Batch {batch_num}/{total_batches} complete")
        
        true_params_full = np.vstack(all_params_full)
        true_params_subset = np.vstack(all_params_subset)
        Xrand = np.vstack(all_Xrand)
        
        print(f"[SIMULATE] ✓ All batches complete!")
        print(f"[SIMULATE] true_params_subset (du, dl): {true_params_subset.shape}")
        print(f"[SIMULATE] true_params_full: {true_params_full.shape}")
        
        return true_params_subset, Xrand, true_params_full
    
    # =====================================================================
    # MODE 3: Yan model - all parameters or from simulator
    # =====================================================================
    else:
        print(f"[SIMULATE] Mode: all parameters (from simulator)")
        
        all_theta = []
        all_X = []
        
        for i in range(0, n_test, batch_size):
            batch_n = min(batch_size, n_test - i)
            batch_num = (i // batch_size) + 1
            total_batches = (n_test - 1) // batch_size + 1
            
            print(f"[SIMULATE] Batch {batch_num}/{total_batches}: Generating {batch_n} samples...")
            
            sim_data = simulator.sample(batch_n)
            batch_theta = np.array(sim_data["theta"])
            batch_X = np.array(sim_data["x"])
            
            all_theta.append(batch_theta)
            all_X.append(batch_X)
            
            print(f"[SIMULATE] ✓ Batch {batch_num}/{total_batches} complete")
        
        true_params = np.vstack(all_theta)
        Xrand = np.vstack(all_X)
        
        print(f"[SIMULATE] ✓ All batches complete!")
        print(f"[SIMULATE] true_params: {true_params.shape}")
        
        return true_params, Xrand, true_params
# ---------------------------------------------------------------------
# 4. Fixed-R datasets using Yan's vectorized simulator
# ---------------------------------------------------------------------
# def simulate_fixed_R_datasets(true_params, GRID_SIZE, MAX_nr_replicates, R_values):
#     """
#     Generates fixed-R datasets using the existing vec_simulator.
#     Forces min=max=R, so vec_simulator uses exactly R replicates.
#     """

#     n_test = true_params.shape[0]
#     datasets = {}

#     params_jnp = jnp.array(true_params)

#     for R in R_values:
#         print(f"[SIM] Simulating fixed-R data for R = {R}...")

#         # --- Build PRNG keys for all test samples
#         key = jax.random.PRNGKey(12345 + R)
#         keys = jax.random.split(key, n_test)

#         # --- Call existing vectorized simulator
#         # Output is (n_test, GRID_SIZE, GRID_SIZE, 2*R)
#         X_small = yan_simulator(
#             params_jnp,
#             keys,
#             GRID_SIZE,
#             R,    # min replicate count
#             R     # max replicate count (=> fixed R)
#         )

#         X_small = np.array(X_small, dtype=np.float32)

#         # --- Pad to 2 * MAX channels
#         if R < MAX_nr_replicates:
#             X = np.zeros(
#                 (n_test, GRID_SIZE, GRID_SIZE, 2 * MAX_nr_replicates),
#                 dtype=np.float32,
#             )
#             X[..., : 2 * R] = X_small
#         else:
#             X = X_small

#         print(f"[SIM] X{R} shape after padding: {X.shape}")
#         datasets[f"X{R}"] = X

#     return datasets

# ---------------------------------------------------------------------
# 4. Fixed-R datasets using Yan's vectorized simulator (WITH BATCHING)
# ---------------------------------------------------------------------
# def simulate_fixed_R_datasets(true_params, GRID_SIZE, MAX_nr_replicates, R_values, batch_size=50):
#     """
#     Generates fixed-R datasets using the existing vec_simulator.
#     Forces min=max=R, so vec_simulator uses exactly R replicates.
    
#     NOW WITH BATCHING to avoid OOM for large R values.
    
#     Parameters
#     ----------
#     true_params : np.ndarray
#         Shape (n_test, 10) - parameters in CONSTRAINED space
#     GRID_SIZE : int
#         Spatial grid size (e.g., 16)
#     MAX_nr_replicates : int
#         Maximum replicates for padding (e.g., 3000)
#     R_values : tuple
#         R values to simulate (e.g., (1000, 1500, 2000, 3000))
#     batch_size : int
#         Number of samples to simulate at once (default: 50)
#         Reduce this if you still get OOM errors!
#     """

#     n_test = true_params.shape[0]
#     datasets = {}

#     for R in R_values:
#         print(f"[SIM] Simulating fixed-R data for R = {R} (batched, batch_size={batch_size})...")

#         # Determine batch size based on R to avoid OOM
#         # Larger R needs smaller batches
#         adaptive_batch_size = batch_size
#         if R >= 2500:
#             adaptive_batch_size = min(batch_size, 20)
#         elif R >= 2000:
#             adaptive_batch_size = min(batch_size, 30)
#         elif R >= 1500:
#             adaptive_batch_size = min(batch_size, 50)
        
#         print(f"[SIM]   Using adaptive batch_size = {adaptive_batch_size} for R = {R}")

#         # Prepare output array
#         X_all = np.zeros(
#             (n_test, GRID_SIZE, GRID_SIZE, 2 * MAX_nr_replicates),
#             dtype=np.float32,
#         )

#         # Process in batches
#         key = jax.random.PRNGKey(12345 + R)
        
#         for i in range(0, n_test, adaptive_batch_size):
#             batch_end = min(i + adaptive_batch_size, n_test)
#             batch_n = batch_end - i
#             batch_num = (i // adaptive_batch_size) + 1
#             total_batches = (n_test - 1) // adaptive_batch_size + 1
            
#             # Get batch of parameters
#             batch_params = jnp.array(true_params[i:batch_end])
            
#             # Generate keys for this batch
#             key, subkey = jax.random.split(key)
#             batch_keys = jax.random.split(subkey, batch_n)
            
#             # Simulate this batch
#             X_batch = yan_simulator(
#                 batch_params,
#                 batch_keys,
#                 GRID_SIZE,
#                 R,    # min replicate count
#                 R     # max replicate count (=> fixed R)
#             )
#             X_batch = np.array(X_batch, dtype=np.float32)
            
#             # Store in output array (with padding if needed)
#             if R < MAX_nr_replicates:
#                 X_all[i:batch_end, ..., :2*R] = X_batch
#             else:
#                 X_all[i:batch_end] = X_batch[..., :2*MAX_nr_replicates]
            
#             if batch_num % 5 == 0 or batch_num == total_batches:
#                 print(f"[SIM]   Batch {batch_num}/{total_batches} complete")
            
#             # Force garbage collection to free memory
#             del X_batch, batch_params, batch_keys
#             import gc
#             gc.collect()

#         print(f"[SIM] ✓ X{R} shape: {X_all.shape}")
#         datasets[f"X{R}"] = X_all

#     return datasets

def simulate_fixed_R_datasets(true_params, GRID_SIZE, MAX_nr_replicates, R_values, 
                               model_type='yan', batch_size=50):
    """
    Generates fixed-R datasets using the appropriate simulator.
    
    Parameters
    ----------
    model_type : str
        'yan' or 'gp' - determines which simulator to use
    """

    n_test = true_params.shape[0]
    datasets = {}
    
    # Choose simulator based on model type
    if model_type == 'gp':
        simulator_func = gp_simulator
        print(f"[SIM] Using GP simulator for fixed-R datasets")
    else:
        simulator_func = yan_simulator
        print(f"[SIM] Using Yan simulator for fixed-R datasets")

    for R in R_values:
        print(f"[SIM] Simulating fixed-R data for R = {R} (batched, batch_size={batch_size})...")

        # Adaptive batch size
        adaptive_batch_size = batch_size
        if R >= 2500:
            adaptive_batch_size = min(batch_size, 20)
        elif R >= 2000:
            adaptive_batch_size = min(batch_size, 30)
        elif R >= 1500:
            adaptive_batch_size = min(batch_size, 50)
        
        print(f"[SIM]   Using adaptive batch_size = {adaptive_batch_size} for R = {R}")

        # Prepare output array
        X_all = np.zeros(
            (n_test, GRID_SIZE, GRID_SIZE, 2 * MAX_nr_replicates),
            dtype=np.float32,
        )

        # Process in batches
        key = jax.random.PRNGKey(12345 + R)
        
        for i in range(0, n_test, adaptive_batch_size):
            batch_end = min(i + adaptive_batch_size, n_test)
            batch_n = batch_end - i
            batch_num = (i // adaptive_batch_size) + 1
            total_batches = (n_test - 1) // adaptive_batch_size + 1
            
            # Get batch of parameters
            batch_params = jnp.array(true_params[i:batch_end])
            
            # Generate keys
            key, subkey = jax.random.split(key)
            batch_keys = jax.random.split(subkey, batch_n)
            
            # Simulate using appropriate simulator
            X_batch = simulator_func(
                batch_params,
                batch_keys,
                GRID_SIZE,
                R,
                R
            )
            X_batch = np.array(X_batch, dtype=np.float32)
            
            # Store in output array (with padding if needed)
            if R < MAX_nr_replicates:
                X_all[i:batch_end, ..., :2*R] = X_batch
            else:
                X_all[i:batch_end] = X_batch[..., :2*MAX_nr_replicates]
            
            if batch_num % 5 == 0 or batch_num == total_batches:
                print(f"[SIM]   Batch {batch_num}/{total_batches} complete")
            
            del X_batch, batch_params, batch_keys
            import gc
            gc.collect()

        print(f"[SIM] ✓ X{R} shape: {X_all.shape}")
        datasets[f"X{R}"] = X_all

    return datasets

# ---------------------------------------------------------------------
# 5. Wrap numpy arrays as BF2 conditions dict
# ---------------------------------------------------------------------
def to_bayesflow_dict(x_array):
    """
    Convert raw numpy arrays into a dict compatible with the adapter used in training.
    The adapter did: rename("x", "summary_variables"), so here we use key "summary_variables".
    """
    return {"summary_variables": x_array.astype(np.float64)}


# ---------------------------------------------------------------------
# 6. Posterior sampling
# ---------------------------------------------------------------------
def sample_posteriors(approximator, datasets_dict, n_post, batch_size=20):

    posteriors = {}

    for name, data in datasets_dict.items():
        print(f"[POST] Sampling posteriors for {name}...")

        n_test = data.shape[0]
        results = []

        for i in range(0, n_test, batch_size):
            batch = data[i:i+batch_size]
            cond = to_bayesflow_dict(batch)
            samples = approximator.sample(num_samples=n_post, conditions=cond)["theta"]
            results.append(samples)

        posteriors[name] = np.vstack(results)
        print(f"[POST] {name}: posterior shape {posteriors[name].shape}")

    return posteriors


# ---------------------------------------------------------------------
# 7. Save posteriors and true parameters
# ---------------------------------------------------------------------
def save_posteriors_and_data(posteriors, true_params, Xrand,
                             results_dir, R_datasets=None):
    """
    Save true_params, Xrand, fixed-R datasets, and their posterior samples.
    """
    os.makedirs(results_dir, exist_ok=True)

    np.save(os.path.join(results_dir, "true_params.npy"), true_params)
    np.save(os.path.join(results_dir, "Xrand.npy"), Xrand)
    print(f"[SAVE] true_params.npy and Xrand.npy in {results_dir}")

    if R_datasets is not None:
        for name, arr in R_datasets.items():
            np.save(os.path.join(results_dir, f"{name}.npy"), arr)
            print(f"[SAVE] {name}.npy")

    for name, samples in posteriors.items():
        np.save(os.path.join(results_dir, f"post_{name}.npy"), samples)
        print(f"[SAVE] post_{name}.npy")

# ---------------------------------------------------------------------
# 8. Save the config_file
# ---------------------------------------------------------------------
def save_config(config_dict, save_dir):
    """
    Save the *dictionary* config as YAML for reproducibility.
    """
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, "used_config.yaml")

    with open(out_path, "w") as f:
        yaml.safe_dump(config_dict, f, sort_keys=False)

    print(f"[SAVE] Config saved → {out_path}")
    return out_path

# ---------------------------------------------------------------------
# 9. Compute validation loss for each dataset (WITH BATCHING)
# ---------------------------------------------------------------------
def compute_validation_losses(approximator, true_params, datasets_dict, batch_size=20):
    """
    Compute mean negative log probability (loss) for each dataset.
    Uses batching to avoid OOM errors.
    Lower loss = better fit.
    """
    losses = {}
    
    for name, data in datasets_dict.items():
        print(f"[LOSS] Computing loss for {name}...")
        
        n_test = data.shape[0]
        all_log_probs = []
        
        # Process in batches to avoid OOM
        for i in range(0, n_test, batch_size):
            batch_data = data[i:i+batch_size]
            batch_params = true_params[i:i+batch_size]
            
            # Combine theta and x in one dict
            combined_data = {
                "theta": batch_params,
                "summary_variables": batch_data
            }
            
            # Compute log prob for this batch
            log_probs = approximator.log_prob(data=combined_data)
            all_log_probs.append(log_probs)
        
        # Combine all batches and compute mean loss
        all_log_probs = np.concatenate(all_log_probs)
        mean_loss = -np.mean(all_log_probs)
        
        losses[name] = float(mean_loss)
        print(f"[LOSS] {name}: {mean_loss:.4f}")
    
    return losses

# ---------------------------------------------------------------------
# 10. Compute MSE and MAE for point estimators
# ---------------------------------------------------------------------
def compute_point_estimator_metrics(posteriors, true_params, param_names=None):
    """
    Compute MSE and MAE for posterior means and medians.
    
    Parameters
    ----------
    posteriors : dict
        Dictionary: key → posterior samples (shape: [N_test, N_samples, P])
    true_params : np.ndarray
        Array of shape [N_test, P] with true parameter values (CONSTRAINED space)
    param_names : list of str, optional
        Parameter names for reporting
    
    Returns
    -------
    metrics_dict : dict
        Dictionary with structure:
        {
            dataset_name: {
                param_name: {
                    'mse_mean': float,
                    'mae_mean': float,
                    'mse_median': float,
                    'mae_median': float
                }
            }
        }
    """
    
    if param_names is None:
        P = posteriors[list(posteriors.keys())[0]].shape[-1]
        param_names = [f"param{i+1}" for i in range(P)]
    
    metrics = {}
    
    for dataset_name, samples in posteriors.items():
        print(f"[METRICS] Computing metrics for {dataset_name}...")
        
        metrics[dataset_name] = {}
        
        # samples shape: (n_test, n_post, P)
        # Compute posterior means and medians
        posterior_means = np.mean(samples, axis=1)  # (n_test, P)
        posterior_medians = np.median(samples, axis=1)  # (n_test, P)
        
        # Compute metrics for each parameter
        for p_idx, p_name in enumerate(param_names):
            true_vals = true_params[:, p_idx]
            pred_mean = posterior_means[:, p_idx]
            pred_median = posterior_medians[:, p_idx]
            
            # MSE and MAE for mean estimator
            mse_mean = np.mean((pred_mean - true_vals) ** 2)
            mae_mean = np.mean(np.abs(pred_mean - true_vals))
            
            # MSE and MAE for median estimator
            mse_median = np.mean((pred_median - true_vals) ** 2)
            mae_median = np.mean(np.abs(pred_median - true_vals))
            
            metrics[dataset_name][p_name] = {
                'mse_mean': float(mse_mean),
                'mae_mean': float(mae_mean),
                'mse_median': float(mse_median),
                'mae_median': float(mae_median)
            }
            
            print(f"  {p_name}: MSE(mean)={mse_mean:.6f}, MAE(mean)={mae_mean:.6f}, "
                  f"MSE(median)={mse_median:.6f}, MAE(median)={mae_median:.6f}")
    
    return metrics


# ---------------------------------------------------------------------
# 11. Save metrics to file
# ---------------------------------------------------------------------
def save_metrics(metrics, results_dir):
    """
    Save metrics dictionary to both YAML and NPY formats.
    """
    os.makedirs(results_dir, exist_ok=True)
    
    # Save as YAML (human-readable)
    yaml_path = os.path.join(results_dir, "point_estimator_metrics.yaml")
    with open(yaml_path, 'w') as f:
        yaml.safe_dump(metrics, f, sort_keys=False)
    print(f"[SAVE] Metrics saved → {yaml_path}")
    
    # Save as NPY (for easy loading in Python)
    npy_path = os.path.join(results_dir, "point_estimator_metrics.npy")
    np.save(npy_path, metrics, allow_pickle=True)
    print(f"[SAVE] Metrics saved → {npy_path}")
    
    return yaml_path, npy_path

# ---------------------------------------------------------------------
# 12. Create BayesFlow Default Diagnostic Plots
# ---------------------------------------------------------------------
def create_bayesflow_diagnostics(posteriors_bt, true_params, param_names, 
                                 plots_dir, dataset_name="Xrand"):
    """
    Generate BayesFlow v2 default diagnostic plots.
    
    Parameters
    ----------
    posteriors_bt : np.ndarray
        Posterior samples in CONSTRAINED space, shape (n_test, n_post, P)
    true_params : np.ndarray
        True parameter values in CONSTRAINED space, shape (n_test, P)
    param_names : list of str
        Parameter names
    plots_dir : str
        Directory to save plots
    dataset_name : str
        Name of dataset (for subdirectory)
    """
    
    import bayesflow as bf
    
    # Create subdirectory for this dataset's diagnostics
    diag_dir = os.path.join(plots_dir, f"bf_diagnostics_{dataset_name}")
    os.makedirs(diag_dir, exist_ok=True)
    
    print(f"\n[BF-DIAG] Creating BayesFlow diagnostics for {dataset_name}...")
    print(f"[BF-DIAG] Posteriors shape: {posteriors_bt.shape}")
    print(f"[BF-DIAG] True params shape: {true_params.shape}")
    
    # ================================================================
    # 1. Recovery Plot (Scatter: True vs Posterior Mean/Median)
    # ================================================================
    print(f"[BF-DIAG] Creating recovery plot...")
    
    try:
        fig = bf.diagnostics.plot_recovery(
            posteriors_bt,
            true_params,
            param_names=param_names,
            point_agg='mean',  # Use posterior mean
            fig_size=(12, 10)
        )
        save_path = os.path.join(diag_dir, "recovery_plot_mean.png")
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"[BF-DIAG] ✓ Saved: recovery_plot_mean.png")
    except Exception as e:
        print(f"[BF-DIAG] ⚠️  Recovery plot (mean) failed: {e}")
    
    try:
        fig = bf.diagnostics.plot_recovery(
            posteriors_bt,
            true_params,
            param_names=param_names,
            point_agg='median',  # Use posterior median
            fig_size=(12, 10)
        )
        save_path = os.path.join(diag_dir, "recovery_plot_median.png")
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"[BF-DIAG] ✓ Saved: recovery_plot_median.png")
    except Exception as e:
        print(f"[BF-DIAG] ⚠️  Recovery plot (median) failed: {e}")
    
    # ================================================================
    # 2. ECDF Coverage Check
    # ================================================================
    print(f"[BF-DIAG] Creating coverage plot...")
    
    try:
        fig = bf.diagnostics.plot_coverage(
            posteriors_bt,
            true_params,
            param_names=param_names,
            fig_size=(12, 10)
        )
        save_path = os.path.join(diag_dir, "coverage_check.png")
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"[BF-DIAG] ✓ Saved: coverage_check.png")
    except Exception as e:
        print(f"[BF-DIAG] ⚠️  Coverage plot failed: {e}")
    
    # ================================================================
    # 3. SBC Histograms (Simulation-Based Calibration)
    # ================================================================
    print(f"[BF-DIAG] Creating SBC histograms...")
    
    try:
        fig = bf.diagnostics.plot_sbc_histograms(
            posteriors_bt,
            true_params,
            param_names=param_names,
            num_bins=20,
            fig_size=(14, 10)
        )
        save_path = os.path.join(diag_dir, "sbc_histograms.png")
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"[BF-DIAG] ✓ Saved: sbc_histograms.png")
    except Exception as e:
        print(f"[BF-DIAG] ⚠️  SBC histograms failed: {e}")
    
    # ================================================================
    # 4. SBC ECDF (Rank Statistics)
    # ================================================================
    print(f"[BF-DIAG] Creating SBC ECDF plot...")
    
    try:
        fig = bf.diagnostics.plot_sbc_ecdf(
            posteriors_bt,
            true_params,
            param_names=param_names,
            fig_size=(12, 10)
        )
        save_path = os.path.join(diag_dir, "sbc_ecdf.png")
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"[BF-DIAG] ✓ Saved: sbc_ecdf.png")
    except Exception as e:
        print(f"[BF-DIAG] ⚠️  SBC ECDF failed: {e}")
    
    # ================================================================
    # 5. Z-Score Contraction
    # ================================================================
    print(f"[BF-DIAG] Creating Z-score plot...")
    
    try:
        fig = bf.diagnostics.plot_z_score_contraction(
            posteriors_bt,
            true_params,
            param_names=param_names,
            fig_size=(12, 8)
        )
        save_path = os.path.join(diag_dir, "z_score_contraction.png")
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"[BF-DIAG] ✓ Saved: z_score_contraction.png")
    except Exception as e:
        print(f"[BF-DIAG] ⚠️  Z-score plot failed: {e}")
    
    print(f"[BF-DIAG] ✓ All diagnostics saved to: {diag_dir}/\n")
    
    return diag_dir

# ---------------------------------------------------------------------
# 13. Run Full Evaluation
# ---------------------------------------------------------------------

# def run_full_evaluation(
#     approximator,
#     simulator,
#     config_file,
#     base_output_dir="output",
#     history=None,
#     R_values=(250, 300, 350, 400),
#     n_test=1000,
#     n_post=1000,
#     save_posteriors=False,  
#     plot_posteriors=True,   
# ):

#     save_dir = os.path.join(base_output_dir, "results")
#     os.makedirs(save_dir, exist_ok=True)

#     # Save Config_file for reproducibility 
#     save_config(config_file, save_dir)

#     print("\n==============================")
#     print("   Starting FULL evaluation")
#     print("==============================\n")
    
#     train_only_dl_du = config_file.get('train_only_dl_du', False)
    
#     model_dir, results_dir, plots_dir = get_output_dirs(base_output_dir)

#     sim_cfg = config_file["simulation_config"]
#     GRID_SIZE = sim_cfg["GRID_SIZE"]
#     MAX_nr_reps = sim_cfg["MAX_nr_replicates"]

#     # Extract bounds from config
#     bounds_list = config_file["model_config"]["bounds_list"]
#     bounds_tuple = tuple(tuple(v) if isinstance(v, list) else v for _, v in bounds_list)

#     # Save model
#     model_name = config_file["model_config"]["model_type"]
#     save_model(approximator, model_dir, model_name=model_name)

#     # Save training loss (if history provided)
#     if history is not None:
#         save_training_loss(history, plots_dir)

#     # =====================================================================
#     # Random-R test data
#     # =====================================================================
#     if train_only_dl_du:
#         print("[EVAL] Training mode: du, dl only")
#         # Sample full params in CONSTRAINED space, generate X, extract du/dl subset
#         true_params_subset, Xrand, true_params_full = simulate_randomR(
#             simulator, n_test, config_file=config_file, train_only_dl_du=True
#         )
#         # true_params_subset: (1000, 2) - du, dl in CONSTRAINED space
#         # true_params_full: (1000, 10) - all params in CONSTRAINED space
#         # Xrand: (1000, G, G, 2*MAX)
#     else:
#         print("[EVAL] Training mode: all parameters")
#         # Standard: θ in UNCONSTRAINED space from simulator
#         true_params_trans, Xrand, _ = simulate_randomR(simulator, n_test)
        
#         # Back-transform to constrained space for simulation
#         true_params_full = np.array(
#             vmapped_unconstrained_to_constrained_yan(
#                 jnp.array(true_params_trans),
#                 bounds_tuple
#             )
#         )

#     # =====================================================================
#     # Fixed-R datasets (needs CONSTRAINED θ - all 10 params)
#     # =====================================================================
#     print("[sampling ] Fixed-R datasets")
#     # R_datasets = simulate_fixed_R_datasets(
#     #     true_params_full, GRID_SIZE, MAX_nr_reps, R_values
#     # )
#     # In run_full_evaluation function:
#     R_datasets = simulate_fixed_R_datasets(
#         true_params_full, GRID_SIZE, MAX_nr_reps, R_values,
#         batch_size=30  # Reduce if still OOM
#     )

#     # Collect all datasets for posterior sampling
#     all_datasets = {"Xrand": Xrand}
#     all_datasets.update(R_datasets)   # {"Xrand", "X500", "X700", ...}

#     # =====================================================================
#     # Compute validation losses (needs UNCONSTRAINED θ to match model output)
#     # =====================================================================
#     print("\n[LOSS] Computing validation losses...")
    
#     if train_only_dl_du:
#         # true_params_subset is CONSTRAINED (1000, 2)
#         # Need to transform to UNCONSTRAINED for loss computation
#         print("[LOSS] Transforming du, dl: constrained → unconstrained...")
#         true_params_for_loss = np.array(
#             vmapped_constrained_to_unconstrained_du_dl(
#                 jnp.array(true_params_subset),
#                 bounds_tuple
#             )
#         )  # (1000, 2) UNCONSTRAINED
#     else:
#         # Already in UNCONSTRAINED space
#         true_params_for_loss = true_params_trans  # (1000, 10) UNCONSTRAINED
    
#     val_losses = compute_validation_losses(
#         approximator, 
#         true_params_for_loss,  # UNCONSTRAINED to match model
#         all_datasets,
#         batch_size=20
#     )

#     # Save losses
#     loss_path = os.path.join(results_dir, "validation_losses.npy")
#     np.save(loss_path, val_losses)
#     print(f"[SAVE] Validation losses → {loss_path}")

#     # =====================================================================
#     # Posterior sampling (model outputs UNCONSTRAINED space)
#     # =====================================================================
#     posteriors = sample_posteriors(approximator, all_datasets, n_post=n_post)

#     # =====================================================================
#     # Back-transform posteriors: UNCONSTRAINED → CONSTRAINED
#     # =====================================================================
#     print("[TRANSFORM] Starting vectorized back-transformation...")
#     posteriors_bt = {}

#     for name, samples in posteriors.items():
#         print(f"[TRANSFORM] Back-transforming {name}...")
    
#         shp = samples.shape  # (n_test, n_post, P) where P=2 or P=10
        
#         if train_only_dl_du:
#             # samples is (1000, 1000, 2) - du, dl in UNCONSTRAINED space
#             # Transform directly using the du_dl function
#             flat = samples.reshape(-1, 2)  # (n_test * n_post, 2) UNCONSTRAINED
            
#             # Transform du, dl: UNCONSTRAINED → CONSTRAINED
#             flat_bt = vmapped_unconstrained_to_constrained_du_dl(
#                 jnp.array(flat),
#                 bounds_tuple
#             )  # (n_test * n_post, 2) CONSTRAINED
            
#             posteriors_bt[name] = np.array(flat_bt).reshape(shp)
            
#         else:
#             # Standard case: transform all 10 parameters
#             flat = samples.reshape(-1, shp[-1])  # (n_test * n_post, 10) UNCONSTRAINED
#             flat_bt = vmapped_unconstrained_to_constrained_yan(
#                 jnp.array(flat), 
#                 bounds_tuple
#             )  # (n_test * n_post, 10) CONSTRAINED
#             posteriors_bt[name] = np.array(flat_bt).reshape(shp)
        
#         print(f"[TRANSFORM] ✓ {name} completed: {posteriors_bt[name].shape}")

#     # =====================================================================
#     # Prepare parameter names and true params for metrics/plotting
#     # =====================================================================
#     param_names = config_file["model_config"]["parameter_names"]
    
#     if train_only_dl_du:
#         param_names = [param_names[4], param_names[5]]  # ['du', 'dl']
#         true_params_for_plot = true_params_subset  # (1000, 2) CONSTRAINED
#     else:
#         true_params_for_plot = true_params_full  # (1000, 10) CONSTRAINED

#     # =====================================================================
#     # Compute point estimator metrics (MSE, MAE)
#     # =====================================================================
#     print("\n[METRICS] Computing point estimator metrics...")
#     metrics = compute_point_estimator_metrics(
#         posteriors=posteriors_bt,  # CONSTRAINED
#         true_params=true_params_for_plot,  # CONSTRAINED
#         param_names=param_names
#     )
    
#     # Save metrics
#     save_metrics(metrics, results_dir)
    
#     # =====================================================================
#     # Save everything (all in CONSTRAINED space now)
#     # =====================================================================
#     if save_posteriors:
#         true_params_to_save = true_params_full if not train_only_dl_du else true_params_subset
#         save_posteriors_and_data(
#             posteriors=posteriors_bt,  # CONSTRAINED
#             true_params=true_params_to_save,  # CONSTRAINED
#             Xrand=Xrand,
#             results_dir=results_dir,
#             R_datasets=R_datasets,
#         )
#     else:
#         print("[SKIP] Posterior saving disabled.")
#     # =====================================================================
#     # BayesFlow Default Diagnostics (Xrand + highest R)
#     # =====================================================================
#     print("\n[BF-DIAG] Creating BayesFlow default diagnostic plots...")
    
#     # Diagnostics for Xrand (Random R - matches training)
#     if 'Xrand' in posteriors_bt:
#         create_bayesflow_diagnostics(
#             posteriors_bt=posteriors_bt['Xrand'],
#             true_params=true_params_for_plot,
#             param_names=param_names,
#             plots_dir=plots_dir,
#             dataset_name='Xrand'
#         )
    
#     # Diagnostics for highest R (last value in R_values)
#     if len(R_values) > 0:
#         highest_R = R_values[-1]  # Last element (largest R)
#         highest_R_name = f'X{highest_R}'
        
#         if highest_R_name in posteriors_bt:
#             print(f"[BF-DIAG] Using {highest_R_name} (highest R) for diagnostics")
#             create_bayesflow_diagnostics(
#                 posteriors_bt=posteriors_bt[highest_R_name],
#                 true_params=true_params_for_plot,
#                 param_names=param_names,
#                 plots_dir=plots_dir,
#                 dataset_name=highest_R_name
#             )
#         else:
#             print(f"[BF-DIAG] ⚠️ {highest_R_name} not found in posteriors")
    
#     print("[BF-DIAG] BayesFlow diagnostics complete!\n")

#     # =====================================================================
#     # Posterior plots (all in CONSTRAINED space)
#     # =====================================================================
#     if plot_posteriors:
#         plot_all_posteriors(
#             posteriors=posteriors_bt,  # CONSTRAINED
#             true_params=true_params_for_plot,  # CONSTRAINED
#             save_dir=plots_dir,
#             param_names=param_names,
#             max_points=100,
#         )
#     else:
#         print("[SKIP] Posterior plotting disabled.")

#     print("\n[EVAL] Full evaluation completed.\n")

def run_full_evaluation(
    approximator,
    simulator,
    config_file,
    base_output_dir="output",
    history=None,
    R_values=(250, 300, 350, 400),
    n_test=1000,
    n_post=1000,
    save_posteriors=False,  
    plot_posteriors=True,   
):

    save_dir = os.path.join(base_output_dir, "results")
    os.makedirs(save_dir, exist_ok=True)

    save_config(config_file, save_dir)

    print("\n==============================")
    print("   Starting FULL evaluation")
    print("==============================\n")
    
    model_type = config_file["model_config"]["model_type"]  # NEW!
    train_only_dl_du = config_file.get('train_only_dl_du', False)
    
    model_dir, results_dir, plots_dir = get_output_dirs(base_output_dir)

    sim_cfg = config_file["simulation_config"]
    GRID_SIZE = sim_cfg["GRID_SIZE"]
    MAX_nr_reps = sim_cfg["MAX_nr_replicates"]

    # Extract bounds from config
    bounds_list = config_file["model_config"]["bounds_list"]
    bounds_tuple = tuple(tuple(v) if isinstance(v, list) else v for _, v in bounds_list)

    # Save model
    save_model(approximator, model_dir, model_name=model_type)

    # Save training loss
    if history is not None:
        save_training_loss(history, plots_dir)

    # =====================================================================
    # Random-R test data - UPDATED TO HANDLE GP!
    # =====================================================================
    if model_type == 'gp':
        print("[EVAL] Model type: GP (4 parameters)")
        true_params_gp, Xrand, _ = simulate_randomR(
            simulator, n_test, config_file=config_file
        )
        # true_params_gp: (n_test, 4) CONSTRAINED
        # Xrand: (n_test, G, G, 2*MAX)
        true_params_full = true_params_gp  # For fixed-R simulation
        
    elif train_only_dl_du:
        print("[EVAL] Model type: Yan (du, dl only)")
        true_params_subset, Xrand, true_params_full = simulate_randomR(
            simulator, n_test, config_file=config_file, train_only_dl_du=True
        )
        
    else:
        print("[EVAL] Model type: Yan (all 10 parameters)")
        true_params_trans, Xrand, _ = simulate_randomR(simulator, n_test, config_file=config_file)
        
        # Back-transform to constrained space
        true_params_full = np.array(
            vmapped_unconstrained_to_constrained_yan(
                jnp.array(true_params_trans),
                bounds_tuple
            )
        )

    # =====================================================================
    # Fixed-R datasets - PASS model_type!
    # =====================================================================
    print("[SIM] Generating Fixed-R datasets")
    R_datasets = simulate_fixed_R_datasets(
        true_params_full, GRID_SIZE, MAX_nr_reps, R_values,
        model_type=model_type,  # NEW!
        batch_size=30
    )

    # Collect all datasets
    all_datasets = {"Xrand": Xrand}
    all_datasets.update(R_datasets)

    # =====================================================================
    # Compute validation losses - UPDATED FOR GP!
    # =====================================================================
    print("\n[LOSS] Computing validation losses...")
    
    if model_type == 'gp':
        # GP: transform to unconstrained
        true_params_for_loss = np.array(
            vmapped_constrained_to_unconstrained_gp(
                jnp.array(true_params_gp),
                bounds_tuple
            )
        )
    elif train_only_dl_du:
        true_params_for_loss = np.array(
            vmapped_constrained_to_unconstrained_du_dl(
                jnp.array(true_params_subset),
                bounds_tuple
            )
        )
    else:
        true_params_for_loss = true_params_trans
    
    val_losses = compute_validation_losses(
        approximator, 
        true_params_for_loss,
        all_datasets,
        batch_size=20
    )

    loss_path = os.path.join(results_dir, "validation_losses.npy")
    np.save(loss_path, val_losses)
    print(f"[SAVE] Validation losses → {loss_path}")

    # =====================================================================
    # Posterior sampling
    # =====================================================================
    posteriors = sample_posteriors(approximator, all_datasets, n_post=n_post)

    # =====================================================================
    # Back-transform posteriors - UPDATED FOR GP!
    # =====================================================================
    print("[TRANSFORM] Starting vectorized back-transformation...")
    posteriors_bt = {}

    for name, samples in posteriors.items():
        print(f"[TRANSFORM] Back-transforming {name}...")
    
        shp = samples.shape
        flat = samples.reshape(-1, shp[-1])
        
        if model_type == 'gp':
            # GP: 4 parameters
            flat_bt = vmapped_unconstrained_to_constrained_gp(
                jnp.array(flat),
                bounds_tuple
            )
        elif train_only_dl_du:
            # Yan du/dl: 2 parameters
            flat_bt = vmapped_unconstrained_to_constrained_du_dl(
                jnp.array(flat),
                bounds_tuple
            )
        else:
            # Yan full: 10 parameters
            flat_bt = vmapped_unconstrained_to_constrained_yan(
                jnp.array(flat), 
                bounds_tuple
            )
        
        posteriors_bt[name] = np.array(flat_bt).reshape(shp)
        print(f"[TRANSFORM] ✓ {name} completed: {posteriors_bt[name].shape}")

    # =====================================================================
    # Prepare parameter names - UPDATED FOR GP!
    # =====================================================================
    param_names = config_file["model_config"]["parameter_names"]
    
    if model_type == 'gp':
        param_names = param_names[0:4]  # ['phi1', 'phi2', 'phi12', 'rho12']
        true_params_for_plot = true_params_gp
    elif train_only_dl_du:
        param_names = [param_names[4], param_names[5]]  # ['du', 'dl']
        true_params_for_plot = true_params_subset
    else:
        true_params_for_plot = true_params_full

    # =====================================================================
    # Filter NaN/Inf BEFORE metrics
    # =====================================================================
    print("\n[NAN-FILTER] Detecting and removing NaN/Inf values...")
    posteriors_bt = filter_nans_from_posteriors(posteriors_bt, verbose=True)


    # =====================================================================
    # Rest stays the same (metrics, diagnostics, plots)
    # =====================================================================
    print("\n[METRICS] Computing point estimator metrics...")
    metrics = compute_point_estimator_metrics(
        posteriors=posteriors_bt,
        true_params=true_params_for_plot,
        param_names=param_names
    )
    
    save_metrics(metrics, results_dir)
    
    if save_posteriors:
        save_posteriors_and_data(
            posteriors=posteriors_bt,
            true_params=true_params_for_plot,
            Xrand=Xrand,
            results_dir=results_dir,
            R_datasets=R_datasets,
        )
    
    # BayesFlow diagnostics
    print("\n[BF-DIAG] Creating BayesFlow default diagnostic plots...")
    
    if 'Xrand' in posteriors_bt:
        create_bayesflow_diagnostics_robust(
            posteriors_bt=posteriors_bt['Xrand'],
            true_params=true_params_for_plot,
            param_names=param_names,
            plots_dir=plots_dir,
            dataset_name='Xrand'
        )
    
    if len(R_values) > 0:
        highest_R = R_values[-1]
        highest_R_name = f'X{highest_R}'
        
        if highest_R_name in posteriors_bt:
            create_bayesflow_diagnostics_robust(
                posteriors_bt=posteriors_bt[highest_R_name],
                true_params=true_params_for_plot,
                param_names=param_names,
                plots_dir=plots_dir,
                dataset_name=highest_R_name
            )
    
    print("[BF-DIAG] BayesFlow diagnostics complete!\n")

    if plot_posteriors:
        plot_all_posteriors(
            posteriors=posteriors_bt,
            true_params=true_params_for_plot,
            save_dir=plots_dir,
            param_names=param_names,
            max_points=100,
        )

    print("\n[EVAL] Full evaluation completed.\n")