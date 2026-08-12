import os
os.environ["KERAS_BACKEND"] = "jax"
import jax
jax.config.update("jax_enable_x64", True)
import keras
import bayesflow as bf
import yaml
import numpy as np
import matplotlib.pyplot as plt
import jax.numpy as jnp
import gc
from scipy.stats import gaussian_kde
from datetime import datetime

from src.model.CNNDeepset import CNNDeepSetModel
from src.utils.evaluation import (
    to_bayesflow_dict,
    sample_posteriors,
    get_output_dirs,
    save_config
)
from src.utils.transform_bounded_to_unbounded_and_reverse import (
    unconstrained_to_constrained_yan
)
from src.dataloaders.yan_model_simulation_script import vec_simulator as yan_simulator
from src.dataloaders.yan_model_simulation_script import vectorized_sample_prior 

# =====================================================================
# Paths - configurable via CLI args
# =====================================================================
import argparse

parser = argparse.ArgumentParser(description="BayesFlow inference on real data")
parser.add_argument("--region", type=str, default="ENRA5_LAND_NEOM_010deg",
                    help="Region tag, e.g. 'Alabama_ERA5_025deg', 'ENRA5_NEOM_025deg', 'ENRA5_LAND_NEOM_010deg'")
# parser.add_argument("--aggregation", type=str, default="daily",
#                     choices=["daily", "threeday", "summer"],
#                     help="Aggregation type")
parser.add_argument("--aggregation", type=str, default="daily",
                    choices=["daily", "threeday", "summer", "weekly", "biweekly", "fiveday"],
                    help="Aggregation type")
parser.add_argument("--gauss", type=str, default="PIXEL_WISE",
                    choices=["PIXEL_WISE", "REPLICATE_WISE"])
parser.add_argument("--deseason", type=str, default="gonghuser",
                    choices=["gonghuser", "doystd", "stl"],
                    help="Deseasonalization method tag in the filename")
parser.add_argument("--data_dir", type=str, default=None,
                    help="Override: directory containing the Xreal .npy files. "
                         "If not given, derived from --region.")
parser.add_argument("--model_path", type=str,
                    default="new_output/run_cfg24_20260512_090430_new_correct_model_1000_3000/models/yan.keras")
parser.add_argument("--config_path", type=str,
                    default="new_output/run_cfg24_20260512_090430_new_correct_model_1000_3000/results/used_config.yaml")
args = parser.parse_args()

# Derive paths from CLI args
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
region    = args.region
config_id = f"cfg24_padded_3000_{args.gauss.lower()}_{args.deseason}_{args.aggregation}"

# Map region -> default data directory (matches your VS Code layout)
# region_to_dir = {
#     "Alabama_ERA5_025deg":   "application/Alabama",
#     "ENRA5_NEOM_025deg":     "application/Neom/ENRA5_NEOM_025deg",
#     "ENRA5_LAND_NEOM_010deg":"application/Neom/ENRA5_LAND_NEOM_010deg",
# }
# region_to_dir = {
#     "Alabama_ERA5_025deg":   "application/Alabama",
#     "ENRA5_NEOM_025deg":     "application/Neom/ENRA5_NEOM_025deg",
#     "ENRA5_LAND_NEOM_010deg":"application/Neom/ENRA5_LAND_NEOM_010deg",
#     "SST_region3_a":         "application/region3_c3s/region3_a",
#     "SST_region3_b":         "application/region3_c3s/region3_b",
#     "SST_region3_c":         "application/region3_c3s/region3_c",
# }
# region_to_dir = {
#     "Alabama_ERA5_025deg":          "application/Alabama",
#     "Alabama_ERA5_025deg_extended": "application/Alabama_extended",  
#     "ENRA5_NEOM_025deg":            "application/Neom/ENRA5_NEOM_025deg",
#     "ENRA5_LAND_NEOM_010deg":       "application/Neom/ENRA5_LAND_NEOM_010deg",
#     "SST_region3_a":                "application/region3_c3s/region3_a",
#     "SST_region3_b":                "application/region3_c3s/region3_b",
#     "SST_region3_c":                "application/region3_c3s/region3_c",
# }
region_to_dir = {
    "Alabama_ERA5LAND_010deg_mosaic":    "application/alabama",
    "ENRA5_LAND_NEOM_010deg":            "application/neom",
    "SST_region3_FULL":                  "application/region3_c3s",   # <-- ADD
}

data_dir = args.data_dir or region_to_dir.get(region)
if data_dir is None:
    raise ValueError(f"Unknown region '{region}'. Pass --data_dir explicitly.")

# Build Xreal filename: Xreal_{aggregation}_{deseason}_pad3000_{gauss}.npy
# Examples:
#   Xreal_daily_gonghuser_pad3000_PIXEL_WISE.npy
#   Xreal_threeday_gonghuser_pad3000_PIXEL_WISE.npy
#   Xreal_summer_doystd_pad3000_PIXEL_WISE.npy
real_basename = f"Xreal_{args.aggregation}_{args.deseason}_pad3000_{args.gauss}"
REAL_DATA_PATH = f"{data_dir}/{real_basename}.npy"
REAL_META_PATH = f"{data_dir}/{real_basename}_meta.npz"

model_path  = args.model_path
config_path = args.config_path
# output_dir  = f"new_output/AirTemp_{region}_{config_id}_{timestamp}_diagnostics_{args.aggregation}"
output_prefix = "SST" if region.startswith("SST_") else "AirTemp"
output_dir  = f"new_output/{output_prefix}_{region}_{config_id}_{timestamp}_diagnostics_{args.aggregation}"

print(f"[CONFIG] region        : {region}")
print(f"[CONFIG] aggregation   : {args.aggregation}")
print(f"[CONFIG] gaussianization: {args.gauss}")
print(f"[CONFIG] deseasonalization: {args.deseason}")
print(f"[CONFIG] REAL_DATA_PATH: {REAL_DATA_PATH}")
print(f"[CONFIG] REAL_META_PATH: {REAL_META_PATH}")
print(f"[CONFIG] output_dir    : {output_dir}")
print(f"[CONFIG] model_path    : {model_path}")

# ── LaTeX symbols for parameters (used in ALL labels/titles) ──
PARAM_SYMBOLS = {
    'phi1':   r'$\phi_1$',
    'phi2':   r'$\phi_2$',
    'phi12':  r'$\phi_{12}$',
    'rho12':  r'$\rho_{12}$',
    'du':     r'$\delta_u$',
    'dl':     r'$\delta_l$',
    'alpha1': r'$\alpha_1$',
    'alpha2': r'$\alpha_2$',
    'gamma1': r'$\gamma_1$',
    'gamma2': r'$\gamma_2$',
}
def psym(name):
    return PARAM_SYMBOLS.get(name, name)

# Region label for titles (journal style — no "region 3")
REGION_LABEL = "central Arabian Sea"

# =====================================================================
# Load config
# =====================================================================
print("[LOAD] Loading config...")
with open(config_path, 'r') as f:
    config_file = yaml.safe_load(f)

model_config = config_file['model_config']
simulation_config = config_file['simulation_config']
summary_network_config = config_file['summary_network_config']
inference_network_config = config_file['inference_network_config']

parameter_names = model_config['parameter_names']
GRID_SIZE = simulation_config['GRID_SIZE']
MAX_nr_replicates = simulation_config['MAX_nr_replicates']
MIN_nr_replicates = simulation_config['MIN_nr_replicates']
batch_size = simulation_config['batch_size']

print(f"[INFO] Model trained with R ~ Uniform({MIN_nr_replicates}, {MAX_nr_replicates})")
print(f"[INFO] Grid size: {GRID_SIZE}")

bounds_list = config_file["model_config"]["bounds_list"]
bounds_tuple = tuple(tuple(v) if isinstance(v, list) else v for _, v in bounds_list)

# =====================================================================
# Create output directories
# =====================================================================
model_dir, results_dir, plots_dir = get_output_dirs(output_dir)
individual_plots_dir = os.path.join(plots_dir, "individual_posteriors")
os.makedirs(individual_plots_dir, exist_ok=True)

# =====================================================================
# DIAGNOSTIC: Load and inspect real data
# =====================================================================
print("\n" + "="*70)
print("DIAGNOSTIC: INSPECTING REAL DATA")
print("="*70)

Xreal_np = np.load(REAL_DATA_PATH)
meta = np.load(REAL_META_PATH, allow_pickle=True)

n_tiles = Xreal_np.shape[0]
actual_reps = int(meta.get('actual_reps', meta.get('max_reps', 0)))
# Check if 'tiles' exists, if not create dummy tile info
if 'tiles' in meta:
    tiles = meta['tiles']
else:
    print("WARNING: 'tiles' not found in metadata, creating placeholder...")
    # Create dummy tile info
    tiles = []
    for tile_idx in range(n_tiles):
        tiles.append({
            'tile_id': tile_idx,
            'lat_min': 0.0,
            'lat_max': 1.0,
            'lon_min': 0.0,
            'lon_max': 1.0
        })

print(f"\nData shape: {Xreal_np.shape}")
print(f"Number of tiles: {n_tiles}")
print(f"Actual replicates: {actual_reps}")
print(f"Gaussianization method: {meta.get('gaussianize_method', 'NOT SPECIFIED')}")


print(f"\nData shape: {Xreal_np.shape}")
print(f"Number of tiles: {n_tiles}")
print(f"Actual replicates: {actual_reps}")
print(f"Gaussianization method: {meta.get('gaussianize_method', 'NOT SPECIFIED')}")
print(f"Deseasonalization: {meta.get('deseasonalization_method', 'NOT SPECIFIED')}")

# Check data statistics - SEPARATED BY X1 (Tmin) and X2 (Tmax)
tile0 = Xreal_np[0, :, :, :2*actual_reps]
tmin_tile0 = tile0[:, :, 0::2]  # Even channels
tmax_tile0 = tile0[:, :, 1::2]  # Odd channels

print(f"\nTile 0 statistics:")
print(f"  X1 (Tmin): mean={np.nanmean(tmin_tile0):.6f}, std={np.nanstd(tmin_tile0):.6f}")
print(f"  X2 (Tmax): mean={np.nanmean(tmax_tile0):.6f}, std={np.nanstd(tmax_tile0):.6f}")
print(f"  Combined:  mean={np.nanmean(tile0):.6f}, std={np.nanstd(tile0):.6f}")
print(f"  Range: [{np.nanmin(tile0):.6f}, {np.nanmax(tile0):.6f}]")
print(f"  Has NaN: {np.any(np.isnan(tile0))}")
print(f"  Has Inf: {np.any(np.isinf(tile0))}")

if abs(np.nanmean(tile0)) > 0.5 or np.nanstd(tile0) < 0.5:
    print(f"\n  ❌ WARNING: Data doesn't look Gaussianized!")
    print(f"     Expected: mean≈0, std≈1")
    print(f"     Got: mean={np.nanmean(tile0):.3f}, std={np.nanstd(tile0):.3f}")
else:
    print(f"\n  ✅ Data appears properly Gaussianized")

Xreal = jnp.array(Xreal_np, dtype=jnp.float64)

# =====================================================================
# Rebuild model
# =====================================================================
print("\n" + "="*70)
print("REBUILDING MODEL")
print("="*70)

summary_net = CNNDeepSetModel(
    conv_channels=summary_network_config['conv_channels'],
    conv_kernels=summary_network_config['conv_kernels'],
    phi_sizes=summary_network_config['phi_sizes'],  
    rho_sizes=summary_network_config['rho_sizes']
)

num_params = len(parameter_names)
inference_net = bf.networks.CouplingFlow(
    num_params=num_params,
    num_coupling_layers=inference_network_config['num_coupling_layers']
)

adapter = (
    bf.adapters.Adapter()
    .to_array()
    .rename("x", "summary_variables")
    .rename("theta", "inference_variables")
)

approximator = bf.approximators.ContinuousApproximator(
    summary_network=summary_net,
    inference_network=inference_net,
    adapter=adapter,
)

optimizer = keras.optimizers.AdamW(learning_rate=0.001)
approximator.compile(optimizer=optimizer)

dummy_input = keras.ops.zeros((batch_size, GRID_SIZE, GRID_SIZE, 2 * MAX_nr_replicates))
_ = summary_net(dummy_input)

approximator.build({
    "summary_variables": (batch_size, GRID_SIZE, GRID_SIZE, 2 * MAX_nr_replicates),
    "inference_variables": (batch_size, num_params),
})

approximator.load_weights(model_path)
print("[LOAD] ✓ Weights loaded")

dummy_data = {
    "x": np.zeros((1, GRID_SIZE, GRID_SIZE, 2 * MAX_nr_replicates), dtype=np.float64),
    "theta": np.zeros((1, num_params), dtype=np.float64)
}
_ = approximator.adapter(dummy_data, inverse=False)
print("[INIT] ✓ Adapter initialized")

# =====================================================================
# STEP 1: CNN summaries for REAL data
# =====================================================================
print("\n" + "="*70)
print("STEP 1: CNN SUMMARIES - REAL DATA")
print("="*70)

Xreal_for_inference = np.array(Xreal)
# Batch over tiles to avoid OOM — 121 tiles × R reps is too big for one conv call
cnn_batch_size = 6   # tiles per batch; lower if still OOM
cnn_real_list = []
for b in range(0, n_tiles, cnn_batch_size):
    end = min(b + cnn_batch_size, n_tiles)
    batch = summary_net(Xreal_for_inference[b:end])
    cnn_real_list.append(np.array(batch))
    gc.collect()
cnn_real_np = np.concatenate(cnn_real_list, axis=0)
# cnn_real = summary_net(Xreal_for_inference)
# cnn_real_np = np.array(cnn_real)

print(f"\nReal data CNN summaries:")
print(f"  Shape: {cnn_real_np.shape}")
print(f"  Mean: {np.nanmean(cnn_real_np):.4f}")
print(f"  Std:  {np.nanstd(cnn_real_np):.4f}")
print(f"  Range: [{np.nanmin(cnn_real_np):.4f}, {np.nanmax(cnn_real_np):.4f}]")

np.save(os.path.join(results_dir, "cnn_summaries_real.npy"), cnn_real_np)

# =====================================================================
# STEP 2: Generate synthetic data with SAME R
# =====================================================================
print("\n" + "="*70)
print("STEP 2: CNN SUMMARIES - SYNTHETIC DATA")
print("="*70)

n_synthetic = 1000
print(f"\nGenerating {n_synthetic} synthetic samples...")
print(f"  Using FIXED R = {actual_reps} (same as real data)")

key = jax.random.PRNGKey(42)
keys = jax.random.split(key, n_synthetic)

synthetic_params = vectorized_sample_prior(keys, bounds_tuple)
synthetic_params_np = np.array(synthetic_params)

sim_keys = jax.random.split(jax.random.PRNGKey(123), n_synthetic)
# X_synthetic = yan_simulator(
#     synthetic_params,
#     sim_keys,
#     GRID_SIZE,
#     actual_reps,
#     actual_reps
# )
# X_synthetic_np = np.array(X_synthetic)

batch_size_sim = 100
X_synthetic_list = []
for b in range(0, n_synthetic, batch_size_sim):
    end = min(b + batch_size_sim, n_synthetic)
    X_batch = yan_simulator(
        synthetic_params[b:end],
        sim_keys[b:end],
        GRID_SIZE,
        actual_reps,
        actual_reps,
    )
    X_synthetic_list.append(np.array(X_batch))
    del X_batch
    gc.collect()

X_synthetic_np = np.concatenate(X_synthetic_list, axis=0)   # ← rename here
del X_synthetic_list
gc.collect()

# Pad
if X_synthetic_np.shape[-1] < 2 * MAX_nr_replicates:
    padding = 2 * MAX_nr_replicates - X_synthetic_np.shape[-1]
    X_synthetic_padded = np.pad(
        X_synthetic_np,
        ((0, 0), (0, 0), (0, 0), (0, padding)),
        mode='constant',
        constant_values=0
    )
else:
    X_synthetic_padded = X_synthetic_np

print(f"  Synthetic shape: {X_synthetic_padded.shape}")

# Compute CNN summaries
print(f"\nComputing CNN summaries...")
batch_size_cnn = 50
n_batches = (n_synthetic + batch_size_cnn - 1) // batch_size_cnn

cnn_synthetic_list = []
for batch_idx in range(n_batches):
    start_idx = batch_idx * batch_size_cnn
    end_idx = min(start_idx + batch_size_cnn, n_synthetic)
    batch_data = X_synthetic_padded[start_idx:end_idx]
    batch_summaries = summary_net(batch_data)
    cnn_synthetic_list.append(np.array(batch_summaries))

cnn_synthetic_np = np.concatenate(cnn_synthetic_list, axis=0)

print(f"\nSynthetic data CNN summaries:")
print(f"  Shape: {cnn_synthetic_np.shape}")
print(f"  Mean: {np.nanmean(cnn_synthetic_np):.4f}")
print(f"  Std:  {np.nanstd(cnn_synthetic_np):.4f}")
print(f"  Range: [{np.nanmin(cnn_synthetic_np):.4f}, {np.nanmax(cnn_synthetic_np):.4f}]")

np.save(os.path.join(results_dir, "cnn_summaries_synthetic.npy"), cnn_synthetic_np)
np.save(os.path.join(results_dir, "synthetic_params.npy"), synthetic_params_np)

# =====================================================================
# CRITICAL COMPARISON
# =====================================================================
print("\n" + "="*70)
print("⚠️  CRITICAL: CNN SUMMARY DISTRIBUTION COMPARISON")
print("="*70)

real_mean = np.nanmean(cnn_real_np)
real_std = np.nanstd(cnn_real_np)
synth_mean = np.nanmean(cnn_synthetic_np)
synth_std = np.nanstd(cnn_synthetic_np)

ratio_mean = abs(real_mean - synth_mean) / synth_std
ratio_std = real_std / synth_std

print(f"\nDistribution comparison:")
print(f"  Real:      mean={real_mean:+.4f}, std={real_std:.4f}")
print(f"  Synthetic: mean={synth_mean:+.4f}, std={synth_std:.4f}")
print(f"\n  Mean difference: {abs(real_mean - synth_mean):.4f} ({ratio_mean:.2f} synthetic stds)")
print(f"  Std ratio: {ratio_std:.2f}x")

mismatch_status = "GOOD"
if ratio_mean > 3:
    print(f"\n  ❌ SEVERE MISMATCH: Real mean is {ratio_mean:.1f} stds away from synthetic!")
    print(f"     This will cause all-NaN posteriors.")
    mismatch_status = "SEVERE"
elif ratio_mean > 1:
    print(f"\n  ⚠️  MODERATE MISMATCH: Real mean is {ratio_mean:.1f} stds away")
    mismatch_status = "MODERATE"

if ratio_std > 2 or ratio_std < 0.5:
    print(f"  ❌ SEVERE MISMATCH: Real std is {ratio_std:.1f}x synthetic std!")
    print(f"     This will cause all-NaN posteriors.")
    mismatch_status = "SEVERE"
elif ratio_std > 1.5 or ratio_std < 0.7:
    print(f"  ⚠️  MODERATE MISMATCH: Real std is {ratio_std:.1f}x synthetic std")
    if mismatch_status != "SEVERE":
        mismatch_status = "MODERATE"

if ratio_mean < 1 and 0.7 < ratio_std < 1.5:
    print(f"\n  ✅ Distributions are reasonably close - inference should work!")
    mismatch_status = "GOOD"

# Save diagnostic report
diagnostic_file = os.path.join(results_dir, "diagnostic_report.txt")
with open(diagnostic_file, 'w') as f:
    f.write("="*80 + "\n")
    f.write("REGION 2 DIAGNOSTIC REPORT\n")
    f.write("="*80 + "\n\n")
    
    f.write("DATA INFORMATION:\n")
    f.write("-"*80 + "\n")
    f.write(f"Number of tiles: {n_tiles}\n")
    f.write(f"Actual replicates: {actual_reps}\n")
    f.write(f"Gaussianization method: {meta.get('gaussianize_method', 'NOT SPECIFIED')}\n")
    f.write(f"Deseasonalization: {meta.get('deseasonalization_method', 'NOT SPECIFIED')}\n\n")
    
    f.write("Tile 0 statistics:\n")
    f.write(f"  X1 (Tmin): mean={np.nanmean(tmin_tile0):.6f}, std={np.nanstd(tmin_tile0):.6f}\n")
    f.write(f"  X2 (Tmax): mean={np.nanmean(tmax_tile0):.6f}, std={np.nanstd(tmax_tile0):.6f}\n")
    f.write(f"  Combined:  mean={np.nanmean(tile0):.6f}, std={np.nanstd(tile0):.6f}\n\n")
    
    f.write("CNN SUMMARY COMPARISON:\n")
    f.write("-"*80 + "\n")
    f.write(f"Real data CNN:\n")
    f.write(f"  Mean: {real_mean:+.4f}\n")
    f.write(f"  Std:  {real_std:.4f}\n")
    f.write(f"  Range: [{np.nanmin(cnn_real_np):.4f}, {np.nanmax(cnn_real_np):.4f}]\n\n")
    f.write(f"Synthetic data CNN:\n")
    f.write(f"  Mean: {synth_mean:+.4f}\n")
    f.write(f"  Std:  {synth_std:.4f}\n")
    f.write(f"  Range: [{np.nanmin(cnn_synthetic_np):.4f}, {np.nanmax(cnn_synthetic_np):.4f}]\n\n")
    f.write(f"Mismatch metrics:\n")
    f.write(f"  Mean difference: {abs(real_mean - synth_mean):.4f} ({ratio_mean:.2f} stds)\n")
    f.write(f"  Std ratio: {ratio_std:.2f}x\n")
    f.write(f"  Status: {mismatch_status}\n\n")

print(f"\n[SAVED] {diagnostic_file}")

# =====================================================================
# STEP 3: Plot CNN summary distributions
# =====================================================================
print("\n" + "="*70)
print("STEP 3: PLOTTING CNN SUMMARY DISTRIBUTIONS")
print("="*70)

tile_colors = plt.cm.tab20(np.linspace(0, 1, n_tiles))

for panel_idx in range(3):
    start_idx = panel_idx * 10
    end_idx = min(start_idx + 10, 30)
    
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()
    
    for i, summary_idx in enumerate(range(start_idx, end_idx)):
        ax = axes[i]
        
        synthetic_vals = cnn_synthetic_np[:, summary_idx]
        synthetic_vals_clean = synthetic_vals[~np.isnan(synthetic_vals)]
        
        if len(synthetic_vals_clean) > 10:
            ax.hist(synthetic_vals_clean, bins=30, alpha=0.3, 
                   color='gray', density=True, label='Synthetic')
            
            try:
                kde = gaussian_kde(synthetic_vals_clean)
                x_range = np.linspace(synthetic_vals_clean.min(), 
                                     synthetic_vals_clean.max(), 200)
                ax.plot(x_range, kde(x_range), 'k-', lw=2, label='KDE')
            except:
                pass
            
            for tile_idx in range(n_tiles):
                real_val = cnn_real_np[tile_idx, summary_idx]
                if not np.isnan(real_val):
                    ax.axvline(real_val, color=tile_colors[tile_idx], 
                             linestyle='--', linewidth=2, alpha=0.7,
                             label=f'Tile {tile_idx}' if i == 0 else '')
        
        ax.set_title(f'Summary {summary_idx}', fontweight='bold')
        ax.set_xlabel('Value')
        ax.set_ylabel('Density')
        ax.grid(True, alpha=0.3)
        
        if i == 0:
            ax.legend(fontsize=5, loc='upper right', ncol=2)
    
    for i in range(end_idx - start_idx, 10):
        axes[i].axis('off')
    
    plt.suptitle(f'CNN Summary Distributions: {start_idx}-{end_idx-1} ({n_tiles} tiles)',
                fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    plot_filename = os.path.join(plots_dir, f'cnn_summary_distributions_panel_{panel_idx+1}.png')
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"[PLOT] ✓ Panel {panel_idx+1}")

# =====================================================================
# STEP 4: Run inference
# =====================================================================
print("\n" + "="*70)
print("STEP 4: RUNNING INFERENCE")
print("="*70)

real_datasets = {"Xreal": Xreal_for_inference}

n_post = 1000
posteriors = sample_posteriors(
    approximator, 
    real_datasets, 
    n_post=n_post,
    batch_size=20
)

samples = posteriors['Xreal']
print(f"\nPosterior shape: {samples.shape}")

# Check for NaN
n_nan = np.sum(np.isnan(samples))
n_total = samples.size
print(f"NaN count (unconstrained): {n_nan}/{n_total} ({100*n_nan/n_total:.2f}%)")

# =====================================================================
# STEP 5: Transform to constrained space
# =====================================================================
print("\n" + "="*70)
print("STEP 5: TRANSFORMING TO CONSTRAINED SPACE")
print("="*70)

vmapped_transform = jax.jit(
    jax.vmap(unconstrained_to_constrained_yan, in_axes=(0, None))
)

shp = samples.shape
flat = samples.reshape(-1, shp[-1])
flat_bt = vmapped_transform(jnp.array(flat), bounds_tuple)
posteriors_bt = np.array(flat_bt).reshape(shp)

n_nan_after = np.sum(np.isnan(posteriors_bt))
print(f"NaN after transform: {n_nan_after}/{posteriors_bt.size} ({100*n_nan_after/posteriors_bt.size:.2f}%)")

np.save(os.path.join(results_dir, "posteriors_constrained.npy"), posteriors_bt)

# =====================================================================
# STEP 6: Compute statistics (WITH VALID COUNTS)
# =====================================================================
print("\n" + "="*70)
print("STEP 6: COMPUTING POSTERIOR STATISTICS")
print("="*70)

post_means   = np.nanmean(posteriors_bt,   axis=1)
post_medians = np.nanmedian(posteriors_bt, axis=1)
post_stds    = np.nanstd(posteriors_bt,    axis=1)
post_q025    = np.nanpercentile(posteriors_bt, 2.5,  axis=1)
post_q975    = np.nanpercentile(posteriors_bt, 97.5, axis=1)
valid_counts = np.sum(~np.isnan(posteriors_bt), axis=1)  # (n_tiles, n_params)

np.save(os.path.join(results_dir, "posterior_means.npy"),   post_means)
np.save(os.path.join(results_dir, "posterior_medians.npy"), post_medians)
np.save(os.path.join(results_dir, "posterior_stds.npy"),    post_stds)
np.save(os.path.join(results_dir, "posterior_q025.npy"),    post_q025)
np.save(os.path.join(results_dir, "posterior_q975.npy"),    post_q975)
np.save(os.path.join(results_dir, "valid_counts.npy"),      valid_counts)

# Console summary (MAP column added after STEP 6B runs)
print("\nPosterior summary (across tiles):")
print(f"{'Parameter':<10} {'Avg n_valid':<12} {'Mean':<12} {'Std':<10}")
print("-" * 50)
for p_idx, p_name in enumerate(parameter_names):
    means     = post_means[:, p_idx]
    avg_valid = np.mean(valid_counts[:, p_idx])
    if not np.all(np.isnan(means)):
        print(f"{p_name:<10} {avg_valid:<12.0f} {np.nanmean(means):<12.4f} "
              f"{np.nanstd(means):<10.4f}")
    else:
        print(f"{p_name:<10} {avg_valid:<12.0f} {'ALL NaN':<12} {'-':<10}")

# =====================================================================
# STEP 6B: MAP ESTIMATES via argmax log p^hat(theta | X)
# =====================================================================
print("\n" + "="*70)
print("STEP 6B: COMPUTING MAP ESTIMATES")
print("  theta_MAP = argmax_{i=1..1000} log p^hat(theta_i | X_real)")
print("="*70)

def compute_map_from_posterior_samples(approximator, samples_unconstrained,
                                        x_obs, batch_size=10):
    n_tiles, n_samples, n_params = samples_unconstrained.shape
    log_probs_all = np.full((n_tiles, n_samples), np.nan)
    map_indices   = np.full(n_tiles, -1, dtype=int)

    for tile_idx in range(n_tiles):
        print(f"  [MAP] Tile {tile_idx}: evaluating log p^hat "
              f"for {n_samples} samples (batch_size={batch_size})...")

        x_tile = x_obs[tile_idx:tile_idx+1]
        tile_log_probs = []

        for i in range(0, n_samples, batch_size):
            batch_theta = samples_unconstrained[tile_idx, i:i+batch_size, :]
            B = batch_theta.shape[0]
            batch_x = np.repeat(x_tile, B, axis=0)

            combined = {
                "x":     batch_x,
                "theta": batch_theta,
            }
            lp = approximator.log_prob(data=combined)
            tile_log_probs.append(np.array(lp))

            # ── same trick as simulate_fixed_R_datasets ──────────
            del batch_x, batch_theta, combined, lp
            gc.collect()

        tile_log_probs = np.concatenate(tile_log_probs)
        log_probs_all[tile_idx, :] = tile_log_probs

        valid = ~np.isnan(tile_log_probs)
        if valid.sum() > 0:
            best_idx = int(np.argmax(np.where(valid, tile_log_probs, -np.inf)))
            map_indices[tile_idx] = best_idx
            print(f"    argmax index : {best_idx}")
            print(f"    log p^hat    : {tile_log_probs[best_idx]:.4f}")
            print(f"    range        : [{np.nanmin(tile_log_probs):.4f},"
                  f" {np.nanmax(tile_log_probs):.4f}]")
        else:
            print(f"    ⚠️  All NaN for tile {tile_idx}")

        # ── free tile memory before next tile ────────────────────
        del tile_log_probs
        gc.collect()

    map_unconstrained = np.array([
        samples_unconstrained[t, map_indices[t], :]
        if map_indices[t] >= 0 else np.full(n_params, np.nan)
        for t in range(n_tiles)
    ])
    return map_indices, map_unconstrained, log_probs_all



map_indices, map_unconstrained, log_probs_all = compute_map_from_posterior_samples(
    approximator=approximator,
    samples_unconstrained=samples,       # (n_tiles, 1000, n_params) unconstrained
    x_obs=Xreal_for_inference,           # (n_tiles, 16, 16, 2*MAX_R)
    batch_size=10 # small: 10 × 3000 reps = 30,000 obs per CNN call
)


# Transform MAP to constrained space: (n_tiles, n_params)
print("\n  Transforming MAP to constrained space...")
map_constrained = np.array(
    vmapped_transform(jnp.array(map_unconstrained), bounds_tuple)
)

np.save(os.path.join(results_dir, "posterior_map_indices.npy"),    map_indices)
np.save(os.path.join(results_dir, "posterior_map_constrained.npy"), map_constrained)
np.save(os.path.join(results_dir, "posterior_log_probs_all.npy"),  log_probs_all)

# Print Mean vs Median vs MAP
print("\nMean vs Median vs MAP (averaged across tiles):")
print(f"{'Parameter':<10} {'Mean':<12} {'Median':<12} {'MAP':<12}")
print("-" * 48)
for p_idx, p_name in enumerate(parameter_names):
    mn   = np.nanmean(post_means[:,     p_idx])
    med  = np.nanmean(post_medians[:,   p_idx])
    map_ = np.nanmean(map_constrained[:, p_idx])
    print(f"{p_name:<10} {mn:<12.4f} {med:<12.4f} {map_:<12.4f}")


# ── Write summary table: Mean + Median + MAP + CI ────────────
summary_file = os.path.join(results_dir, "posterior_summary.txt")
with open(summary_file, 'w') as f:
    f.write("="*150 + "\n")
    f.write(f"POSTERIOR SUMMARY: MEAN, MEDIAN, MAP, AND 95% CI ({n_tiles} TILES)\n")
    f.write("="*150 + "\n\n")

    for tile_idx in range(n_tiles):
        tile_info = tiles[tile_idx]
        f.write(f"\n{'='*150}\n")
        f.write(f"TILE {tile_idx}\n")

        if 'lat_min_deg' in tile_info:
            f.write(f"Latitude:  [{tile_info['lat_min_deg']:.2f}, "
                    f"{tile_info['lat_max_deg']:.2f}]°N\n")
            f.write(f"Longitude: [{tile_info['lon_min_deg']:.2f}, "
                    f"{tile_info['lon_max_deg']:.2f}]°E\n")
        elif 'lat_min' in tile_info:
            f.write(f"Latitude:  [{tile_info['lat_min']:.2f}, "
                    f"{tile_info['lat_max']:.2f}]°N\n")
            f.write(f"Longitude: [{tile_info['lon_min']:.2f}, "
                    f"{tile_info['lon_max']:.2f}]°E\n")
        else:
            f.write("Coordinates: Not available\n")

        f.write(f"{'='*150}\n\n")
        f.write(f"{'Parameter':<10} {'n_valid':<10} {'Mean':<12} {'Median':<12} "
                f"{'MAP':<12} {'95% CI':<30} {'Std':<10}\n")
        f.write(f"{'-'*150}\n")

        for p_idx, p_name in enumerate(parameter_names):
            n_valid    = valid_counts[tile_idx, p_idx]
            mean_val   = post_means[tile_idx, p_idx]
            median_val = post_medians[tile_idx, p_idx]
            map_val    = map_constrained[tile_idx, p_idx]
            q025_val   = post_q025[tile_idx, p_idx]
            q975_val   = post_q975[tile_idx, p_idx]
            std_val    = post_stds[tile_idx, p_idx]
            ci_str     = f"[{q025_val:.4f}, {q975_val:.4f}]"

            f.write(f"{p_name:<10} {n_valid:<10} {mean_val:>11.4f} "
                    f"{median_val:>11.4f} {map_val:>11.4f} "
                    f"{ci_str:<30} {std_val:>9.4f}\n")
        f.write("\n")

print(f"[SAVED] {summary_file}")

# =====================================================================
# STEP 7: Individual posterior plots (NO RESTRICTIONS - just remove NaNs)
# =====================================================================
print("\n" + "="*70)
print("STEP 7: PLOTTING INDIVIDUAL POSTERIORS")
print("="*70)

for tile_idx in range(n_tiles):
    tile_info = tiles[tile_idx]
    
    # Extract coordinates - handle both formats
    lat_min = tile_info.get('lat_min_deg', tile_info.get('lat_min', 0.0))
    lat_max = tile_info.get('lat_max_deg', tile_info.get('lat_max', 1.0))
    lon_min = tile_info.get('lon_min_deg', tile_info.get('lon_min', 0.0))
    lon_max = tile_info.get('lon_max_deg', tile_info.get('lon_max', 1.0))
    
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()
    
    for p_idx, p_name in enumerate(parameter_names):
        ax = axes[p_idx]
        
        param_samples = posteriors_bt[tile_idx, :, p_idx]
        param_samples_valid = param_samples[~np.isnan(param_samples)]
        n_valid = len(param_samples_valid)
        n_total = len(param_samples)
        
        if n_valid > 0:
            ax.hist(param_samples_valid, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
            
            mean_val = post_means[tile_idx, p_idx]
            median_val = post_medians[tile_idx, p_idx]
            q025_val = post_q025[tile_idx, p_idx]
            q975_val = post_q975[tile_idx, p_idx]
            
            ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.3f}')
            ax.axvline(median_val, color='green', linestyle='-', linewidth=2, label=f'Median: {median_val:.3f}')
            ax.axvline(q025_val, color='orange', linestyle=':', linewidth=1.5, alpha=0.7)
            ax.axvline(q975_val, color='orange', linestyle=':', linewidth=1.5, alpha=0.7, 
                      label=f'95% CI: [{q025_val:.3f}, {q975_val:.3f}]')
            
            ax.set_title(f'{p_name}\n(n={n_valid}/{n_total})', fontweight='bold', fontsize=11)
            ax.set_xlabel('Value', fontsize=10)
            ax.set_ylabel('Count', fontsize=10)
            ax.legend(fontsize=7, loc='upper right')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, f'{p_name}\nAll NaN\n(0/{n_total})', 
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=12, color='red', fontweight='bold')
            ax.set_xticks([])
            ax.set_yticks([])
    
    plt.suptitle(
        f"Tile {tile_idx}: All Parameter Posteriors\n"
        f"Lat: [{lat_min:.1f}, {lat_max:.1f}]°N, "
        f"Lon: [{lon_min:.1f}, {lon_max:.1f}]°E",
        fontsize=16, fontweight='bold'
    )
    plt.tight_layout()
    
    filename = os.path.join(individual_plots_dir, f"tile{tile_idx}_all_posteriors.png")
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"[PLOT] ✓ Tile {tile_idx}")
# =====================================================================
# STEP 8: Pairplots (selected tiles)
# =====================================================================
print("\n" + "="*70)
print("STEP 8: CREATING PAIRPLOTS")
print("="*70)

if n_tiles >= 4:
    selected_tiles_pairplot = [0, n_tiles//2, n_tiles-2, n_tiles-1]
else:
    selected_tiles_pairplot = list(range(n_tiles))

print(f"Selected tiles for pairplots: {selected_tiles_pairplot}")

for tile_idx in selected_tiles_pairplot:
    print(f"\n[PAIRPLOT] Tile {tile_idx}...")
    
    tile_info = tiles[tile_idx]
    
    # Extract coordinates - handle both formats
    lat_min = tile_info.get('lat_min_deg', tile_info.get('lat_min', 0.0))
    lat_max = tile_info.get('lat_max_deg', tile_info.get('lat_max', 1.0))
    lon_min = tile_info.get('lon_min_deg', tile_info.get('lon_min', 0.0))
    lon_max = tile_info.get('lon_max_deg', tile_info.get('lon_max', 1.0))
    
    tile_samples = posteriors_bt[tile_idx, :, :]  # (1000, 10)
    
    valid_mask = ~np.any(np.isnan(tile_samples), axis=1)
    tile_samples_valid = tile_samples[valid_mask]
    
    print(f"  Valid samples: {tile_samples_valid.shape[0]}/{n_post}")
    
    if tile_samples_valid.shape[0] < 10:
        print(f"  ⚠️  Too few valid samples, skipping pairplot")
        continue
    
    n_params = len(parameter_names)
    fig, axes = plt.subplots(n_params, n_params, figsize=(25, 25))
    
    for i in range(n_params):
        for j in range(n_params):
            ax = axes[i, j]
            
            if i == j:
                ax.hist(tile_samples_valid[:, i], bins=30, alpha=0.7, 
                       color='steelblue', edgecolor='black')
                ax.set_ylabel('')
                if i < n_params - 1:
                    ax.set_xticks([])
            else:
                ax.scatter(tile_samples_valid[:, j], tile_samples_valid[:, i], 
                          s=5, alpha=0.3, color='steelblue')
                
                if len(tile_samples_valid) > 2:
                    corr = np.corrcoef(tile_samples_valid[:, j], tile_samples_valid[:, i])[0, 1]
                    if not np.isnan(corr):
                        ax.text(0.05, 0.95, f'ρ={corr:.2f}', 
                               transform=ax.transAxes, fontsize=8,
                               verticalalignment='top',
                               bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
                
                if i < n_params - 1:
                    ax.set_xticks([])
                if j > 0:
                    ax.set_yticks([])
            
            if i == n_params - 1:
                ax.set_xlabel(parameter_names[j], fontsize=10, fontweight='bold')
            if j == 0:
                ax.set_ylabel(parameter_names[i], fontsize=10, fontweight='bold')
            
            ax.grid(True, alpha=0.2)
    
    plt.suptitle(
        f"Tile {tile_idx}: Parameter Pairplot (n={tile_samples_valid.shape[0]} valid samples)\n"
        f"Lat: [{lat_min:.1f}, {lat_max:.1f}]°N, "
        f"Lon: [{lon_min:.1f}, {lon_max:.1f}]°E",
        fontsize=18, fontweight='bold'
    )
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    
    filename = os.path.join(plots_dir, f"pairplot_tile{tile_idx}.png")
    plt.savefig(filename, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"[PLOT] ✓ Saved: {filename}")

n_pairplots = len([t for t in selected_tiles_pairplot 
                   if np.sum(~np.any(np.isnan(posteriors_bt[t, :, :]), axis=1)) >= 10])
print(f"\n[PAIRPLOT] Created {n_pairplots} pairplots")

# =====================================================================
# STEP 9: Parameter Correlation Matrices
# =====================================================================
print("\n" + "="*70)
print("STEP 9: PLOTTING PARAMETER CORRELATIONS")
print("="*70)

# 9A: Global correlation
print("\n[CORRELATION] Computing global correlation matrix...")

all_samples = posteriors_bt.reshape(-1, num_params)
valid_mask_global = ~np.any(np.isnan(all_samples), axis=1)
valid_samples_global = all_samples[valid_mask_global]

print(f"  Valid samples (global): {valid_samples_global.shape[0]}/{all_samples.shape[0]}")

if valid_samples_global.shape[0] > 50:
    corr_matrix_global = np.corrcoef(valid_samples_global.T)
    
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr_matrix_global, cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')
    
    ax.set_xticks(range(len(parameter_names)))
    ax.set_yticks(range(len(parameter_names)))
    ax.set_xticklabels(parameter_names, rotation=45, ha='right', fontsize=11)
    ax.set_yticklabels(parameter_names, fontsize=11)
    
    for i in range(len(parameter_names)):
        for j in range(len(parameter_names)):
            text = ax.text(j, i, f'{corr_matrix_global[i, j]:.2f}',
                          ha="center", va="center", 
                          color="white" if abs(corr_matrix_global[i, j]) > 0.5 else "black",
                          fontsize=9)
    
    ax.set_title(f"Global Parameter Correlation Matrix\n"
                f"(All {n_tiles} tiles combined, n={valid_samples_global.shape[0]} valid samples)", 
                fontsize=14, fontweight='bold')
    plt.colorbar(im, ax=ax, label='Correlation Coefficient', fraction=0.046)
    plt.tight_layout()
    
    filename = os.path.join(plots_dir, "correlation_global.png")
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[PLOT] ✓ Saved: {filename}")
else:
    print("  ⚠️  Too few valid samples for global correlation")

# 9B: Per-tile correlations
print("\n[CORRELATION] Computing per-tile correlation matrices...")

selected_tiles_corr = selected_tiles_pairplot

for tile_idx in selected_tiles_corr:
    print(f"\n[CORRELATION] Tile {tile_idx}...")
    
    tile_info = tiles[tile_idx]
    
    # Extract coordinates - handle both formats
    lat_min = tile_info.get('lat_min_deg', tile_info.get('lat_min', 0.0))
    lat_max = tile_info.get('lat_max_deg', tile_info.get('lat_max', 1.0))
    lon_min = tile_info.get('lon_min_deg', tile_info.get('lon_min', 0.0))
    lon_max = tile_info.get('lon_max_deg', tile_info.get('lon_max', 1.0))
    
    tile_samples = posteriors_bt[tile_idx, :, :]
    
    valid_mask = ~np.any(np.isnan(tile_samples), axis=1)
    tile_valid = tile_samples[valid_mask]
    
    print(f"  Valid samples: {tile_valid.shape[0]}/1000")
    
    if tile_valid.shape[0] < 50:
        print(f"  ⚠️  Too few valid samples, skipping correlation plot")
        continue
    
    corr_matrix = np.corrcoef(tile_valid.T)
    
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')
    
    ax.set_xticks(range(len(parameter_names)))
    ax.set_yticks(range(len(parameter_names)))
    ax.set_xticklabels(parameter_names, rotation=45, ha='right', fontsize=11)
    ax.set_yticklabels(parameter_names, fontsize=11)
    
    for i in range(len(parameter_names)):
        for j in range(len(parameter_names)):
            text = ax.text(j, i, f'{corr_matrix[i, j]:.2f}',
                          ha="center", va="center", 
                          color="white" if abs(corr_matrix[i, j]) > 0.5 else "black",
                          fontsize=9)
    
    ax.set_title(
        f"Tile {tile_idx}: Parameter Correlation Matrix\n"
        f"Lat: [{lat_min:.1f}, {lat_max:.1f}]°N, "
        f"Lon: [{lon_min:.1f}, {lon_max:.1f}]°E\n"
        f"(n={tile_valid.shape[0]} valid samples)",
        fontsize=14, fontweight='bold', pad=20
    )
    
    plt.colorbar(im, ax=ax, label='Correlation Coefficient', fraction=0.046)
    plt.tight_layout()
    
    filename = os.path.join(plots_dir, f"correlation_tile{tile_idx}.png")
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"[PLOT] ✓ Saved: {filename}")

n_corr_plots = len([t for t in selected_tiles_corr 
                    if np.sum(~np.any(np.isnan(posteriors_bt[t, :, :]), axis=1)) >= 50])
print(f"\n[CORRELATION] Created 1 global + {n_corr_plots} per-tile correlation plots")


# =====================================================================
# STEP 10: Real vs Synthetic Comparison
#   Part A: Pixel-wise spatial maps (Std, 95th pct, IQR — skip Median)
#   Part B: Flattened marginal distribution comparison (all pixels × all reps)
# =====================================================================
print("\n" + "="*70)
print("STEP 10: REAL VS SYNTHETIC COMPARISON")
print("="*70)

selected_tiles = [0, 4, n_tiles-2, n_tiles-1]

tiles_with_valid_medians = []
for tile_idx in range(n_tiles):
    if not np.any(np.isnan(post_medians[tile_idx, :])):
        tiles_with_valid_medians.append(tile_idx)
    else:
        nan_params = [parameter_names[i] for i in range(num_params)
                      if np.isnan(post_medians[tile_idx, i])]
        print(f"  ⚠️  Tile {tile_idx}: NaN medians for: {nan_params}")

print(f"\nTiles with all valid medians: {tiles_with_valid_medians}")

# ── Safe posterior medians ────────────────────────────────────
post_medians_safe = post_medians.copy()
for tile_idx in range(n_tiles):
    for p_idx in range(num_params):
        if np.isnan(post_medians_safe[tile_idx, p_idx]):
            bounds = bounds_tuple[p_idx]
            if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
                post_medians_safe[tile_idx, p_idx] = (bounds[0] + bounds[1]) / 2
            elif isinstance(bounds, (list, tuple)) and len(bounds) == 1:
                post_medians_safe[tile_idx, p_idx] = bounds[0]
            else:
                post_medians_safe[tile_idx, p_idx] = float(bounds)

# ── Simulate synthetic from posterior medians ─────────────────
key  = jax.random.PRNGKey(12345)
keys = jax.random.split(key, n_tiles)

print(f"\nGenerating synthetic data from posterior medians...")
print(f"  Tiles: {n_tiles}  |  R={actual_reps}  |  seed=12345")

# X_synthetic_median = yan_simulator(
#     jnp.array(post_medians_safe),
#     keys, GRID_SIZE, actual_reps, actual_reps
# )
# X_synthetic_median_np = np.array(X_synthetic_median)
# print(f"  Synthetic shape: {X_synthetic_median_np.shape}")
# np.save(os.path.join(results_dir, "synthetic_from_posteriors.npy"),
#         X_synthetic_median_np)

sim_batch = 6
X_syn_list = []
for b in range(0, n_tiles, sim_batch):
    end = min(b + sim_batch, n_tiles)
    Xb = yan_simulator(
        jnp.array(post_medians_safe[b:end]),
        keys[b:end], GRID_SIZE, actual_reps, actual_reps)
    X_syn_list.append(np.array(Xb))
    del Xb; gc.collect()
X_synthetic_median_np = np.concatenate(X_syn_list, axis=0)
del X_syn_list; gc.collect()

# ── Helpers ───────────────────────────────────────────────────
def extract_extremes(X_tile, R):
    tmin = X_tile[:, :, 0:2*R:2]   # (16, 16, R)
    tmax = X_tile[:, :, 1:2*R:2]   # (16, 16, R)
    return tmin, tmax

# Part A stats — skip Median (always ≈0 for Gaussianized real data)
STATS_A = {
    'Std':             lambda x: np.nanstd(x,              axis=2),
    '95th percentile': lambda x: np.nanpercentile(x, 95,   axis=2),
    'IQR (p75−p25)':   lambda x: (np.nanpercentile(x, 75, axis=2) -
                                   np.nanpercentile(x, 25, axis=2)),
}
n_stats_A    = len(STATS_A)
coords_rescaled = np.linspace(0, 1, GRID_SIZE)

tiles_to_plot = [t for t in selected_tiles if t in tiles_with_valid_medians]
if len(tiles_to_plot) == 0:
    tiles_to_plot = tiles_with_valid_medians[:4]
    print(f"  Using fallback tiles: {tiles_to_plot}")

# =====================================================================
# PART A: Pixel-wise spatial maps
# =====================================================================
print(f"\n[PART A] Spatial maps — Std, p95, IQR "
      f"({len(tiles_to_plot)} tiles × 2 fields)...")

for tile_idx in tiles_to_plot:
    print(f"  [PLOT A] Tile {tile_idx}...")

    tile_info = tiles[tile_idx]
    lat_min = tile_info.get('lat_min_deg', tile_info.get('lat_min', 0.0))
    lat_max = tile_info.get('lat_max_deg', tile_info.get('lat_max', 1.0))
    lon_min = tile_info.get('lon_min_deg', tile_info.get('lon_min', 0.0))
    lon_max = tile_info.get('lon_max_deg', tile_info.get('lon_max', 1.0))

    X_real  = Xreal_np[tile_idx]
    X_synth = X_synthetic_median_np[tile_idx]

    tmin_real,  tmax_real  = extract_extremes(X_real,  actual_reps)
    tmin_synth, tmax_synth = extract_extremes(X_synth, actual_reps)

    for field_name, real_data, synth_data in [
        ('Tmin', tmin_real,  tmin_synth),
        ('Tmax', tmax_real,  tmax_synth),
    ]:
        # 2 rows (Real / Simulated) × 3 cols (Std, p95, IQR)
        fig, axes = plt.subplots(2, n_stats_A, figsize=(18, 10))

        for col_idx, (stat_name, stat_fn) in enumerate(STATS_A.items()):
            real_stat  = stat_fn(real_data)
            synth_stat = stat_fn(synth_data)

            all_vals = np.concatenate([
                real_stat.flatten(), synth_stat.flatten()])
            all_vals = all_vals[~np.isnan(all_vals)]
            vmin = np.percentile(all_vals, 2)  if len(all_vals) > 0 else -1
            vmax = np.percentile(all_vals, 98) if len(all_vals) > 0 else  1

            for row_idx, (label, data_stat) in enumerate([
                ('Real',      real_stat),
                ('Simulated', synth_stat),
            ]):
                ax = axes[row_idx, col_idx]
                im = ax.pcolormesh(
                    coords_rescaled, coords_rescaled, data_stat,
                    cmap='viridis', vmin=vmin, vmax=vmax, shading='auto')
                ax.set_title(f'{label} — {stat_name}',
                             fontweight='bold', fontsize=10)
                ax.set_xlabel('Longitude (rescaled)', fontsize=8)
                ax.set_ylabel('Latitude (rescaled)',  fontsize=8)
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        plt.suptitle(
            f"Tile {tile_idx} — {field_name}: Real vs Simulated "
            f"[Spatial maps]\n"
            f"[{lat_min:.1f}°,{lat_max:.1f}°N] × "
            f"[{lon_min:.1f}°,{lon_max:.1f}°E]  |  R={actual_reps}\n"
            f"Same color scale per column  |  "
            f"Note: Median excluded (≈0 by construction for Gaussianized data)",
            fontsize=11, fontweight='bold')
        plt.tight_layout(rect=[0, 0, 1, 0.92])

        fname = os.path.join(
            plots_dir,
            f"real_vs_synthetic_spatial_tile{tile_idx}_{field_name}.png")
        plt.savefig(fname, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"    ✓ {fname.split('/')[-1]}")


# =====================================================================
# PART B: Spatial min/max per replicate distribution comparison
#   For each replicate r: compute spatial min and max across 16×16 pixels
#   Compare real vs synthetic distributions of these spatial extremes
#   Fields: Tmin (spatial min & max) and Tmax (spatial min & max)
# =====================================================================
print(f"\n[PART B] Spatial min/max per replicate distributions "
      f"({len(tiles_to_plot)} tiles)...")

from scipy.stats import gaussian_kde

for tile_idx in tiles_to_plot:
    print(f"  [PLOT B] Tile {tile_idx}...")

    tile_info = tiles[tile_idx]
    lat_min = tile_info.get('lat_min_deg', tile_info.get('lat_min', 0.0))
    lat_max = tile_info.get('lat_max_deg', tile_info.get('lat_max', 1.0))
    lon_min = tile_info.get('lon_min_deg', tile_info.get('lon_min', 0.0))
    lon_max = tile_info.get('lon_max_deg', tile_info.get('lon_max', 1.0))

    X_real  = Xreal_np[tile_idx]            # (16, 16, 2*R)
    X_synth = X_synthetic_median_np[tile_idx]

    tmin_real,  tmax_real  = extract_extremes(X_real,  actual_reps)
    tmin_synth, tmax_synth = extract_extremes(X_synth, actual_reps)
    # each shape: (16, 16, R)

    # ── Compute spatial min and max per replicate ─────────────
    # For each replicate r: min/max over the 16×16 spatial grid
    # Result shape: (R,)
    tmin_real_spmin  = np.nanmin(tmin_real,  axis=(0, 1))  # spatial min of Tmin
    tmin_real_spmax  = np.nanmax(tmin_real,  axis=(0, 1))  # spatial max of Tmin
    tmax_real_spmin  = np.nanmin(tmax_real,  axis=(0, 1))  # spatial min of Tmax
    tmax_real_spmax  = np.nanmax(tmax_real,  axis=(0, 1))  # spatial max of Tmax

    tmin_synth_spmin = np.nanmin(tmin_synth, axis=(0, 1))
    tmin_synth_spmax = np.nanmax(tmin_synth, axis=(0, 1))
    tmax_synth_spmin = np.nanmin(tmax_synth, axis=(0, 1))
    tmax_synth_spmax = np.nanmax(tmax_synth, axis=(0, 1))

    print(f"    R={actual_reps} replicates → {actual_reps} spatial min/max values each")

    # ── Figure: 4 rows × 3 cols ──────────────────────────────
    # Rows: Tmin spatial-min | Tmin spatial-max |
    #       Tmax spatial-min | Tmax spatial-max
    # Cols: Histogram | KDE | Q-Q
    fig, axes = plt.subplots(4, 3, figsize=(18, 22))

    row_configs = [
        ('Tmin', 'Spatial Min',
         tmin_real_spmin,  tmin_synth_spmin,
         'min over 16×16 pixels per replicate'),
        ('Tmin', 'Spatial Max',
         tmin_real_spmax,  tmin_synth_spmax,
         'max over 16×16 pixels per replicate'),
        ('Tmax', 'Spatial Min',
         tmax_real_spmin,  tmax_synth_spmin,
         'min over 16×16 pixels per replicate'),
        ('Tmax', 'Spatial Max',
         tmax_real_spmax,  tmax_synth_spmax,
         'max over 16×16 pixels per replicate'),
    ]

    for row_idx, (field_name, stat_name,
                  real_vals, synth_vals, subtitle) in enumerate(row_configs):

        real_clean  = real_vals[~np.isnan(real_vals)]
        synth_clean = synth_vals[~np.isnan(synth_vals)]

        all_vals = np.concatenate([real_clean, synth_clean])
        bins = np.linspace(np.percentile(all_vals, 0.5),
                           np.percentile(all_vals, 99.5), 60)
        x_grid = np.linspace(bins[0], bins[-1], 300)

        row_label = f'{field_name} — {stat_name}'

        # ── Col 0: Histogram ──────────────────────────────────
        ax = axes[row_idx, 0]
        ax.hist(real_clean,  bins=bins, density=True, alpha=0.50,
                color='steelblue', label='Real SST',  edgecolor='none')
        ax.hist(synth_clean, bins=bins, density=True, alpha=0.50,
                color='tomato',    label='Simulated', edgecolor='none')
        ax.set_xlabel('Value', fontsize=10)
        ax.set_ylabel('Density', fontsize=10)
        ax.set_title(f'{row_label}\nHistogram  ({subtitle})',
                     fontweight='bold', fontsize=9)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        # Summary stats
        stats_str = (
            f"Real:  μ={np.mean(real_clean):.3f}, "
            f"σ={np.std(real_clean):.3f}\n"
            f"Synth: μ={np.mean(synth_clean):.3f}, "
            f"σ={np.std(synth_clean):.3f}"
        )
        ax.text(0.02, 0.97, stats_str,
                transform=ax.transAxes, fontsize=7,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        # ── Col 1: KDE ────────────────────────────────────────
        ax = axes[row_idx, 1]
        try:
            kde_r = gaussian_kde(real_clean)
            ax.plot(x_grid, kde_r(x_grid), color='steelblue', lw=2,
                    label='Real SST')
            ax.fill_between(x_grid, kde_r(x_grid),
                            color='steelblue', alpha=0.15)
        except Exception:
            pass
        try:
            kde_s = gaussian_kde(synth_clean)
            ax.plot(x_grid, kde_s(x_grid), color='tomato', lw=2,
                    linestyle='--', label='Simulated')
            ax.fill_between(x_grid, kde_s(x_grid),
                            color='tomato', alpha=0.15)
        except Exception:
            pass
        ax.set_xlabel('Value', fontsize=10)
        ax.set_ylabel('Density', fontsize=10)
        ax.set_title(f'{row_label}\nKDE',
                     fontweight='bold', fontsize=9)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        # ── Col 2: Q-Q plot ───────────────────────────────────
        ax = axes[row_idx, 2]
        n_qq  = 200
        probs = np.linspace(0.01, 0.99, n_qq)
        q_r   = np.nanquantile(real_clean,  probs)
        q_s   = np.nanquantile(synth_clean, probs)

        ax.scatter(q_r, q_s, s=15, alpha=0.7,
                   color='steelblue', zorder=3, label='Quantiles')
        lim_lo = min(q_r.min(), q_s.min())
        lim_hi = max(q_r.max(), q_s.max())
        ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi],
                'k--', lw=1.5, label='y = x (perfect match)')
        ax.set_xlabel('Real SST quantiles',  fontsize=10)
        ax.set_ylabel('Simulated quantiles', fontsize=10)
        ax.set_title(f'{row_label}\nQ–Q plot ({n_qq} quantiles)',
                     fontweight='bold', fontsize=9)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.suptitle(
        f"Tile {tile_idx}: Spatial Min/Max per Replicate — Real vs Simulated\n"
        f"[{lat_min:.1f}°,{lat_max:.1f}°N] × "
        f"[{lon_min:.1f}°,{lon_max:.1f}°E]  |  R={actual_reps} replicates\n"
        f"Each value = min or max over {GRID_SIZE}×{GRID_SIZE} pixels "
        f"for one replicate  |  Posterior median parameters",
        fontsize=12, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    fname = os.path.join(
        plots_dir,
        f"real_vs_synthetic_spatial_extremes_tile{tile_idx}.png")
    plt.savefig(fname, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    ✓ {fname.split('/')[-1]}")

print(f"\n[STEP 10 PART B] ✓ Done.")
print(f"  {len(tiles_to_plot)} plots saved to {plots_dir}/")


# =====================================================================
# STEP 11: Spatial Parameter Maps
# =====================================================================
print("\n" + "="*70)
print("STEP 11: SPATIAL PARAMETER MAPS")
print("  Creating regional maps showing parameter variation across tiles")
print("="*70)

# Auto-detect tile grid layout from n_tiles
if n_tiles == 1:
    tile_grid_rows, tile_grid_cols = 1, 1
elif n_tiles == 9:
    tile_grid_rows, tile_grid_cols = 3, 3
elif n_tiles == 10:
    tile_grid_rows, tile_grid_cols = 2, 5
elif n_tiles == 6:
    tile_grid_rows, tile_grid_cols = 3, 2
elif n_tiles == 121:
    tile_grid_rows, tile_grid_cols = 11, 11
elif n_tiles == 88:
    tile_grid_rows, tile_grid_cols = 8, 11
else:
    raise ValueError(f"Unsupported n_tiles={n_tiles}")

spatial_param_dir = os.path.join(plots_dir, "spatial_parameter_maps")
os.makedirs(spatial_param_dir, exist_ok=True)

# def get_color_bounds(p_idx, param_values, bounds_tuple,
#                      narrow_threshold=0.02, manual_ranges=None):
#     if manual_ranges and p_idx in manual_ranges:
#         vmin, vmax = manual_ranges[p_idx]
#         cmap = 'RdBu_r' if (vmin < 0 < vmax) else 'viridis'
#         return vmin, vmax, cmap
#     if p_idx < len(bounds_tuple):
#         bounds = bounds_tuple[p_idx]
#         if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
#             prior_min, prior_max = float(bounds[0]), float(bounds[1])
#         else:
#             v = float(bounds[0]) if isinstance(bounds,(list,tuple)) else float(bounds)
#             return v, v, 'viridis'
#     else:
#         prior_min = float(np.nanmin(param_values))
#         prior_max = float(np.nanmax(param_values))
#     data_min  = float(np.nanmin(param_values))
#     data_max  = float(np.nanmax(param_values))
#     data_range  = data_max - data_min
#     prior_range = prior_max - prior_min
#     if prior_range > 0 and data_range / prior_range < narrow_threshold:
#         pad  = max(data_range * 0.5, prior_range * 0.005)
#         vmin = max(prior_min, data_min - pad)
#         vmax = min(prior_max, data_max + pad)
#     else:
#         vmin, vmax = prior_min, prior_max
#     cmap = 'RdBu_r' if (vmin < 0 < vmax) else 'viridis'
#     return vmin, vmax, cmap

# manual_ranges = {8: (0.01, 0.999), 9: (0.01, 0.999)}
# print(f"  Manual ranges: gamma1 (idx 8), gamma2 (idx 9) -> [0.01, 0.999]")

# # ── Individual maps ─────────────────────────────────────────
# for p_idx, p_name in enumerate(parameter_names):
#     print(f"  [MAP] {p_name}...")
#     param_values = post_medians[:, p_idx]

#     param_grid = np.full((tile_grid_rows, tile_grid_cols), np.nan)
#     for tile_idx in range(n_tiles):
#         param_grid[tile_idx // tile_grid_cols,
#                    tile_idx  % tile_grid_cols] = param_values[tile_idx]

#     vmin, vmax, cmap = get_color_bounds(p_idx, param_values, bounds_tuple,
#                                          manual_ranges=manual_ranges)

#     fig, ax = plt.subplots(figsize=(2.5*tile_grid_cols + 2, 2.5*tile_grid_rows + 3))

#     im = ax.pcolormesh(
#         np.arange(tile_grid_cols + 1),
#         np.arange(tile_grid_rows + 1),
#         param_grid,
#         cmap=cmap, vmin=vmin, vmax=vmax,
#         edgecolors='white', linewidth=2, shading='flat')

#     # Tile labels
#     for tile_idx in range(n_tiles):
#         row = tile_idx // tile_grid_cols
#         col = tile_idx  % tile_grid_cols
#         value = param_values[tile_idx]
#         if not np.isnan(value):
#             norm_val = (value - vmin) / (vmax - vmin) if vmax > vmin else 0.5
#             text_color = 'white' if norm_val < 0.5 else 'black'
#             ax.text(col + 0.5, row + 0.5, f'{value:.3f}',
#                     ha='center', va='center',
#                     fontsize=11, fontweight='bold', color=text_color)

#     # Lat/lon ticks (auto-scaled)
#     lon_labels, lat_labels = [], []
#     for col in range(tile_grid_cols):
#         ti = tiles[col]
#         lon_labels.append(
#             f"{ti.get('lon_min_deg', ti.get('lon_min', 0.)):.1f}-"
#             f"{ti.get('lon_max_deg', ti.get('lon_max', 0.)):.1f}E")
#     for row in range(tile_grid_rows):
#         ti = tiles[row * tile_grid_cols]
#         lat_labels.append(
#             f"{ti.get('lat_min_deg', ti.get('lat_min', 0.)):.1f}-"
#             f"{ti.get('lat_max_deg', ti.get('lat_max', 0.)):.1f}N")

#     ax.set_xticks([c + 0.5 for c in range(tile_grid_cols)])
#     ax.set_yticks([r + 0.5 for r in range(tile_grid_rows)])
#     ax.set_xticklabels(lon_labels, fontsize=9, rotation=20)
#     ax.set_yticklabels(lat_labels[::-1], fontsize=9)
#     ax.set_xlabel('Longitude', fontsize=11, fontweight='bold')
#     ax.set_ylabel('Latitude',  fontsize=11, fontweight='bold')
#     ax.invert_yaxis()

#     cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
#     cbar.set_label(f'{p_name}', fontsize=11, fontweight='bold')
#     plt.title(f'{p_name}', fontsize=16, fontweight='bold', pad=15)
#     plt.tight_layout()
#     filename = os.path.join(spatial_param_dir, f"spatial_map_{p_name}.png")
#     plt.savefig(filename, dpi=300, bbox_inches='tight')
#     plt.close()

# print(f"\n[STEP 11] Created {len(parameter_names)} spatial parameter maps")

# # ── Combined 2x5 panel of all 10 parameters ─────────────────
# # Wider shared range for alpha1/alpha2 so small differences don't
# # read as dramatic color swings; no per-pixel numbers (color only).
# manual_ranges_combined = {
#     6: (1.5, 3.0),      # alpha1 — shared wider scale
#     7: (1.5, 3.0),      # alpha2 — same scale as alpha1
#     8: (0.01, 0.999),   # gamma1
#     9: (0.01, 0.999),   # gamma2
# }
# fig, axes = plt.subplots(2, 5, figsize=(25, 10))
# axes = axes.flatten()
# for p_idx, p_name in enumerate(parameter_names):
#     ax = axes[p_idx]
#     param_values = post_medians[:, p_idx]
#     param_grid = np.full((tile_grid_rows, tile_grid_cols), np.nan)
#     for tile_idx in range(n_tiles):
#         param_grid[tile_idx // tile_grid_cols,
#                    tile_idx  % tile_grid_cols] = param_values[tile_idx]
#     vmin, vmax, cmap = get_color_bounds(p_idx, param_values, bounds_tuple,
#                                          manual_ranges=manual_ranges_combined)
#     im = ax.pcolormesh(
#         np.arange(tile_grid_cols + 1),
#         np.arange(tile_grid_rows + 1),
#         param_grid,
#         cmap=cmap, vmin=vmin, vmax=vmax,
#         edgecolors='gray', linewidth=1, shading='flat')
#     # for tile_idx in range(n_tiles):
#     #     row = tile_idx // tile_grid_cols
#     #     col = tile_idx  % tile_grid_cols
#     #     value = param_values[tile_idx]
#     #     if not np.isnan(value):
#     #         norm_val = (value - vmin) / (vmax - vmin) if vmax > vmin else 0.5
#     #         text_color = 'white' if norm_val < 0.5 else 'black'
#     #         ax.text(col + 0.5, row + 0.5, f'{value:.2f}',
#     #                 ha='center', va='center',
#     #                 fontsize=7, fontweight='bold', color=text_color)
#     ax.invert_yaxis()
#     ax.set_xticks([])
#     ax.set_yticks([])
#     ax.set_title(f'{p_name}', fontweight='bold', fontsize=11)
#     plt.colorbar(im, ax=ax, fraction=0.046)

# plt.suptitle('Spatial Distribution of All Parameters',
#              fontsize=16, fontweight='bold')
# plt.tight_layout(rect=[0, 0, 1, 0.97])
# plt.savefig(os.path.join(plots_dir, "spatial_maps_all_parameters_combined.png"),
#             dpi=300, bbox_inches='tight')
# plt.close()
# print("    Saved combined panel")
# post_map : (n_tiles, n_params) MAP estimates (constrained)
post_map = map_constrained   # already computed in Step 6B

def robust_bounds(vals, lo_pct=2, hi_pct=98):
    """Colour scale = robust data range of the MAP estimates."""
    v = vals[~np.isnan(vals)]
    if len(v) == 0:
        return 0.0, 1.0
    lo, hi = np.nanpercentile(v, [lo_pct, hi_pct])
    if lo == hi:                      # all equal -> pad
        lo, hi = float(v.min()), float(v.max())
    if lo == hi:
        hi = lo + 1e-6
    return float(lo), float(hi)

# Per-parameter colormap: diverging for rho12 (can be ±), sequential else
def cmap_for(p_name):
    return 'RdBu_r' if p_name == 'rho12' else 'viridis'

# Real-world coordinate edges for pcolormesh (lon increases with col,
# lat increases with row; row 0 = south).
lon_edges = np.array(
    [tiles[c].get('lon_min_deg', tiles[c].get('lon_min', 0.0))
     for c in range(tile_grid_cols)]
    + [tiles[tile_grid_cols-1].get('lon_max_deg',
                                   tiles[tile_grid_cols-1].get('lon_max', 1.0))]
)
lat_edges = np.array(
    [tiles[r*tile_grid_cols].get('lat_min_deg',
                                 tiles[r*tile_grid_cols].get('lat_min', 0.0))
     for r in range(tile_grid_rows)]
    + [tiles[(tile_grid_rows-1)*tile_grid_cols].get(
           'lat_max_deg',
           tiles[(tile_grid_rows-1)*tile_grid_cols].get('lat_max', 1.0))]
)

# ── Optional real-world basemap (cartopy). Guarded so the script still
#    runs if cartopy is absent — it just draws plain lon/lat axes then. ──
try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAVE_CARTOPY = True
except Exception:
    HAVE_CARTOPY = False

# ── Individual MAP maps ──
spatial_param_dir = os.path.join(plots_dir, "spatial_parameter_maps")
os.makedirs(spatial_param_dir, exist_ok=True)

for p_idx, p_name in enumerate(parameter_names):
    vals = post_map[:, p_idx]
    grid = np.full((tile_grid_rows, tile_grid_cols), np.nan)
    for t in range(n_tiles):
        grid[t // tile_grid_cols, t % tile_grid_cols] = vals[t]
    vmin, vmax = robust_bounds(vals)
    cmap = cmap_for(p_name)

    if HAVE_CARTOPY:
        fig = plt.figure(figsize=(7, 6))
        ax = plt.axes(projection=ccrs.PlateCarree())
        im = ax.pcolormesh(lon_edges, lat_edges, grid, cmap=cmap,
                           vmin=vmin, vmax=vmax, shading='flat',
                           transform=ccrs.PlateCarree(), alpha=0.92)
        ax.add_feature(cfeature.LAND, facecolor='0.85', zorder=2)
        ax.add_feature(cfeature.COASTLINE, lw=0.6, zorder=3)
        gl = ax.gridlines(draw_labels=True, lw=0.3, color='gray',
                          alpha=0.3, linestyle=':')   # faint grid
        gl.top_labels = False; gl.right_labels = False
    else:
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.pcolormesh(lon_edges, lat_edges, grid, cmap=cmap,
                           vmin=vmin, vmax=vmax, shading='flat')
        ax.set_xlabel('Longitude (°E)'); ax.set_ylabel('Latitude (°N)')
        ax.grid(True, lw=0.3, color='gray', alpha=0.3, linestyle=':')

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(psym(p_name), fontsize=13)
    ax.set_title(f'{psym(p_name)} — MAP estimate, {REGION_LABEL}',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(spatial_param_dir,
                             f"spatial_map_{p_name}.png"),
                dpi=300, bbox_inches='tight')
    plt.close()

# ── Combined 2×5 panel (MAP) ──
fig, axes = plt.subplots(2, 5, figsize=(22, 9),
    subplot_kw={'projection': ccrs.PlateCarree()} if HAVE_CARTOPY else None)
axes = np.array(axes).flatten()
for p_idx, p_name in enumerate(parameter_names):
    ax = axes[p_idx]
    vals = post_map[:, p_idx]
    grid = np.full((tile_grid_rows, tile_grid_cols), np.nan)
    for t in range(n_tiles):
        grid[t // tile_grid_cols, t % tile_grid_cols] = vals[t]
    vmin, vmax = robust_bounds(vals)
    cmap = cmap_for(p_name)
    if HAVE_CARTOPY:
        im = ax.pcolormesh(lon_edges, lat_edges, grid, cmap=cmap,
                           vmin=vmin, vmax=vmax, shading='flat',
                           transform=ccrs.PlateCarree(), alpha=0.92)
        ax.add_feature(cfeature.LAND, facecolor='0.85', zorder=2)
        ax.add_feature(cfeature.COASTLINE, lw=0.5, zorder=3)
    else:
        im = ax.pcolormesh(lon_edges, lat_edges, grid, cmap=cmap,
                           vmin=vmin, vmax=vmax, shading='flat')
    ax.set_title(psym(p_name), fontsize=14, fontweight='bold')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.suptitle(f'Posterior MAP estimates — {REGION_LABEL}',
             fontsize=15, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(os.path.join(plots_dir,
                         "spatial_maps_all_parameters_combined.png"),
            dpi=300, bbox_inches='tight')
plt.close()
# ── Select which tiles get the (expensive) chi diagnostics ──
if n_tiles == 121:
    # 11x11 grid, tile_id = row*11 + col.
    # Corners + center (5 tiles):
    # CHI_TILES = [0, 10, 60, 110, 120]
    # For a 3x3 spread (9 tiles) instead, comment the line above and use:
    CHI_TILES = [0, 5, 10, 55, 60, 65, 110, 115, 120]
if n_tiles == 88:
    CHI_TILES = [0, 5, 10, 44, 49, 54, 77, 82, 87]
else:
    CHI_TILES = list(range(n_tiles))
print(f"\n[CHI] Chi diagnostics (Steps 12A/12) will run on tiles: {CHI_TILES}")

# =====================================================================
# STEP 12A: DRAW 100 INDEPENDENT POSTERIORS PER TILE  (CORRECTED)
# =====================================================================
print("\n" + "="*70)
print("STEP 12A: DRAWING 100 INDEPENDENT POSTERIORS PER TILE")
print("="*70)

n_pp_draws     = 100
n_pp_samples   = 1000
map_batch_size = 10

pp_cache_dir = os.path.join(results_dir, "pp_posteriors")
os.makedirs(pp_cache_dir, exist_ok=True)

for tile_idx in CHI_TILES:
    print(f"\n{'='*60}")
    print(f"[12A] Tile {tile_idx}")
    print(f"{'='*60}")

    pp_cache_file = os.path.join(pp_cache_dir,
                                 f"pp_posteriors_tile{tile_idx}.npz")
    if os.path.exists(pp_cache_file):
        print(f"  [CACHE] Already exists — skipping")
        continue

    all_draws      = np.full((n_pp_draws, n_pp_samples, num_params),
                              np.nan, dtype=np.float32)
    pp_medians     = np.full((n_pp_draws, num_params), np.nan, dtype=np.float32)
    pp_means       = np.full((n_pp_draws, num_params), np.nan, dtype=np.float32)
    pp_maps        = np.full((n_pp_draws, num_params), np.nan, dtype=np.float32)
    pp_map_indices = np.full(n_pp_draws, -1, dtype=int)
    pp_log_probs   = np.full((n_pp_draws, n_pp_samples), np.nan, dtype=np.float32)

    # Raw SST tile for MAP log_prob: (1, G, G, 2*MAX_R)
    x_tile = Xreal_for_inference[tile_idx:tile_idx+1]

    for draw_idx in range(n_pp_draws):
        print(f"\n  [Draw {draw_idx+1}/{n_pp_draws}]")

        # ── 1. Sample n_pp_samples unconstrained samples ──────
        # Use "x" key — the adapter renames it to "summary_variables"
        # This matches sample_posteriors() in evaluation.py exactly
        raw_out = approximator.sample(
            num_samples=n_pp_samples,
            conditions={"x": x_tile.astype(np.float64)})

        # Debug shape on first draw of first tile only
        if draw_idx == 0 and tile_idx == 0:
            for k, v in raw_out.items():
                print(f"    [DEBUG] sample key='{k}' shape={np.array(v).shape}")

        # Extract unconstrained samples — robust to key name and shape
        raw_arr = np.array(
            raw_out.get("inference_variables",
                        raw_out.get("theta",
                                    next(iter(raw_out.values())))))

        # Guard: squeeze out any leading batch dim → (n_pp_samples, n_params)
        if raw_arr.ndim == 3:
            raw_arr = raw_arr.squeeze(0)
        assert raw_arr.shape == (n_pp_samples, num_params), \
            f"Unexpected sample shape: {raw_arr.shape}"

        samples_unconstrained = raw_arr

        # ── 2. Transform to constrained space ─────────────────
        samples_constrained = np.array(
            vmapped_transform(
                jnp.array(samples_unconstrained), bounds_tuple))

        all_draws[draw_idx] = samples_constrained.astype(np.float32)

        # ── 3. Median and mean (constrained) ──────────────────
        pp_medians[draw_idx] = np.nanmedian(
            samples_constrained, axis=0).astype(np.float32)
        pp_means[draw_idx]   = np.nanmean(
            samples_constrained, axis=0).astype(np.float32)

        # ── 4. MAP: argmax log p̂(θ | X_real) ─────────────────
        # theta must be UNCONSTRAINED for log_prob
        # Use "x" key for data (adapter renames to "summary_variables")
        print(f"    Computing MAP ({n_pp_samples} samples, "
              f"batch={map_batch_size})...")
        tile_log_probs = []

        for i in range(0, n_pp_samples, map_batch_size):
            batch_theta = samples_unconstrained[i:i+map_batch_size]
            B           = batch_theta.shape[0]
            batch_x     = np.repeat(x_tile, B, axis=0)

            combined = {
                "x":     batch_x,      # (B, G, G, 2*MAX_R) — adapter renames
                "theta": batch_theta,  # (B, n_params) UNCONSTRAINED
            }
            lp = approximator.log_prob(data=combined)
            tile_log_probs.append(np.array(lp))

            del batch_x, batch_theta, combined, lp
            gc.collect()

        tile_log_probs = np.concatenate(tile_log_probs)
        pp_log_probs[draw_idx] = tile_log_probs.astype(np.float32)

        valid_lp = ~np.isnan(tile_log_probs)
        if valid_lp.sum() > 0:
            best_idx = int(
                np.argmax(np.where(valid_lp, tile_log_probs, -np.inf)))
            pp_map_indices[draw_idx] = best_idx
            pp_maps[draw_idx] = samples_constrained[best_idx].astype(
                np.float32)
            print(f"    MAP idx={best_idx}  "
                  f"log p̂={tile_log_probs[best_idx]:.4f}  "
                  f"range=[{tile_log_probs[valid_lp].min():.2f}, "
                  f"{tile_log_probs[valid_lp].max():.2f}]")
        else:
            print(f"    ⚠  All NaN log probs for draw {draw_idx}")

        del samples_unconstrained, samples_constrained
        gc.collect()

    np.savez_compressed(
        pp_cache_file,
        all_draws      = all_draws,
        pp_medians     = pp_medians,
        pp_means       = pp_means,
        pp_maps        = pp_maps,
        pp_map_indices = pp_map_indices,
        pp_log_probs   = pp_log_probs,
    )
    print(f"\n  [SAVED] pp_posteriors_tile{tile_idx}.npz")
    print(f"    all_draws  : {all_draws.shape}   (100, 1000, {num_params})")
    print(f"    pp_medians : {pp_medians.shape}  (100, {num_params})")
    print(f"    pp_means   : {pp_means.shape}    (100, {num_params})")
    print(f"    pp_maps    : {pp_maps.shape}     (100, {num_params})")

print(f"\n[STEP 12A] ✓ Done → {pp_cache_dir}/")

# =====================================================================
# STEP 12: SPATIAL CHI MEASURE (CORRECTED — chi computed once per estimator)
# =====================================================================
print("\n" + "="*70)
print("STEP 12: SPATIAL CHI MEASURE DIAGNOSTIC")
print("="*70)

from scipy.spatial.distance import pdist, squareform
from scipy.stats import norm

# ── helpers ──────────────────────────────────────────────────
def to_uniform_gaussian(x):
    return norm.cdf(x)

def chi_pooled(Ui, Uj, u):
    joint    = np.sum((Ui > u) & (Uj > u))
    marginal = np.sum(Uj > u)
    return joint / marginal if marginal > 0 else np.nan

def chi_lower_pooled(Ui, Uj, l):
    joint    = np.sum((Ui < l) & (Uj < l))
    marginal = np.sum(Uj < l)
    return joint / marginal if marginal > 0 else np.nan

def prepare_data_for_chi(X_tile, R):
    tmin   = X_tile[:, :, 0:2*R:2].reshape(-1, R)
    tmax   = X_tile[:, :, 1:2*R:2].reshape(-1, R)
    tmin_U = to_uniform_gaussian(tmin)
    tmax_U = to_uniform_gaussian(tmax)
    gs     = X_tile.shape[0]
    coords = np.array(
        [[i/(gs-1), j/(gs-1)] for i in range(gs) for j in range(gs)],
        dtype=float)
    return tmin_U, tmax_U, coords

def sample_pairs(coords, n_sample=1000, seed=42):
    n_loc        = coords.shape[0]
    all_i, all_j = np.triu_indices(n_loc, k=0)
    rng          = np.random.default_rng(seed)
    sel          = rng.choice(len(all_i),
                              size=min(n_sample, len(all_i)),
                              replace=False)
    dist_matrix  = squareform(pdist(coords))
    return all_i[sel], all_j[sel], dist_matrix[all_i[sel], all_j[sel]]

def get_pairs_for_field(tmin_U, tmax_U, idx_i, idx_j, field):
    if field == '11':   return tmin_U[idx_i,:], tmin_U[idx_j,:]
    elif field == '22': return tmax_U[idx_i,:], tmax_U[idx_j,:]
    else:               return tmin_U[idx_i,:], tmax_U[idx_j,:]

def compute_chi_vs_h_continuous(tmin_U, tmax_U, idx_i, idx_j,
                                 distances, u, field):
    Ui, Uj   = get_pairs_for_field(tmin_U, tmax_U, idx_i, idx_j, field)
    chi_vals = np.array([
        chi_pooled(Ui[k:k+1,:], Uj[k:k+1,:], u)
        for k in range(len(idx_i))])
    sort_idx = np.argsort(distances)
    return distances[sort_idx], chi_vals[sort_idx]

def compute_chi_vs_h_continuous_lower(tmin_U, tmax_U, idx_i, idx_j,
                                       distances, l, field):
    Ui, Uj   = get_pairs_for_field(tmin_U, tmax_U, idx_i, idx_j, field)
    chi_vals = np.array([
        chi_lower_pooled(Ui[k:k+1,:], Uj[k:k+1,:], l)
        for k in range(len(idx_i))])
    sort_idx = np.argsort(distances)
    return distances[sort_idx], chi_vals[sort_idx]

def bootstrap_chi_ci(Ui_sel, Uj_sel, thresholds, n_boot=100, seed=0,
                     lower_tail=False):
    """Bootstrap CI for real SST — sampling uncertainty only."""
    if Ui_sel is None or Uj_sel is None:
        nan = np.full(len(thresholds), np.nan)
        return nan, nan
    rng      = np.random.default_rng(seed)
    U_flat   = Ui_sel.flatten().astype(np.float32)
    V_flat   = Uj_sel.flatten().astype(np.float32)
    N        = len(U_flat)
    u_arr    = np.array(thresholds, dtype=np.float32)
    n_thresh = len(u_arr)
    MAX_VECTORIZED_N = 300_000
    if N <= MAX_VECTORIZED_N:
        indices = rng.integers(0, N, size=(n_boot, N))
        U_b = U_flat[indices][:, :, np.newaxis]
        V_b = V_flat[indices][:, :, np.newaxis]
        u_b = u_arr[np.newaxis, np.newaxis, :]
        if lower_tail:
            joint    = np.sum((U_b < u_b) & (V_b < u_b), axis=1)
            marginal = np.sum(V_b < u_b, axis=1)
        else:
            joint    = np.sum((U_b > u_b) & (V_b > u_b), axis=1)
            marginal = np.sum(V_b > u_b, axis=1)
        with np.errstate(invalid='ignore', divide='ignore'):
            boot_chi = np.where(marginal > 0, joint / marginal, np.nan)
    else:
        print(f"      [BOOT] N={N} > {MAX_VECTORIZED_N}, using loop...")
        boot_chi = np.full((n_boot, n_thresh), np.nan, dtype=np.float32)
        for b in range(n_boot):
            ind    = rng.integers(0, N, size=N)
            U_boot = U_flat[ind]
            V_boot = V_flat[ind]
            for k, u in enumerate(u_arr):
                if lower_tail:
                    joint    = np.sum((U_boot < u) & (V_boot < u))
                    marginal = np.sum(V_boot < u)
                else:
                    joint    = np.sum((U_boot > u) & (V_boot > u))
                    marginal = np.sum(V_boot > u)
                boot_chi[b, k] = (joint / marginal
                                  if marginal > 0 else np.nan)
    return (np.nanpercentile(boot_chi, 2.5,  axis=0),
            np.nanpercentile(boot_chi, 97.5, axis=0))

def bootstrap_chi_h_pointwise(tmin_U, tmax_U, idx_i, idx_j,
                               distances, u, field,
                               n_boot=100, seed=0, lower_tail=False):
    """Only called on real SST. Never on model estimators."""
    Ui, Uj     = get_pairs_for_field(tmin_U, tmax_U, idx_i, idx_j, field)
    n_pairs, R = Ui.shape
    sort_idx   = np.argsort(distances)
    d_sorted   = distances[sort_idx]
    rng        = np.random.default_rng(seed)
    boot_chi   = np.full((n_boot, n_pairs), np.nan)
    chi_fn     = chi_lower_pooled if lower_tail else chi_pooled
    for b in range(n_boot):
        t_idx      = rng.integers(0, R, size=R)
        Ui_b, Uj_b = Ui[:, t_idx], Uj[:, t_idx]
        for k in range(n_pairs):
            boot_chi[b, k] = chi_fn(Ui_b[k:k+1,:], Uj_b[k:k+1,:], u)
    boot_chi_sorted = boot_chi[:, sort_idx]
    return (d_sorted,
            np.nanpercentile(boot_chi_sorted, 2.5,  axis=0),
            np.nanpercentile(boot_chi_sorted, 97.5, axis=0))

def simulate_one(params_1tile, tile_idx, R, seed_offset=0):
    key = jax.random.PRNGKey(6000 + tile_idx * 10000 + seed_offset)
    X   = yan_simulator(
        jnp.array(params_1tile[np.newaxis, :]),
        jax.random.split(key, 1),
        GRID_SIZE, R, R)
    return np.array(X[0])

def compute_pp_chi_curves_vs_u(
        param_vectors, tile_idx, field, best_k,
        idx_i, idx_j, thresholds, R_pp, lower_tail=False):
    """
    100 param vectors → 100 simulations → 100 chi(u) curves.
    Returns (100, n_thresh) — caller takes 2.5/50/97.5 pct.
    """
    chi_fn     = chi_lower_pooled if lower_tail else chi_pooled
    n_vectors  = param_vectors.shape[0]
    chi_curves = np.full((n_vectors, len(thresholds)), np.nan)

    for s, params_s in enumerate(param_vectors):
        if np.any(np.isnan(params_s)):
            continue
        X_s    = simulate_one(params_s, tile_idx, R_pp, seed_offset=s)
        tU_s, tV_s, _ = prepare_data_for_chi(X_s, R_pp)
        del X_s; gc.collect()

        Ui_s, Uj_s = get_pairs_for_field(tU_s, tV_s, idx_i, idx_j, field)
        Ui_pair    = Ui_s[best_k:best_k+1, :]
        Uj_pair    = Uj_s[best_k:best_k+1, :]
        chi_curves[s, :] = np.array([
            chi_fn(Ui_pair, Uj_pair, t) for t in thresholds])
        del tU_s, tV_s; gc.collect()

    return chi_curves   # (100, n_thresh)

def compute_pp_chi_curves_vs_h(
        param_vectors, tile_idx, field,
        idx_i, idx_j, distances, u, R_pp, lower_tail=False):
    """
    100 param vectors → 100 simulations → 100 chi(h) curves.
    Returns d_sorted, (100, n_pairs) — caller takes 2.5/50/97.5 pct.
    """
    chi_fn    = chi_lower_pooled if lower_tail else chi_pooled
    n_vectors = param_vectors.shape[0]
    n_pairs   = len(idx_i)
    sort_idx  = np.argsort(distances)
    d_sorted  = distances[sort_idx]
    chi_mat   = np.full((n_vectors, n_pairs), np.nan)

    for s, params_s in enumerate(param_vectors):
        if np.any(np.isnan(params_s)):
            continue
        X_s    = simulate_one(params_s, tile_idx, R_pp, seed_offset=s)
        tU_s, tV_s, _ = prepare_data_for_chi(X_s, R_pp)
        del X_s; gc.collect()

        Ui_s, Uj_s = get_pairs_for_field(tU_s, tV_s, idx_i, idx_j, field)
        chi_mat[s, :] = np.array([
            chi_fn(Ui_s[k:k+1,:], Uj_s[k:k+1,:], u)
            for k in range(n_pairs)])
        del tU_s, tV_s; gc.collect()

    return d_sorted, chi_mat[:, sort_idx]   # (100, n_pairs)

# ── settings ─────────────────────────────────────────────────
n_sample_pairs = 2000
R_pp           = 10000
n_boot         = 100
seed_pairs     = 42
u_vals_fixed   = [0.10, 0.80]
thresholds     = np.linspace(0.01, 0.99, 40)
fields         = ['11', '22', '12']
# field_labels   = {'11':'Tmin–Tmin (χ₁₁)',
#                   '22':'Tmax–Tmax (χ₂₂)',
#                   '12':'Tmin–Tmax (χ₁₂)'}
# field_ylabels  = {'11':'χ̂₁₁', '22':'χ̂₂₂', '12':'χ̂₁₂'}
field_labels  = {'11': r'$T_{\min}$–$T_{\min}$ ($\chi_{11}$)',
                 '22': r'$T_{\max}$–$T_{\max}$ ($\chi_{22}$)',
                 '12': r'$T_{\min}$–$T_{\max}$ ($\chi_{12}$)'}
field_ylabels = {'11': r'$\hat{\chi}_{11}$',
                 '22': r'$\hat{\chi}_{22}$',
                 '12': r'$\hat{\chi}_{12}$'}
band_alpha     = 0.18

chi_plots_dir = os.path.join(plots_dir, "chi_measure")
chi_cache_dir = os.path.join(results_dir, "chi_cache")
pp_cache_dir  = os.path.join(results_dir, "pp_posteriors")
os.makedirs(chi_plots_dir, exist_ok=True)
os.makedirs(chi_cache_dir, exist_ok=True)

real_scatter_kw = dict(color='steelblue', s=8, alpha=0.35,
                       label='Real SST (empirical χ̂)', zorder=3)
real_line_kw    = dict(color='steelblue', lw=2, marker='o', markersize=3,
                       label='Real SST (empirical χ̂)', zorder=3)
real_band_color = 'steelblue'

# estimator_styles = [
#     ('median', 'tomato',      'Median (50th pct of 100 draws)'),
#     ('mean',   'forestgreen', 'Mean (50th pct of 100 draws)'),
#     ('map',    'purple',      'MAP (50th pct of 100 draws)'),
# ]

estimator_styles = [
    ('map', 'tomato', 'MAP estimate'),   # MAP only — mean/median removed
]
band_alpha = 0.18

# ── main loop ────────────────────────────────────────────────
for tile_idx in CHI_TILES:
    print(f"\n{'='*60}")
    print(f"[CHI] Tile {tile_idx}")
    print(f"{'='*60}")

    tile_info = tiles[tile_idx]
    lat_min = tile_info.get('lat_min_deg', tile_info.get('lat_min', 0.0))
    lat_max = tile_info.get('lat_max_deg', tile_info.get('lat_max', 1.0))
    lon_min = tile_info.get('lon_min_deg', tile_info.get('lon_min', 0.0))
    lon_max = tile_info.get('lon_max_deg', tile_info.get('lon_max', 1.0))
    chi_curves_to_save = {}   # collects all computed chi matrices for re-plotting
    tile_str = (f"Tile {tile_idx} | [{lat_min:.1f},{lat_max:.1f}]°N"
                f" × [{lon_min:.1f},{lon_max:.1f}]°E")

    # ── Load 100 posterior draws from Step 12A ────────────────
    pp_file = os.path.join(pp_cache_dir,
                           f"pp_posteriors_tile{tile_idx}.npz")
    if not os.path.exists(pp_file):
        print(f"  ⚠️  {pp_file} not found — run Step 12A first. Skipping.")
        continue

    pp_data    = np.load(pp_file, allow_pickle=True)
    pp_medians = pp_data['pp_medians']   # (100, n_params)
    pp_means   = pp_data['pp_means']     # (100, n_params)
    pp_maps    = pp_data['pp_maps']      # (100, n_params)
    print(f"  [LOADED] pp_medians={pp_medians.shape}, "
          f"pp_means={pp_means.shape}, pp_maps={pp_maps.shape}")

    estimator_params = {
        'median': pp_medians,
        'mean':   pp_means,
        'map':    pp_maps,
    }

    # ── Real SST pairs (cache) ────────────────────────────────
    chi_cache_file = os.path.join(chi_cache_dir,
                                  f"chi_tile{tile_idx}.npz")
    if os.path.exists(chi_cache_file):
        cache       = np.load(chi_cache_file, allow_pickle=True)
        idx_i       = cache['idx_i']
        idx_j       = cache['idx_j']
        distances   = cache['distances']
        tmin_U_real = cache['tmin_U_real']
        tmax_U_real = cache['tmax_U_real']
        print(f"  [CACHE] ✓ Loaded real pairs")
    else:
        tmin_U_real, tmax_U_real, coords = prepare_data_for_chi(
            Xreal_np[tile_idx], actual_reps)
        idx_i, idx_j, distances = sample_pairs(
            coords, n_sample=n_sample_pairs, seed=seed_pairs)
        np.savez_compressed(chi_cache_file,
                            idx_i       = idx_i,
                            idx_j       = idx_j,
                            distances   = distances,
                            tmin_U_real = tmin_U_real.astype(np.float32),
                            tmax_U_real = tmax_U_real.astype(np.float32))
        print(f"  [CACHE] ✓ Saved real pairs")

    print(f"  Distance range: [{distances.min():.4f}, {distances.max():.4f}]")

    d_sorted_unique = np.sort(np.unique(distances))
    n_unique        = len(d_sorted_unique)
    h_short  = d_sorted_unique[max(0, int(n_unique * 0.05))]
    h_mid    = d_sorted_unique[max(0, int(n_unique * 0.10))]
    h_long   = d_sorted_unique[max(0, int(n_unique * 0.20))]
    h_exact_vals = [h_short, h_mid, h_long]
    h_labels     = ['5th pct', '10th pct', '20th pct']

    # =============================================================
    # PLOT 1 (2×3): χ vs h
    # Chi curves computed ONCE per estimator per (row, field)
    # cached in dict → band + line drawn from same cached result
    # =============================================================
    print(f"\n  [Plot 1] χ vs h...")
    row_configs = [
        (u_vals_fixed[0], True,  'Lower tail χ̂_L'),
        (u_vals_fixed[1], False, 'Upper tail χ̂_U'),
    ]
    fig1, axes1 = plt.subplots(2, 3, figsize=(18, 11))

    for row_idx, (u_fix, is_lower, tail_label) in enumerate(row_configs):
        print(f"  Row {row_idx}: {tail_label} u={u_fix}...")
        for col_idx, field in enumerate(fields):
            ax = axes1[row_idx, col_idx]

            # Real SST: gray CI band + scatter
            d_ci, lo_r, hi_r = bootstrap_chi_h_pointwise(
                tmin_U_real, tmax_U_real,
                idx_i, idx_j, distances, u_fix, field,
                n_boot=n_boot, seed=0, lower_tail=is_lower)
            ax.fill_between(d_ci, lo_r, hi_r,
                            color='lightgray', alpha=0.70, zorder=1,
                            label='Real 95% CI (bootstrap)')
            if is_lower:
                d_r, chi_r = compute_chi_vs_h_continuous_lower(
                    tmin_U_real, tmax_U_real,
                    idx_i, idx_j, distances, u_fix, field)
            else:
                d_r, chi_r = compute_chi_vs_h_continuous(
                    tmin_U_real, tmax_U_real,
                    idx_i, idx_j, distances, u_fix, field)
            ax.scatter(d_r, chi_r, **real_scatter_kw)

            # ── Compute 100 chi(h) curves ONCE per estimator ──
            # then draw band + line from same cached matrix
            pp_h_cache = {}   # est_name → (d_sorted, chi_mat)
            for est_name, color, label in estimator_styles:
                param_vecs = estimator_params[est_name]
                print(f"    [{est_name}] 100 chi(h) curves...")
                d_sorted, chi_mat = compute_pp_chi_curves_vs_h(
                    param_vecs, tile_idx, field,
                    idx_i, idx_j, distances, u_fix,
                    R_pp=R_pp, lower_tail=is_lower)
                pp_h_cache[est_name] = (d_sorted, chi_mat)
                chi_curves_to_save[f"plot1_{row_idx}_{field}_{est_name}_chimat"] = chi_mat
                chi_curves_to_save[f"plot1_{row_idx}_{field}_dsorted"] = d_sorted

            # Draw bands first (reversed so median on top)
            for est_name, color, label in reversed(estimator_styles):
                d_sorted, chi_mat = pp_h_cache[est_name]
                lo_pp  = np.nanpercentile(chi_mat, 2.5,  axis=0)
                hi_pp  = np.nanpercentile(chi_mat, 97.5, axis=0)
                ax.fill_between(d_sorted, lo_pp, hi_pp,
                                color=color, alpha=band_alpha, zorder=2)

            # Draw solid lines on top (50th pct = representative line)
            for est_name, color, label in estimator_styles:
                d_sorted, chi_mat = pp_h_cache[est_name]
                med_pp = np.nanpercentile(chi_mat, 50, axis=0)
                ax.plot(d_sorted, med_pp, color=color, lw=2,
                        linestyle='-', label=label, zorder=5)

            ax.axhline(0, color='gray', lw=0.8, ls=':')
            ax.set_xlim(-0.02, np.sqrt(2) + 0.02)
            ax.set_ylim(-0.08, 1.05)
            ax.set_xlabel('h', fontsize=10)
            chi_sym = 'χ̂_L' if is_lower else 'χ̂_U'
            ax.set_ylabel(
                f'{field_ylabels[field]}(h, {chi_sym}={u_fix})',
                fontsize=10)
            ax.set_title(
                f'{field_labels[field]}  [{tail_label}, u={u_fix}]',
                fontweight='bold', fontsize=10)
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.3)

    fig1.suptitle(
        f"{tile_str}\n"
        f"χ̂ vs h  |  Row 1: Lower tail (u={u_vals_fixed[0]})  "
        f"|  Row 2: Upper tail (u={u_vals_fixed[1]})\n"
        f"Real=scatter + gray CI (bootstrap, n={n_boot})  |  "
        f"Model=50th pct line + 2.5/97.5 pct band "
        f"(100 independent posteriors, R_pp={R_pp})",
        fontsize=11, fontweight='bold')
    fig1.tight_layout(rect=[0, 0, 1, 0.90])
    fig1.savefig(os.path.join(chi_plots_dir,
                              f"chi_vs_h_tile{tile_idx}.png"),
                 dpi=300, bbox_inches='tight')
    plt.close(fig1)
    print(f"  [PLOT 1] ✓ chi_vs_h_tile{tile_idx}.png")

    # =============================================================
    # PLOT 1b (1×3): χ_U vs h at u=0.90 — SEPARATE deep-upper-tail panel
    # =============================================================
    print(f"\n  [Plot 1b] χ_U vs h at u=0.90...")
    u_deep = 0.90
    fig1b, axes1b = plt.subplots(1, 3, figsize=(18, 5.5))
    for col_idx, field in enumerate(fields):
        ax = axes1b[col_idx]
        d_ci, lo_r, hi_r = bootstrap_chi_h_pointwise(
            tmin_U_real, tmax_U_real,
            idx_i, idx_j, distances, u_deep, field,
            n_boot=n_boot, seed=0, lower_tail=False)
        ax.fill_between(d_ci, lo_r, hi_r, color='lightgray', alpha=0.70,
                        zorder=1, label='Real 95% CI (bootstrap)')
        d_r, chi_r = compute_chi_vs_h_continuous(
            tmin_U_real, tmax_U_real, idx_i, idx_j, distances, u_deep, field)
        ax.scatter(d_r, chi_r, **real_scatter_kw)
        for est_name, color, label in reversed(estimator_styles):
            d_sorted, chi_mat = compute_pp_chi_curves_vs_h(
                estimator_params[est_name], tile_idx, field,
                idx_i, idx_j, distances, u_deep, R_pp=R_pp, lower_tail=False)
            chi_curves_to_save[f"plot1b_{field}_{est_name}_chimat"] = chi_mat
            chi_curves_to_save[f"plot1b_{field}_dsorted"] = d_sorted
            lo_pp = np.nanpercentile(chi_mat, 2.5,  axis=0)
            hi_pp = np.nanpercentile(chi_mat, 97.5, axis=0)
            ax.fill_between(d_sorted, lo_pp, hi_pp, color=color,
                            alpha=band_alpha, zorder=2)
            med_pp = np.nanpercentile(chi_mat, 50, axis=0)
            ax.plot(d_sorted, med_pp, color=color, lw=2, label=label, zorder=5)
        ax.axhline(0, color='gray', lw=0.8, ls=':')
        ax.set_xlim(-0.02, np.sqrt(2) + 0.02); ax.set_ylim(-0.08, 1.05)
        ax.set_xlabel('h', fontsize=10)
        ax.set_ylabel(f'{field_ylabels[field]}(h, χ̂_U={u_deep})', fontsize=10)
        ax.set_title(f'{field_labels[field]}  [Upper tail, u={u_deep}]',
                     fontweight='bold', fontsize=10)
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
    fig1b.suptitle(
        f"{tile_str}\nχ̂_U vs h at u={u_deep} (deep upper tail)\n"
        f"Real=scatter + gray CI  |  Model=50th pct line + 2.5/97.5 band "
        f"(100 posteriors, R_pp={R_pp})",
        fontsize=11, fontweight='bold')
    fig1b.tight_layout(rect=[0, 0, 1, 0.88])
    fig1b.savefig(os.path.join(chi_plots_dir,
                               f"chi_vs_h_u090_tile{tile_idx}.png"),
                  dpi=300, bbox_inches='tight')
    plt.close(fig1b)
    print(f"  [PLOT 1b] ✓ chi_vs_h_u090_tile{tile_idx}.png")

    # =============================================================
    # PLOT 4 (3×3): χ_U vs u — upper tail, single pair per h
    # =============================================================
    print(f"\n  [Plot 4] χ_U vs u (100 draws, upper tail)...")
    fig4, axes4 = plt.subplots(3, 3, figsize=(18, 15))

    for row_idx, (h_tgt, h_tgt_lab) in enumerate(
            zip(h_exact_vals, h_labels)):
        best_k   = int(np.argmin(np.abs(distances - h_tgt)))
        h_actual = distances[best_k]
        print(f"  h={h_tgt:.4f} → k={best_k}, actual={h_actual:.4f}")

        for col_idx, field in enumerate(fields):
            ax = axes4[row_idx, col_idx]

            # Real SST
            Ui_r, Uj_r = get_pairs_for_field(
                tmin_U_real, tmax_U_real, idx_i, idx_j, field)
            Ui_pair_r = Ui_r[best_k:best_k+1, :]
            Uj_pair_r = Uj_r[best_k:best_k+1, :]
            chi_real = np.array([
                chi_pooled(Ui_pair_r, Uj_pair_r, u)
                for u in thresholds])
            ax.plot(thresholds, chi_real, **real_line_kw)
            lo_r, hi_r = bootstrap_chi_ci(
                Ui_pair_r, Uj_pair_r, thresholds,
                n_boot=n_boot, seed=0, lower_tail=False)
            ax.fill_between(thresholds, lo_r, hi_r,
                            color=real_band_color, alpha=0.20,
                            label=f'Real 95% CI (bootstrap, n={n_boot})')

            # Compute 100 chi(u) curves ONCE per estimator, cache
            pp_u_cache = {}
            for est_name, color, label in estimator_styles:
                param_vecs = estimator_params[est_name]
                print(f"    [{est_name}] 100 chi(u) curves...")
                chi_curves = compute_pp_chi_curves_vs_u(
                    param_vecs, tile_idx, field, best_k,
                    idx_i, idx_j, thresholds,
                    R_pp=R_pp, lower_tail=False)
                pp_u_cache[est_name] = chi_curves
                chi_curves_to_save[f"plot4_{row_idx}_{field}_{est_name}_chimat"] = chi_curves  # plot5 → "plot5_..."
            # Bands first (reversed)
            for est_name, color, label in reversed(estimator_styles):
                chi_curves = pp_u_cache[est_name]
                lo_pp  = np.nanpercentile(chi_curves, 2.5,  axis=0)
                hi_pp  = np.nanpercentile(chi_curves, 97.5, axis=0)
                ax.fill_between(thresholds, lo_pp, hi_pp,
                                color=color, alpha=band_alpha,
                                label=f'{est_name.capitalize()} 95% CI')

            # Lines on top (50th pct)
            for est_name, color, label in estimator_styles:
                chi_curves = pp_u_cache[est_name]
                med_pp = np.nanpercentile(chi_curves, 50, axis=0)
                ax.plot(thresholds, med_pp, color=color, lw=2,
                        linestyle='-', label=label, zorder=5)

            ax.axhline(0, color='gray', lw=0.8, ls=':')
            ax.set_xlim(0.0, 1.0); ax.set_ylim(-0.08, 1.05)
            ax.set_xlabel('Threshold u', fontsize=10)
            ax.set_ylabel(
                f'{field_ylabels[field]}(h={h_actual:.3f}, u)',
                fontsize=10)
            ax.set_title(
                f'{field_labels[field]}\n'
                f'[pair k={best_k}, h={h_actual:.3f} ({h_tgt_lab})]',
                fontweight='bold', fontsize=9)
            ax.legend(fontsize=6)
            ax.grid(True, alpha=0.3)

    fig4.suptitle(
        f"{tile_str}\n"
        f"χ̂_U vs u — Upper tail, single pair per h\n"
        f"Real: bootstrap CI (sampling uncertainty, R={actual_reps})  |  "
        f"Model: 50th pct line + 2.5/97.5 pct band "
        f"(100 independent posteriors, R_pp={R_pp})\n"
        f"Band = uncertainty in point estimate across 100 posterior draws",
        fontsize=11, fontweight='bold')
    fig4.tight_layout(rect=[0, 0, 1, 0.90])
    fig4.savefig(os.path.join(chi_plots_dir,
                              f"chi_vs_u_singlepair_tile{tile_idx}.png"),
                 dpi=300, bbox_inches='tight')
    plt.close(fig4)
    print(f"  [PLOT 4] ✓ chi_vs_u_singlepair_tile{tile_idx}.png")

    # =============================================================
    # PLOT 5 (3×3): χ_L vs l — lower tail, single pair per h
    # =============================================================
    print(f"\n  [Plot 5] χ_L vs l (100 draws, lower tail)...")
    fig5, axes5 = plt.subplots(3, 3, figsize=(18, 15))

    for row_idx, (h_tgt, h_tgt_lab) in enumerate(
            zip(h_exact_vals, h_labels)):
        best_k   = int(np.argmin(np.abs(distances - h_tgt)))
        h_actual = distances[best_k]
        print(f"  h={h_tgt:.4f} → k={best_k}, actual={h_actual:.4f}")

        for col_idx, field in enumerate(fields):
            ax = axes5[row_idx, col_idx]

            # Real SST
            Ui_r, Uj_r = get_pairs_for_field(
                tmin_U_real, tmax_U_real, idx_i, idx_j, field)
            Ui_pair_r = Ui_r[best_k:best_k+1, :]
            Uj_pair_r = Uj_r[best_k:best_k+1, :]
            chi_real = np.array([
                chi_lower_pooled(Ui_pair_r, Uj_pair_r, l)
                for l in thresholds])
            ax.plot(thresholds, chi_real, **real_line_kw)
            lo_r, hi_r = bootstrap_chi_ci(
                Ui_pair_r, Uj_pair_r, thresholds,
                n_boot=n_boot, seed=0, lower_tail=True)
            ax.fill_between(thresholds, lo_r, hi_r,
                            color=real_band_color, alpha=0.20,
                            label=f'Real 95% CI (bootstrap, n={n_boot})')

            # Compute 100 chi(l) curves ONCE per estimator, cache
            pp_l_cache = {}
            for est_name, color, label in estimator_styles:
                param_vecs = estimator_params[est_name]
                print(f"    [{est_name}] 100 chi(l) curves...")
                chi_curves = compute_pp_chi_curves_vs_u(
                    param_vecs, tile_idx, field, best_k,
                    idx_i, idx_j, thresholds,
                    R_pp=R_pp, lower_tail=True)
                chi_curves_to_save[f"plot5_{row_idx}_{field}_{est_name}_chimat"] = chi_curves
                pp_l_cache[est_name] = chi_curves

            # Bands first (reversed)
            for est_name, color, label in reversed(estimator_styles):
                chi_curves = pp_l_cache[est_name]
                lo_pp  = np.nanpercentile(chi_curves, 2.5,  axis=0)
                hi_pp  = np.nanpercentile(chi_curves, 97.5, axis=0)
                ax.fill_between(thresholds, lo_pp, hi_pp,
                                color=color, alpha=band_alpha,
                                label=f'{est_name.capitalize()} 95% CI')

            # Lines on top (50th pct)
            for est_name, color, label in estimator_styles:
                chi_curves = pp_l_cache[est_name]
                med_pp = np.nanpercentile(chi_curves, 50, axis=0)
                ax.plot(thresholds, med_pp, color=color, lw=2,
                        linestyle='-', label=label, zorder=5)

            ax.axhline(0, color='gray', lw=0.8, ls=':')
            ax.set_xlim(0.0, 1.0); ax.set_ylim(-0.08, 1.05)
            ax.set_xlabel('Threshold l', fontsize=10)
            ax.set_ylabel(
                f'{field_ylabels[field]}_L(h={h_actual:.3f}, l)',
                fontsize=10)
            ax.set_title(
                f'{field_labels[field]}\n'
                f'[pair k={best_k}, h={h_actual:.3f} ({h_tgt_lab})]',
                fontweight='bold', fontsize=9)
            ax.legend(fontsize=6)
            ax.grid(True, alpha=0.3)

    fig5.suptitle(
        f"{tile_str}\n"
        f"χ̂_L vs l — Lower tail, single pair per h\n"
        f"Real: bootstrap CI (sampling uncertainty, R={actual_reps})  |  "
        f"Model: 50th pct line + 2.5/97.5 pct band "
        f"(100 independent posteriors, R_pp={R_pp})\n"
        f"Band = uncertainty in point estimate across 100 posterior draws",
        fontsize=11, fontweight='bold')
    fig5.tight_layout(rect=[0, 0, 1, 0.90])
    fig5.savefig(os.path.join(chi_plots_dir,
                              f"chi_vs_l_singlepair_tile{tile_idx}.png"),
                 dpi=300, bbox_inches='tight')
    plt.close(fig5)
    print(f"  [PLOT 5] ✓ chi_vs_l_singlepair_tile{tile_idx}.png")
    # Save ALL computed model chi-curve matrices so plots can be restyled
    # later without re-simulating (the expensive R_pp=10000 step).
    np.savez_compressed(
        os.path.join(chi_cache_dir, f"chi_curves_tile{tile_idx}.npz"),
        thresholds=thresholds, h_exact_vals=np.array(h_exact_vals),
        **chi_curves_to_save,
    )
    print(f"  [SAVED] chi_curves_tile{tile_idx}.npz "
          f"({len(chi_curves_to_save)} arrays)")
    gc.collect()

# ── loop ends ────────────────────────────────────────────────
print(f"\n[STEP 12] ✓ Done. Plots → {chi_plots_dir}/")
print(f"  Chi cache     → {chi_cache_dir}/")
print(f"  PP posteriors → {pp_cache_dir}/")

# =====================================================================
# Final Summary  (replace the Settings block at the bottom)
# =====================================================================
print("\n" + "="*70)
print("COMPLETE!")
print("="*70)
print(f"\nResults saved to: {output_dir}/")
print(f"\nFiles created:")
print(f"  • {diagnostic_file}")
print(f"  • {summary_file}")
print(f"  • posteriors_constrained.npy")
print(f"  • posterior_means.npy, posterior_medians.npy, etc.")
print(f"  • CNN summary distribution plots (3 panels)")
print(f"  • Individual posterior plots ({n_tiles} tiles)")
print(f"  • Pairplots ({n_pairplots} tiles)")
print(f"  • Correlation plots (1 global + {n_corr_plots} per-tile)")
print(f"  • Real vs synthetic comparisons ({len(tiles_to_plot)} tiles)")
print(f"  • PP posteriors (Step 12A) → {pp_cache_dir}/")
print(f"  • Chi measure plots (Step 12) → {chi_plots_dir}/")

print(f"\nSettings:")
print(f"  Fixed u values (Plot 1) = {u_vals_fixed}")
print(f"  Sampled pairs           = {n_sample_pairs} / 32,640")
print(f"  R_pp  (posterior pred.) = {R_pp}")
print(f"  n_boot (real SST CI)    = {n_boot}")
print(f"  n_pp_draws              = {n_pp_draws}")
print(f"  n_pp_samples per draw   = {n_pp_samples}")
print(f"  Real data R             = {actual_reps}")
print(f"  Training R range        = [{MIN_nr_replicates}, {MAX_nr_replicates}]")

if n_nan_after == posteriors_bt.size:
    print(f"\n❌ ALL POSTERIORS ARE NaN")
    print(f"   → Check diagnostic_report.txt for details")
    print(f"   → Mismatch status: {mismatch_status}")
else:
    n_valid = posteriors_bt.size - n_nan_after
    print(f"\n✅ {n_valid}/{posteriors_bt.size} valid posterior samples "
          f"({100*n_valid/posteriors_bt.size:.1f}%)")

print("="*70)

