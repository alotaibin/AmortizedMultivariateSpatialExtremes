# Using BayesFlow v2 diagnostic functions from official examples
# Source: https://github.com/bayesflow-org/bayesflow/blob/main/examples/SIR_Posterior_Estimation.ipynb

import os
import numpy as np
import matplotlib.pyplot as plt
import bayesflow as bf

def create_bayesflow_diagnostics_robust(posteriors_bt, true_params, param_names, 
                                        plots_dir, dataset_name="Xrand"):
    """
    Create diagnostic plots using ACTUAL BayesFlow v2 functions from examples
    """
    
    diag_dir = os.path.join(plots_dir, f"bf_diagnostics_{dataset_name}")
    os.makedirs(diag_dir, exist_ok=True)
    
    print(f"\n[BF-DIAG] Creating BayesFlow v2 diagnostics for {dataset_name}...")
    print(f"[BF-DIAG] Posteriors shape: {posteriors_bt.shape}")
    print(f"[BF-DIAG] True params shape: {true_params.shape}")
    
    # ================================================================
    # 1. RECOVERY PLOT
    # ================================================================
    print(f"[BF-DIAG] Creating recovery plot...")
    try:
        f = bf.diagnostics.plots.recovery(posteriors_bt, true_params)
        save_path = os.path.join(diag_dir, "recovery.png")
        f.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(f)
        print(f"[BF-DIAG] ✓ Saved: recovery.png")
    except Exception as e:
        print(f"[BF-DIAG] ⚠️  Recovery failed: {type(e).__name__}")
    
    # ================================================================
    # 2. CALIBRATION HISTOGRAM
    # ================================================================
    print(f"[BF-DIAG] Creating calibration histogram...")
    try:
        f = bf.diagnostics.plots.calibration_histogram(posteriors_bt, true_params)
        save_path = os.path.join(diag_dir, "calibration_histogram.png")
        f.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(f)
        print(f"[BF-DIAG] ✓ Saved: calibration_histogram.png")
    except Exception as e:
        print(f"[BF-DIAG] ⚠️  Calibration histogram failed: {type(e).__name__}")
    
    # ================================================================
    # 3. CALIBRATION ECDF
    # ================================================================
    print(f"[BF-DIAG] Creating calibration ECDF...")
    try:
        f = bf.diagnostics.plots.calibration_ecdf(posteriors_bt, true_params, difference=True)
        save_path = os.path.join(diag_dir, "calibration_ecdf.png")
        f.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(f)
        print(f"[BF-DIAG] ✓ Saved: calibration_ecdf.png")
    except Exception as e:
        print(f"[BF-DIAG] ⚠️  Calibration ECDF failed: {type(e).__name__}")
    
    # ================================================================
    # 4. PAIRS SAMPLES
    # ================================================================
    print(f"[BF-DIAG] Creating pairs samples plot...")
    try:
        f = bf.diagnostics.plots.pairs_samples(posteriors_bt, variable_keys=param_names)
        save_path = os.path.join(diag_dir, "pairs_samples.png")
        f.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(f)
        print(f"[BF-DIAG] ✓ Saved: pairs_samples.png")
    except Exception as e:
        print(f"[BF-DIAG] ⚠️  Pairs samples failed: {type(e).__name__}")
    
    print(f"[BF-DIAG] ✓ All diagnostics saved to: {diag_dir}/\n")
    
    return diag_dir