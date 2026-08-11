# -*- coding: utf-8 -*-
"""
Created on Wed Nov 12 12:48:15 2025

@author: leonted
"""

from types import MappingProxyType    
from copy import deepcopy
from datetime import datetime
import yaml
import os
os.environ["KERAS_BACKEND"] = "jax"  # Use JAX backend
#os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=0"  # Stability fix (avoid NaNs)
import jax
jax.config.update("jax_enable_x64", True)
import keras
import numpy as np
import bayesflow as bf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.colors as mcolors

#import summary statistics network
from src.model.CNNDeepset import CNNDeepSetModel
from src.utils.get_simulator import get_bf_simulator
from src.utils.evaluation import run_full_evaluation
import pickle




# def train(config_file):
#     run_name = config_file.get("train_id", "run")
#     config_id = config_file.get("config_id", "unknown")  
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     base_output_dir = f"new_output/{run_name}_cfg{config_id}_{timestamp}_new_correct_model_1000_3000_400K_epoch" #1000_3000rep_full_params_new_params2 #base_output_dir = f"output/{run_name}_cfg{config_id}_{timestamp}_500_1000rep"   

#     model_config = config_file['model_config']
#     simulation_config = config_file['simulation_config']
#     summary_network_config = config_file['summary_network_config']
#     inference_network_config = config_file['inference_network_config']
#     optimizer_config = config_file['optimizer']
#     train_only_dl_du = config_file.get('train_only_dl_du', False)
    
    
#     parameter_names = model_config['parameter_names']
#     GRID_SIZE = simulation_config['GRID_SIZE']
#     MAX_nr_replicates = simulation_config['MAX_nr_replicates']
#     MIN_nr_replicates = simulation_config['MIN_nr_replicates']
#     batch_size = simulation_config['batch_size']
#     nr_iterations = simulation_config['nr_iterations'] 
#     # nr_iterations if we do simulation on the fly
#     # otherwise, this should be interpreted as number of epochs
    
#     if optimizer_config['gradient_accumulation_steps'] == 'None':
#         optimizer_config['gradient_accumulation_steps'] = None

    
#     # Get nn archtiectures
#     summary_net =  CNNDeepSetModel(
#             conv_channels = summary_network_config['conv_channels'],
#             conv_kernels = summary_network_config['conv_kernels'],
#             phi_sizes = summary_network_config['phi_sizes'],  
#             rho_sizes = summary_network_config['rho_sizes']
#         )
    
#     # Determine number of parameters to infer
#     num_params = 2 if train_only_dl_du else len(model_config['parameter_names'])
    

#     inference_net = bf.networks.CouplingFlow(num_params=num_params,  # 2 or 10
#                                              num_coupling_layers=inference_network_config['num_coupling_layers'])
#     # inference_net = bf.networks.CouplingFlow(num_params = len(model_config['parameter_names']),
#     #                                          num_coupling_layers = inference_network_config['num_coupling_layers'])
    
#     # Get data generators
#     simulator = get_bf_simulator(config_file, train_only_dl_du=train_only_dl_du)
#     #Example usage: NOURA
#     #simulator.sample(batch_size)
    
#     adapter = (
#         bf.adapters.Adapter()
#         .to_array()
#         #.convert_dtype(from_dtype="float64", to_dtype="float64")
#         .rename("x", "summary_variables")
#         .rename("theta", "inference_variables")
#     )

#     approximator = bf.approximators.ContinuousApproximator(
#         summary_network=summary_net,
#         inference_network=inference_net,
#         adapter=adapter,
#     )
    
#     # Create cosine decay schedule
#     lr_schedule = keras.optimizers.schedules.CosineDecay( 
#     initial_learning_rate=optimizer_config['lr'],
#     decay_steps=nr_iterations, # or nr_iterations * num_batches if num_batches > 1
#     alpha=0.01  # End at 1% of initial LR (100x smaller)
#     )   
    
    
#     optimizer = keras.optimizers.AdamW(learning_rate=lr_schedule,
#                                        clipnorm=optimizer_config['clipnorm'],
#                                        gradient_accumulation_steps = optimizer_config['gradient_accumulation_steps'])
#     approximator.compile(optimizer=optimizer)


#     # ---------------------------------------------------------------
#     # Pre-build networks before training
#     # ---------------------------------------------------------------
#     print("Building networks manually before training...")
    
#     dummy_input = keras.ops.zeros((batch_size, GRID_SIZE, GRID_SIZE, 2 * MAX_nr_replicates))
#     _ = summary_net(dummy_input)
    
#     approximator.build({
#         "summary_variables": (batch_size, GRID_SIZE, GRID_SIZE, 2 * MAX_nr_replicates),
#         "inference_variables": (batch_size, num_params),
#     })
    
#     print("Model build complete and ready for training.")
    
#     # I THINK THIS DOES SIMULATION ON THE FLY
#     history = approximator.fit(epochs= nr_iterations, num_batches=1, 
#                                    batch_size= batch_size,  simulator=simulator)
#     # Save the entire history object
#     history_path = os.path.join(base_output_dir, "results", "history.pkl")
#     os.makedirs(os.path.dirname(history_path), exist_ok=True)
#     with open(history_path, 'wb') as f:
#         pickle.dump(history, f)
#     print(f"[SAVE] History object saved → {history_path}")      

#     # run evaluation, save model, posteriors, plots
#     run_full_evaluation(
#         approximator=approximator,
#         simulator=simulator,
#         config_file=config_file,
#         base_output_dir=base_output_dir,
#         history=history,
#         R_values=(MIN_nr_replicates, MIN_nr_replicates+500, MIN_nr_replicates+1000, MAX_nr_replicates),
#         #R_values=(MIN_nr_replicates, MIN_nr_replicates, MIN_nr_replicates, MAX_nr_replicates),
#         n_test=1000,
#         n_post=1000,
#         save_posteriors=False,  
#         plot_posteriors=True,   
#     )

def train(config_file):
    run_name = config_file.get("train_id", "run")
    config_id = config_file.get("config_id", "unknown")  
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    model_config = config_file['model_config']
    simulation_config = config_file['simulation_config']
    summary_network_config = config_file['summary_network_config']
    inference_network_config = config_file['inference_network_config']
    optimizer_config = config_file['optimizer']
    
    model_type = model_config['model_type']
    train_only_dl_du = config_file.get('train_only_dl_du', False)
    
    # Determine output directory name based on model type
    if model_type == 'gp':
        base_output_dir = f"new_output/{run_name}_cfg{config_id}_{timestamp}_GP_model"
    elif train_only_dl_du:
        base_output_dir = f"new_output/{run_name}_cfg{config_id}_{timestamp}_Yan_du_dl_only"
    else:
        base_output_dir = f"new_output/{run_name}_cfg{config_id}_{timestamp}_Yan_full"
    
    parameter_names = model_config['parameter_names']
    GRID_SIZE = simulation_config['GRID_SIZE']
    MAX_nr_replicates = simulation_config['MAX_nr_replicates']
    MIN_nr_replicates = simulation_config['MIN_nr_replicates']
    batch_size = simulation_config['batch_size']
    nr_iterations = simulation_config['nr_iterations']
    
    if optimizer_config['gradient_accumulation_steps'] == 'None':
        optimizer_config['gradient_accumulation_steps'] = None
    
    # Get neural network architectures
    summary_net = CNNDeepSetModel(
        conv_channels=summary_network_config['conv_channels'],
        conv_kernels=summary_network_config['conv_kernels'],
        phi_sizes=summary_network_config['phi_sizes'],  
        rho_sizes=summary_network_config['rho_sizes']
    )
    
    # Determine number of parameters to infer based on model type
    if model_type == 'gp':
        num_params = 4  # phi1, phi2, phi12, rho12
        print(f"[TRAIN] Training GP model: 4 parameters (phi1, phi2, phi12, rho12)")
    elif model_type == 'yan':
        if train_only_dl_du:
            num_params = 2  # du, dl
            print(f"[TRAIN] Training Yan model: 2 parameters (du, dl)")
        else:
            num_params = 10  # all parameters
            print(f"[TRAIN] Training Yan model: 10 parameters (all)")
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    
    inference_net = bf.networks.CouplingFlow(
        num_params=num_params,
        num_coupling_layers=inference_network_config['num_coupling_layers']
    )
    
    # Get data generator
    simulator = get_bf_simulator(config_file, train_only_dl_du=train_only_dl_du)
    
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
    
    # Create cosine decay schedule
    lr_schedule = keras.optimizers.schedules.CosineDecay( 
        initial_learning_rate=optimizer_config['lr'],
        decay_steps=nr_iterations,
        alpha=0.01
    )   
    
    optimizer = keras.optimizers.AdamW(
        learning_rate=lr_schedule,
        clipnorm=optimizer_config['clipnorm'],
        gradient_accumulation_steps=optimizer_config['gradient_accumulation_steps']
    )
    approximator.compile(optimizer=optimizer)
    
    # Pre-build networks before training
    print("Building networks manually before training...")
    
    dummy_input = keras.ops.zeros((batch_size, GRID_SIZE, GRID_SIZE, 2 * MAX_nr_replicates))
    _ = summary_net(dummy_input)
    
    approximator.build({
        "summary_variables": (batch_size, GRID_SIZE, GRID_SIZE, 2 * MAX_nr_replicates),
        "inference_variables": (batch_size, num_params),
    })
    
    print("Model build complete and ready for training.")
    
    # Train
    history = approximator.fit(
        epochs=nr_iterations, 
        num_batches=1, 
        batch_size=batch_size,  
        simulator=simulator
    )
    
    # Save history
    history_path = os.path.join(base_output_dir, "results", "history.pkl")
    os.makedirs(os.path.dirname(history_path), exist_ok=True)
    with open(history_path, 'wb') as f:
        pickle.dump(history, f)
    print(f"[SAVE] History object saved → {history_path}")      
    
    # Run evaluation
    run_full_evaluation(
        approximator=approximator,
        simulator=simulator,
        config_file=config_file,
        base_output_dir=base_output_dir,
        history=history,
        R_values=(MIN_nr_replicates, MIN_nr_replicates+500, MIN_nr_replicates+1000, MAX_nr_replicates),
        n_test=1000,
        n_post=1000,
        save_posteriors=False,  
        plot_posteriors=True,   
    )
    
if __name__ == '__main__':
    
    import numpy as np #DO NOT USE; USE ONLY FOR INITIALISING THE PRNGKEY IN THE CONFIG FILE
    import sys
     
    config_file_path = os.path.join('config_files','base_config.yaml')
    with open(config_file_path, 'r') as f:
        config_file = yaml.safe_load(f)
        
    model_name = config_file['model_config']['model_type']
        
        
    trained_models_path = os.path.join(os.getcwd(),'trained_models','model_name')

    
    # for loops to create new config_files
    num_coupling_layers_to_try = (6, 3, 5)
    conv_channels_to_try = ((32, 64), (32,64,128))
    conv_kernels_to_try = ((3, 3), (3,5,6))
    phi_sizes_to_try = ((128,), (64, 32,16))
    rho_sizes_to_try = ((128, 30), (64, 32, 30))
    lr_to_try        = (0.001, 0.005, 0.0005)
    clipnorm_to_try  = (1.0,3.0,)
    
    config_list = []
    
    for num_coupling_layers in  num_coupling_layers_to_try:
        for conv_channels, conv_kernels in zip(conv_channels_to_try, conv_kernels_to_try):
            for phi_sizes in phi_sizes_to_try:
                for rho_sizes in rho_sizes_to_try:
                    for lr in lr_to_try:
                        for clipnorm in clipnorm_to_try:
                            
                            config_to_add = deepcopy(config_file)
                            config_to_add['prng_key'] = np.random.randint(1,10000000) #config_file['prng_key']
                            config_to_add['config_id'] = len(config_list)
                            config_to_add['inference_network_config']['num_coupling_layers'] = num_coupling_layers
                            config_to_add['summary_network_config']['conv_channels'] = conv_channels
                            config_to_add['summary_network_config']['conv_kernels'] = conv_kernels
                            config_to_add['summary_network_config']['phi_sizes'] = phi_sizes
                            config_to_add['summary_network_config']['rho_sizes'] = rho_sizes
                            config_to_add['optimizer']['lr'] = lr
                            config_to_add['optimizer']['clipnorm'] = clipnorm
                            config_list.append(config_to_add)
                                

    # Parse command line arguments for start and end indices
    if len(sys.argv) == 3:
        start_idx = int(sys.argv[1])
        end_idx = int(sys.argv[2])
        print(f'Running configs from index {start_idx} to {end_idx}')
        config_list = config_list[start_idx:end_idx+1]  
    else:
        print(f'No indices provided, running all {len(config_list)} configs')
    
    # run a train for each config_file
    print(f'There are {len(config_list)} config files to try')
    for i, config_to_use in enumerate(config_list):
         print(f'Training with config {i}/{len(config_list)}')
         train(config_to_use)
         
    # Example usage from the command line    
    #sbatch file.sbatch 0 10    # Run configs 0-10
    #sbatch file.sbatch 11 20   # Run configs 11-20
    #sbatch file.sbatch 21 30   # Run configs 21-30