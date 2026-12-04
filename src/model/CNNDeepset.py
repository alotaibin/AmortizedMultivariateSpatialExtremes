# -*- coding: utf-8 -*-
"""
Created on Wed Nov 12 12:43:30 2025

@author: leonted
"""

# ---------------------------------------------------------------
# CNN-DeepSet Summary Network
# ---------------------------------------------------------------

import keras
import jax
from keras import ops, layers, Model
jax.config.update("jax_enable_x64", True)

class CNNDeepSetModel(keras.Model):
    def __init__(
        self,
        conv_channels=(8, 16),
        conv_kernels=(3, 3),
        phi_sizes=(128,),
        rho_sizes=(128, 30)
    ):
        super().__init__()

        # Build CNN layers dynamically
        cnn_layers = []
        for i, (channels, kernel) in enumerate(zip(conv_channels, conv_kernels)):
            cnn_layers.append(
                layers.Conv2D(channels, (kernel, kernel), activation="relu", padding="same")
            )
            if i < len(conv_channels) - 1:  # Add pooling except for last layer
                cnn_layers.append(layers.MaxPooling2D((2, 2)))
        cnn_layers.append(layers.GlobalAveragePooling2D())
        self.cnn = keras.Sequential(cnn_layers)

        # Build phi layers dynamically
        phi_layers = []
        for size in phi_sizes:
            phi_layers.append(layers.Dense(size, activation="relu"))
        self.phi = keras.Sequential(phi_layers)

        # Build rho layers dynamically
        rho_layers = []
        for size in rho_sizes:
            rho_layers.append(layers.Dense(size, activation="relu" if size != rho_sizes[-1] else None))
        self.rho = keras.Sequential(rho_layers)

    def call(self, inputs):
        B, G, _, F = ops.shape(inputs)
        R_max = F // 2
        # Step 1: Reshape to explicitly separate reps and channels
        inputs_reshaped = ops.reshape(inputs, [B, G, G, R_max, 2])
        # This gives: (B, 16, 16, R_max, 2)
        # Now dimension 3 is replicates, dimension 4 is channels

        # Step 2: Transpose to move replicates to the correct position
        inputs_reshaped = ops.transpose(inputs_reshaped, [0, 3, 1, 2, 4])
        # This gives: (B, R_max, 16, 16, 2)


        cnn_features = ops.reshape(inputs_reshaped, [-1, G, G, 2])
        cnn_features = self.cnn(cnn_features)
        cnn_features = ops.reshape(cnn_features, [B, R_max, -1])
        mask = ops.sum(ops.abs(inputs_reshaped), axis=[2, 3, 4]) > 0
        R_i = ops.sum(ops.cast(mask, "int64"), axis=1)
        masked_features = ops.where(mask[..., None], cnn_features, 0.0)
        phi_out = self.phi(masked_features)
        summed = ops.sum(phi_out, axis=1)
        aggregated = summed / (ops.cast(ops.maximum(R_i, 1), "float64")[:, None] + 1e-8)
        log_R = ops.log(ops.cast(ops.maximum(R_i, 1), "float64") + 1e-8)[:, None]
        aggregated_with_R = ops.concatenate([aggregated, log_R], axis=1)
        return self.rho(aggregated_with_R)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], 30)

    def compute_metrics(self, summary_variables, stage="training"):
        outputs = self(summary_variables)
        return {"outputs": outputs}

if __name__ == '__main__':

    # Example usage
    model = CNNDeepSetModel()

    # Custom architecture with multiple phi layers
    model = CNNDeepSetModel(
        conv_channels=(8, 16, 32),
        conv_kernels=(3, 3, 5),
        phi_sizes=(128, 64),
        rho_sizes=(128, 64, 20)
    )
