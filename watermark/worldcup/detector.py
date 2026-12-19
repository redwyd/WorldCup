# ============================================
# detector.py
# Description: Implementation of SynthID watermark detectors
# ============================================

import os
import abc
import tqdm
import math
import json
import torch
import numpy as np
from .detector_bayesian_torch import RawBayesianDetector
# from evaluation.dataset import C4Dataset
from math import sqrt
from collections import defaultdict

class SynthIDDetector(abc.ABC):
    """Base class for SynthID watermark detectors.
    
    This class defines the interface that all SynthID watermark detectors must implement.
    Subclasses should override the detect() method to implement specific detection algorithms.
    """

    def __init__(self):
        """Initialize the detector."""
        pass

    @abc.abstractmethod
    def detect(self, g_values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Detect watermark presence in the given g-values.

        Args:
            g_values: Array of shape [batch_size, seq_len, watermarking_depth] containing
                the g-values computed from the text.
            mask: Binary array of shape [batch_size, seq_len] indicating which g-values
                should be used in detection. g-values with mask value 0 are discarded.

        Returns:
            Array of shape [batch_size] containing detection scores, where higher values
            indicate stronger evidence of watermarking.

        Raises:
            NotImplementedError: This is an abstract method that must be implemented by subclasses.
        """
        raise NotImplementedError("Subclasses must implement detect()")

class MeanDetector(SynthIDDetector):

    def detect(self, g_values_list, mask, positions, message_length, keys_num, weights=None):
        z_scores = {}
        decoded_bits = ['x'] * message_length
        watermarking_depth = g_values_list[0].shape[-1]

        green_tokens = 0
        valid_tokens = 0
        z_scores = []
        for bit, token_indices in positions.items():
            bit_mask = np.zeros_like(mask)
            bit_mask[:, token_indices] = mask[:, token_indices]

            num_unmasked = np.sum(bit_mask, axis=1)
            num_unmasked = np.maximum(num_unmasked, 1e-8)

            scores_list = [0] * 2 * keys_num
            green_tokens_list = []
            valid_tokens_list = []
            for i in range(keys_num):
                # Method 1
                scores_list[i] = np.sum(g_values_list[i] * np.expand_dims(bit_mask, 2), axis=(1, 2)) / (
                    watermarking_depth * num_unmasked
                ).item()
                scores_list[i + keys_num] = np.sum(g_values_list[i + keys_num] * np.expand_dims(bit_mask, 2), axis=(1, 2)) / (
                    watermarking_depth * num_unmasked
                ).item()

                decoded_bits[bit[i] - 1] = 0 if scores_list[i] > scores_list[i + keys_num] else 1

                if decoded_bits[bit[i] - 1] == 0:
                    green_tokens_list.append(scores_list[i] * num_unmasked * watermarking_depth)
                else:
                    green_tokens_list.append(scores_list[i + keys_num] * num_unmasked * watermarking_depth)

                valid_tokens_list.append(num_unmasked * watermarking_depth)

            green_tokens += sum(green_tokens_list) / len(green_tokens_list)
            valid_tokens += sum(valid_tokens_list) / len(valid_tokens_list)
            z_scores.append(compute_z_score(green_tokens, valid_tokens))

        decoded_string = ''.join(str(b) for b in decoded_bits)

        return max(z_scores).tolist()[0], decoded_string

class MeanDetector_v0(SynthIDDetector):

    def detect(self, g_values_list, mask, positions, message_length, keys_num, weights=None):
        decoded_bits = ['x'] * message_length
        watermarking_depth = g_values_list[0].shape[-1]

        z_scores_list = []
        for bit, token_indices in positions.items():
            bit_mask = np.zeros_like(mask)
            bit_mask[:, token_indices] = mask[:, token_indices]

            num_unmasked = np.sum(bit_mask, axis=1)
            num_unmasked = np.maximum(num_unmasked, 1e-8)

            scores_list = [0] * 2 * keys_num
            expectations = []
            total_numbers = 0

            for i in range(keys_num):
                # Method 1
                scores_list[i] = np.sum(g_values_list[i] * np.expand_dims(bit_mask, 2), axis=(1, 2)) / (
                    watermarking_depth * num_unmasked
                ).item()
                scores_list[i + keys_num] = np.sum(g_values_list[i + keys_num] * np.expand_dims(bit_mask, 2), axis=(1, 2)) / (
                    watermarking_depth * num_unmasked
                ).item()

                decoded_bits[bit[i] - 1] = 0 if scores_list[i] > scores_list[i + keys_num] else 1

                expectations.append(scores_list[i] - scores_list[i + keys_num])
            
                total_numbers += num_unmasked * watermarking_depth
                z_scores_list.append(math.sqrt(total_numbers) * math.fabs(sum(expectations)))

        decoded_string = ''.join(str(b) for b in decoded_bits)

        return max(z_scores_list), decoded_string
    
class WeightedMeanDetector(SynthIDDetector):

    def detect(self, g_values_list, mask, positions, message_length, keys_num, weights=None):
        z_scores = {}
        decoded_bits = ['x'] * message_length
        watermarking_depth = g_values_list[0].shape[-1]

        if weights is None:
            weights = np.linspace(start=10, stop=1, num=watermarking_depth)

        # Normalise weights so they sum to watermarking_depth
        weights *= watermarking_depth / np.sum(weights)

        # Apply weights to g-values
        for i in range(2 * keys_num):
            g_values_list[i] = g_values_list[i] * np.expand_dims(weights, axis=(0, 1))

        green_tokens = 0
        valid_tokens = 0
        z_scores = []
        for bit, token_indices in positions.items():
            bit_mask = np.zeros_like(mask)
            bit_mask[:, token_indices] = mask[:, token_indices]

            num_unmasked = np.sum(bit_mask, axis=1)
            num_unmasked = np.maximum(num_unmasked, 1e-8)

            scores_list = [0] * 2 * keys_num
            green_tokens_list = []
            valid_tokens_list = []
            for i in range(keys_num):
                # Method 1
                scores_list[i] = np.sum(g_values_list[i] * np.expand_dims(bit_mask, 2), axis=(1, 2)) / (
                    watermarking_depth * num_unmasked
                ).item()
                scores_list[i + keys_num] = np.sum(g_values_list[i + keys_num] * np.expand_dims(bit_mask, 2), axis=(1, 2)) / (
                    watermarking_depth * num_unmasked
                ).item()

                decoded_bits[bit[i] - 1] = 0 if scores_list[i] > scores_list[i + keys_num] else 1

                if decoded_bits[bit[i] - 1] == 0:
                    green_tokens_list.append(scores_list[i] * num_unmasked * watermarking_depth)
                else:
                    green_tokens_list.append(scores_list[i + keys_num] * num_unmasked * watermarking_depth)

                valid_tokens_list.append(num_unmasked * watermarking_depth)

            green_tokens += sum(green_tokens_list) / len(green_tokens_list)
            valid_tokens += sum(valid_tokens_list) / len(valid_tokens_list)
            z_scores.append(compute_z_score(green_tokens, valid_tokens))

        decoded_string = ''.join(str(b) for b in decoded_bits)

        return max(z_scores).tolist()[0], decoded_string
        # return z_scores.tolist()[-1], decoded_string

class WeightedMeanDetector_v0(SynthIDDetector):

    def detect(self, g_values_list, mask, positions, message_length, keys_num, weights=None):
        z_scores = {}
        decoded_bits = ['x'] * message_length
        watermarking_depth = g_values_list[0].shape[-1]

        if weights is None:
            weights = np.linspace(start=10, stop=1, num=watermarking_depth)

        # Normalise weights so they sum to watermarking_depth
        weights *= watermarking_depth / np.sum(weights)

        # Apply weights to g-values
        for i in range(2 * keys_num):
            g_values_list[i] = g_values_list[i] * np.expand_dims(weights, axis=(0, 1))

        z_scores_list = []
        for bit, token_indices in positions.items():
            bit_mask = np.zeros_like(mask)
            bit_mask[:, token_indices] = mask[:, token_indices]

            num_unmasked = np.sum(bit_mask, axis=1)
            num_unmasked = np.maximum(num_unmasked, 1e-8)

            scores_list = [0] * 2 * keys_num
            expectations = []
            total_numbers = 0

            for i in range(keys_num):
                # Method 1
                scores_list[i] = np.sum(g_values_list[i] * np.expand_dims(bit_mask, 2), axis=(1, 2)) / (
                    watermarking_depth * num_unmasked
                ).item()
                scores_list[i + keys_num] = np.sum(g_values_list[i + keys_num] * np.expand_dims(bit_mask, 2), axis=(1, 2)) / (
                    watermarking_depth * num_unmasked
                ).item()

                decoded_bits[bit[i] - 1] = 0 if scores_list[i] > scores_list[i + keys_num] else 1

                expectations.append(scores_list[i] - scores_list[i + keys_num])
            
                total_numbers += num_unmasked * watermarking_depth
                z_scores_list.append(math.sqrt(total_numbers) * math.fabs(sum(expectations)))
                
        decoded_string = ''.join(str(b) for b in decoded_bits)

        return max(z_scores_list), decoded_string

def get_detector(detector_name: str, logits_processor):
    if detector_name == 'mean':
        return MeanDetector()
    elif detector_name == 'weighted_mean':
        return WeightedMeanDetector()
    else:
        raise ValueError(f"Detector {detector_name} not found.")

def compute_z_score(observed_count, T):
    """
    count refers to number of green tokens, T is total number of tokens
    If T <= 0, this means this position was not sampled. Return 0 for this.
    """
    if T <= 0:
        return 0
    expected_count = 0.5
    numer = observed_count - expected_count * T
    denom = sqrt(T * expected_count * (1 - expected_count))
    z = numer / denom
    return z