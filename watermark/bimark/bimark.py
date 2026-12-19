import copy
import time
import torch
import random
import hashlib
import numpy as np

from math import sqrt
from scipy import stats
from functools import partial
from transformers import LogitsProcessor, LogitsProcessorList

from ..base import BaseWatermark, BaseConfig
from ..auto_config import TransformersConfig

class BiMarkConfig(BaseConfig):
    """Config class for BiMark algorithm, load config file and initialize parameters."""
    
    def initialize_parameters(self) -> None:
        """Initialize algorithm-specific parameters."""
        self.base = self.config_dict['base']
        self.top_k = self.config_dict['top_k']
        self.c_key = self.config_dict['c_key']
        self.delta = self.config_dict['delta']
        self.gamma = self.config_dict['gamma']
        self.alpha = self.config_dict['alpha']
        self.layers_num = self.config_dict['layers_num']
        self.bit_idx_key = self.config_dict['bit_idx_key']
        self.window_size = self.config_dict['window_size']
        self.message_length = self.config_dict['message_length']
        self.store_spike_ents = self.config_dict['store_spike_ents']

        self.seed = self.config_dict['seed']
        np.random.seed(self.seed)

        self.cnt = 0
        self.message = None
        self.converted_message = None
        self.partition_seeds = [int(x) for x in np.random.choice(10000, size=self.layers_num, replace=False)]
        self.partition_masks = []

        for key in self.partition_seeds:
            num_V0 = int(self.vocab_size * 0.5)
            rng = np.random.default_rng(key)
            mask = np.zeros(self.vocab_size, dtype=bool)
            mask[rng.choice(self.vocab_size, num_V0, replace=False)] = True
            mask = torch.tensor(mask).to(torch.bool).to(self.device)
            self.partition_masks.append(mask)

    @property
    def algorithm_name(self) -> str:
        """Return the algorithm name."""
        return 'BiMark'

class BiMarkUtils(BiMarkConfig):
    """Utility class for BiMark algorithm, contains helper functions."""

    def __init__(self, config: BiMarkConfig, *args, **kwargs) -> None:
        self.config = config
        self.converted_msg_length = len(self._numberToBase(int("1" * self.config.message_length, 2), self.config.base))

    def prf(self, seed: torch.LongTensor, secret_key: int):
        if seed.dim() == 1:
            seed_str = ''.join(map(str, seed.tolist())) + str(secret_key)
            hash_digest = hashlib.sha256(seed_str.encode()).hexdigest()
            hash_int = int(hash_digest, 16)
            return hash_int % 2**32
        else:
            result = []
            for row in seed:
                seed_str = ''.join(map(str, row.tolist())) + str(secret_key)
                hash_digest = hashlib.sha256(seed_str.encode()).hexdigest()
                hash_int = int(hash_digest, 16)
                result.append(hash_int % 2**32) 
        return result

    def set_message(self, binary_msg: str = ""):
        self.config.message = binary_msg
        self.config.converted_message = self._convert_binary_to_base(binary_msg)

    def _convert_binary_to_base(self, binary_msg: str):
        decimal = int(binary_msg, 2)
        converted_msg = self._numberToBase(decimal, self.config.base)
        converted_msg = "0" * (self.converted_msg_length - len(converted_msg)) + converted_msg
        return converted_msg

    def _numberToBase(self, n, b):
        if n == 0:
            return str(0)
        digits = []
        while n:
            digits.append(int(n % b))
            n //= b
        return "".join(map(str, digits[::-1]))

    def _compute_z_score(self, observed_green_count, total_count, proportion=False):
        if not proportion:
            proportion = self.config.gamma
        numer = observed_green_count - proportion * total_count
        denom = sqrt(total_count * proportion * (1 - proportion))
        z = numer / denom
        return z
    
    def _compute_p_value(self, z):
        p_value = stats.norm.sf(z)
        return p_value

    def _z_test(self, COUNT):
        if len(COUNT[0]) == 1:
            observed_green_count = np.max(COUNT, axis=1)
        elif len(COUNT[0]) == 2:
            observed_green_count = np.min(np.max(COUNT, axis=1))
        total_count = np.sum(COUNT)
        score = self._compute_z_score(observed_green_count, total_count)
        p_value = self._compute_p_value(score)
        return score, p_value, observed_green_count, total_count
    
    def _zerobit_watermark_detector_stride(self, green_count, valid_tokens, stride):
        z_score_list, z_p_value_list = [], []
        stride_list = []
        for i in range(green_count.shape[0]):
            z_score = self._compute_z_score(green_count[i], valid_tokens[i])
            z_p_value = self._compute_p_value(z_score)
            z_score_list.append(z_score)
            z_p_value_list.append(z_p_value)
            stride_list.append(stride * i)
        return z_score_list, z_p_value_list, stride_list

    def verify_bimark_multibit(self, detect_gen_tokens, start=0, weight=0, stride=25):
        if weight == 0:
            weight = [1 for _ in self.config.partition_seeds]
        
        partition_masks = []
        for key in self.config.partition_seeds:
            num_V0 = int(self.config.vocab_size * 0.5)
            rng = np.random.default_rng(key)
            mask = np.zeros(self.config.vocab_size, dtype=bool)
            mask[rng.choice(self.config.vocab_size, num_V0, replace=False)] = True
            partition_masks.append(mask)
        stride_idx_list = [start + stride * i for i in range((len(detect_gen_tokens) - start) // stride + 1)]       
        
        green_count = [0 for _ in range(len(stride_idx_list) )]
        generate_count = [0 for _ in range(len(stride_idx_list) )]
        valid_count = [0 for _ in range(len(stride_idx_list) )]
        bits_green_count = [[0 for _ in range(len(self.config.message))] for _ in range(len(stride_idx_list) )]
        bits_valid_count = [[0 for _ in range(len(self.config.message))] for _ in range(len(stride_idx_list) )]

        hist = set()
        idx_s = 0
        for t in range(self.config.window_size, detect_gen_tokens.shape[-1]):
            try:
                generate_count[idx_s] += len(partition_masks)
            except:
                continue
            if idx_s < len(stride_idx_list):
                if (t - self.config.window_size) == stride_idx_list[idx_s]:
                    idx_s += 1
                    try:
                        generate_count[idx_s] = int(generate_count[idx_s-1])
                        green_count[idx_s] = int(green_count[idx_s-1])
                        valid_count[idx_s] = int(valid_count[idx_s-1])
                        bits_green_count[idx_s] = [item for item in bits_green_count[idx_s-1]]
                        bits_valid_count[idx_s] = [item for item in bits_valid_count[idx_s-1]]
                    except:
                        continue

            prefix = detect_gen_tokens[t - self.config.window_size: t]

            c_seed=self.prf(prefix, self.config.c_key) # seed
            rng_idx_seed = self.prf(prefix, self.config.bit_idx_key)
            
            if prefix not in hist:  # do not watermarking the same seed
                hist.add(prefix)
            else:
                continue
            rng_c = np.random.default_rng(c_seed)
            rng_bit_idx = np.random.default_rng(rng_idx_seed)

            c_list = rng_c.integers(0, 2, size=len(partition_masks))

            bit_idx = rng_bit_idx.integers(0, len(self.config.message))
            bit = int(self.config.message[bit_idx])

            token_idx = detect_gen_tokens[t].item()

            for i in range(len(partition_masks)):
                mask = partition_masks[i]
                if ((c_list[i] == 1 and bit == 0) or (c_list[i] == 0 and bit == 1)):
                    if mask[token_idx].item() is True:
                        green_count[idx_s] += 1 * weight[i]
                        bits_green_count[idx_s][bit_idx] += 1 * weight[i]
                elif ((c_list[i] == 1 and bit == 1) or (c_list[i] == 0 and bit == 0)):
                    if mask[token_idx].item() is False:
                        green_count[idx_s] += 1 * weight[i]
                        bits_green_count[idx_s][bit_idx] += 1 * weight[i]
                bits_valid_count[idx_s][bit_idx] += 1 * weight[i]
                valid_count[idx_s] += 1 * weight[i]

        z_score, z_p_value, stride_list = self._zerobit_watermark_detector_stride(np.array(green_count), valid_count, stride)
        
        z_score_bits = [[0 for _ in range(len(self.config.message))] for _ in range(len(stride_idx_list))]
        z_p_value_bits = [[0 for _ in range(len(self.config.message))] for _ in range(len(stride_idx_list))]
        for i in range(len(stride_idx_list)):
            for j in range(len(self.config.message)):
                try:
                    z_score_bit = self._compute_z_score(bits_green_count[i][j], bits_valid_count[i][j])
                    z_p_value_bit = self._compute_p_value(z_score_bit)
                    z_score_bits[i][j] = z_score_bit
                    z_p_value_bits[i][j] = z_p_value_bit
                except:
                    z_score_bits[i][j] = 0
                    z_p_value_bits[i][j] = 1

        z_score = list(map(float, z_score))
        z_p_value = list(map(float, z_p_value))
        
        return z_score, z_p_value, green_count,  generate_count, valid_count, stride_list, bits_green_count, bits_valid_count, z_score_bits, z_p_value_bits

    def decode_bimark_multibit_watermark(self, inputs, bits_len=0, weight=0, start=0, stride=25):
        if bits_len == 0:
            bits_len = len(self.config.message)

        if weight == 0:
            weight = [1 for _ in range(len(self.config.partition_seeds))]

        stride_idx_list = [start + stride * i for i in range((len(inputs) - start)//stride +1)]       
    
        COUNTS = [[[0, 0] for _ in range(bits_len)] for _ in range(len(stride_idx_list) )]
        
        partition_masks = []
        for key in self.config.partition_seeds:
            num_V0 = int(self.config.vocab_size * 0.5)
            rng = np.random.default_rng(key)
            mask = np.zeros(self.config.vocab_size, dtype=bool)
            mask[rng.choice(self.config.vocab_size, num_V0, replace=False)] = True
            partition_masks.append(mask)
    
        hist = set() 
        generate_counts = [0 for _ in range(len(stride_idx_list))]
        idx_s = 0
        for t in range(self.config.window_size, len(inputs)):
            try:
                generate_counts[idx_s] += 1
            except:
                continue
            if idx_s < len(stride_idx_list):
                if (t - self.config.window_size) == stride_idx_list[idx_s]:
                    idx_s += 1
                    try:
                        COUNTS[idx_s] = copy.deepcopy(COUNTS[idx_s-1])
                        generate_counts[idx_s] = generate_counts[idx_s-1]
                    except:
                        continue
            prefix = inputs[t - self.config.window_size: t]
            
            c_seed = self.prf(prefix, self.config.c_key) # seed
            # partition_idx_seed=prf(prefix, partition_idx_key)
            rng_idx_seed = self.prf(prefix, self.config.bit_idx_key)
            
            if prefix not in hist:  # do not watermarking the same seed
                hist.add(prefix)
            else:
                continue
            rng_c = np.random.default_rng(c_seed)
            
            rng_bit_idx = np.random.default_rng(rng_idx_seed)

            c_list = rng_c.integers(0, 2, size=len(partition_masks))

            bit_idx = rng_bit_idx.integers(0, bits_len)

            token_idx = inputs[t].item()

            for i in range(len(partition_masks)):
                mask = partition_masks[i]
                if ((c_list[i] == 1 and (mask[token_idx].item() is False)) or (c_list[i] == 0 and (mask[token_idx].item() is True))):
                    COUNTS[idx_s][bit_idx][1] += 1 * weight[i]
                elif ((c_list[i] == 1 and (mask[token_idx].item() is True)) or (c_list[i] == 0 and (mask[token_idx].item() is False))):
                    COUNTS[idx_s][bit_idx][0] += 1 * weight[i]
                else:
                    COUNTS[idx_s][bit_idx][random.randint(0, 1)] += 1 * weight[i]

        green_counts = []
        valid_counts = []
        z_scores = []
        p_values = []
        decode_bits = ['' for _ in range(len(COUNTS))]
        hit = [0 for _ in range(len(COUNTS))]
        hit_rate = []
        for i in range(len(COUNTS)):
            count = COUNTS[i]
            for j in range(len(count)):
                if count[j][0] > count[j][1]:
                    decode_bits[i] += '0'
                    if self.config.message[j] == '0':
                        hit[i] += 1
                elif count[j][0] < count[j][1]:
                    decode_bits[i] += '1'
                    if self.config.message[j] == '1':
                        hit[i] += 1
                else:
                    decode_bits[i] += 'x' # 'x' -> '0'
            hit_rate.append(hit[i] / bits_len)
            green_count = np.max(count, axis=-1).sum()
            valid_count = np.sum(count)
            z_score = self._compute_z_score(green_count, valid_count)
            p_value = self._compute_p_value(z_score)
            green_counts.append(green_count)
            valid_counts.append(valid_count)
            z_scores.append(z_score)
            p_values.append(p_value)

        # return COUNTS, generate_counts, green_counts, valid_counts, z_scores, p_values, decode_bits, hit, hit_rate
        return z_scores, decode_bits

class BiMarkLogitsProcessor(BiMarkUtils, LogitsProcessor):
    """LogitsProcessor class for BiMark algorithm, modifies logits distribution."""
    def __init__(self, config: BiMarkConfig, utils: BiMarkUtils, *args, **kwargs) -> None:
        self.config = config
        self.utils = utils

        self.spike_entropies = None

        if self.config.store_spike_ents:
            self._init_spike_entropies()

    def _init_spike_entropies(self):
        alpha = torch.exp(torch.tensor(self.config.delta)).item()
        gamma = self.config.gamma

        self.z_value = ((1 - gamma) * (alpha - 1)) / (1 - gamma + (alpha * gamma))
        self.expected_gl_coef = (gamma * alpha) / (1 - gamma + (alpha * gamma))

        # catch for overflow when bias is "infinite"
        if alpha == torch.inf:
            self.z_value = 1.0
            self.expected_gl_coef = 1.0

    def _get_spike_entropies(self):
        spike_ents = [[] for _ in range(len(self.spike_entropies))]
        for b_idx, ent_tensor_list in enumerate(self.spike_entropies):
            for ent_tensor in ent_tensor_list:
                spike_ents[b_idx].append(ent_tensor.item())
        return spike_ents

    def _get_and_clear_stored_spike_ents(self):
        spike_ents = self._get_spike_entropies()
        self.spike_entropies = None
        return spike_ents

    def _compute_spike_entropy(self, scores):
        # precomputed z value in init
        probs = scores.softmax(dim=-1)
        denoms = 1 + (self.z_value * probs)
        renormed_probs = probs / denoms
        sum_renormed_probs = renormed_probs.sum()
        return sum_renormed_probs
    
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """Process logits to add watermark."""
        if self.config.cnt == 0:
            self.hist = [set() for _ in range(input_ids.shape[0])]

        if self.config.cnt < self.config.window_size:
            self.config.cnt += 1
            return scores

        # original probability distribution
        score_topk = torch.topk(scores, self.config.top_k, dim=-1)
        prob_topk_values = torch.nn.functional.softmax(score_topk.values, dim=-1).to(self.config.device).to(torch.float32)
        prob_topk_indices = score_topk.indices

        self.config.cnt += 1

        prob_delta = torch.full((input_ids.shape[0], 1), self.config.delta, dtype=torch.float32).to(self.config.device)
        alpha = torch.full((input_ids.shape[0], 1), self.config.alpha, dtype=torch.float32).to(self.config.device)
        
        
        inputs = input_ids.to(self.config.device)
        prefix = inputs[:, -self.config.window_size:]
        
        c_seed=self.prf(prefix, self.config.c_key) # seeds for bit_flip
        bit_idx_seed = self.prf(prefix, self.config.bit_idx_key) # seeds for message bit index

        # record the signs of delta (the signs of beta are the opposite of delta) 
        # which depends on the message bit XOR balance bit   
        ops_stack = []
        skip_pos = []  # record the locations of repeated seeds
       
        for i in range(prefix.size(0)):
            if prefix[i] in self.hist[i]:  # do not use repeated seeds for watermarking
                skip_pos.append(i)
            else:
                self.hist[i].add(prefix[i])

            rng_c = np.random.default_rng(c_seed[i])
            c_list = rng_c.integers(0, 2, size=len(self.config.partition_masks))

            rng_bit_idx = np.random.default_rng(bit_idx_seed[i])
            bit_idx = rng_bit_idx.integers(0, len(self.config.message))
            bit = int(self.config.message[bit_idx])
            
            ops_list = []
            for c in c_list:
                if (c == 1 and bit == 0) or (c == 0 and bit == 1):
                    ops_list.append(1)
                elif (c == 0 and bit == 0) or (c == 1 and bit == 1):
                    ops_list.append(-1)
            ops_stack.append(ops_list)
        

        ops_stack = torch.tensor(ops_stack).to(self.config.device)
        
        for i in range(len(self.config.partition_masks)): 
            top_k_mask = self.config.partition_masks[i][prob_topk_indices]
            p0 = torch.sum(prob_topk_values * top_k_mask, -1, keepdim=True)
            mask_p0 = (p0 < 1e-30) + (1 - p0 < 1e-30)

            # values of delta and beta dependen on the input distribution
            delta = torch.max(torch.min(alpha / p0, 1 + prob_delta), torch.ones(prob_delta.shape).to(self.config.device)) - 1
            beta = torch.min(delta * p0 / (1 - p0), torch.ones(prob_delta.shape).to(self.config.device))

            delta[mask_p0 == 1] = 0
            beta[mask_p0 == 1] = 0

            delta[skip_pos] = 0
            beta[skip_pos] = 0

            delta = delta * ops_stack[:,i].unsqueeze(1)
            beta = beta * ops_stack[:,i].unsqueeze(1)

            delta = delta.expand(-1, prob_topk_values.shape[1])
            beta = beta.expand(-1, prob_topk_values.shape[1])

            prob_topk_values[top_k_mask == True] = prob_topk_values[top_k_mask == True] * (1+delta)[top_k_mask == True]
            prob_topk_values[top_k_mask == False] = prob_topk_values[top_k_mask == False] * (1-beta)[top_k_mask == False]

        prob = torch.zeros_like(scores, dtype=torch.float32).to(self.config.device)
        prob.scatter_(1, prob_topk_indices, prob_topk_values)
        
        new_scores = torch.log(prob).to(self.config.device)

        for b_idx, _ in enumerate(input_ids):
            if self.config.store_spike_ents:
                if self.spike_entropies is None:
                    self.spike_entropies = [[] for _ in range(input_ids.shape[0])]
                self.spike_entropies[b_idx].append(self._compute_spike_entropy(scores[b_idx]))

        return new_scores

class BiMark(BaseWatermark):
    """Top-level class for BiMark algorithm."""
    def __init__(self, algorithm_config: str | BiMarkConfig, transformers_config: TransformersConfig | None = None, *args, **kwargs) -> None:
        if isinstance(algorithm_config, str):
            self.config = BiMarkConfig(algorithm_config, transformers_config)
        elif isinstance(algorithm_config, BiMarkConfig):
            self.config = algorithm_config
        else:
            raise TypeError("algorithm_config must be either a path string or a SynthIDConfig instance")
        
        self.utils = BiMarkUtils(self.config)
        self.logits_processor = BiMarkLogitsProcessor(self.config, self.utils)

    def generate_watermarked_text(self, *args, **kwargs) -> str:
        """Generate watermarked text."""
        generate_with_watermark = partial(
            self.config.generation_model.generate,
            logits_processor=LogitsProcessorList([self.logits_processor]), 
            **self.config.gen_kwargs
        )

        # encoded_prompt = self.config.generation_tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(self.config.device)
        # encoded_watermarked_text = generate_with_watermark(**encoded_prompt)
        # watermarked_text = self.config.generation_tokenizer.batch_decode(encoded_watermarked_text, skip_special_tokens=True)[0]
        return generate_with_watermark, self.logits_processor

    def detect_watermark(self, text: str, return_dict: bool = True, *args, **kwargs):
        """Detect watermark in the text.
        
        Args:
            text (str): Text to detect watermark in
            return_dict (bool): Whether to return results as dictionary
        """

        # Encode text to token ids
        input_ids = self.config.generation_tokenizer(
            text, 
            return_tensors="pt", 
            add_special_tokens=False
        )["input_ids"][0].to(self.config.device)

        # verify_z_score, verify_z_p_value, verify_green_count,  verify_generate_counts, verify_valid_counts, stride_list, bits_green_count, bits_valid_count, z_score_bits, z_p_value_bits = self.utils.verify_bimark_multibit(input_ids)
        s_time = time.time()
        detect_z_scores, decode_bits = self.utils.decode_bimark_multibit_watermark(input_ids)
        e_time = time.time()

        return detect_z_scores[-1], decode_bits[-1], e_time - s_time