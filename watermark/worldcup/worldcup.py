import time
import torch
import random
import numpy as np

from functools import partial
from collections import defaultdict
from transformers import LogitsProcessor, LogitsProcessorList

from utils.prf import seeding_scheme_lookup, prf_lookup
from utils.transformers_config import TransformersConfig

from .detector import get_detector
from ..base import BaseWatermark, BaseConfig

class WorldCupConfig(BaseConfig):
    """Config class for WorldCup algorithm, load config file and initialize parameters."""
    
    def initialize_parameters(self) -> None:
        """Initialize algorithm-specific parameters."""
        self.sampling_table_size = self.config_dict['sampling_table_size']
        self.sampling_table_seed = self.config_dict['sampling_table_seed']
        self.context_history_size = self.config_dict['context_history_size']
        self.detector_name = self.config_dict['detector_type']
        self.threshold = self.config_dict['threshold']
        self.watermark_mode = self.config_dict['watermark_mode']
        self.num_leaves = self.config_dict['num_leaves']
        self.ngram_len = self.config_dict['ngram_len']
        self.activation_function = self.config_dict['activation_function']

        self.keys = self.config_dict['keys']
        self.keys_num = self.config_dict['keys_num']
        self.keys_list = []

        print(f"\033[33mkeys_num:{self.keys_num}\033[0m")

        self.base = self.config_dict['base']
        self.alpha = self.config_dict['alpha']
        self.seeding_scheme = self.config_dict['seeding_scheme']
        self.message_length = self.config_dict['message_length']
        self.use_position_prf = self.config_dict['use_position_prf']
        self.use_fixed_position = self.config_dict['use_fixed_position']
        self.store_spike_ents = self.config_dict['store_spike_ents']

        self.message = None
        self.message_char = None
        self.bit_position = None
        self.converted_message = None
        self.context_counter = defaultdict(int)
        self.positions = defaultdict(list)
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(self.sampling_table_seed)

        self.top_k = getattr(self.transformers_config, 'top_k', -1)
        self.temperature = getattr(self.transformers_config, 'temperature', 0.7)

        self._initialize_seeding_scheme(self.seeding_scheme)
        self._initialize_keys_list(self.keys, self.keys_num)

    def _initialize_seeding_scheme(self, seeding_scheme: str) -> None:
        """Initialize all internal settings of the seeding strategy from a colloquial, "public" name for the scheme."""
        self.prf_type, self.context_width, self.self_salt, self.hash_key = seeding_scheme_lookup(seeding_scheme, self.ngram_len - 1)
    
    def _initialize_keys_list(self, keys, keys_num) -> None:
        for index in range(keys_num):
            self.keys_list.append((np.array(keys) + index).tolist())

    @property
    def algorithm_name(self) -> str:
        """Return the algorithm name."""
        return 'WorldCup'

class WorldCupUtils:
    """Utility class for WorldCup algorithm, contains helper functions."""

    def __init__(self, config: WorldCupConfig, *args, **kwargs) -> None:
        self.config = config
        self.converted_msg_length = len(self._numberToBase(int("1" * self.config.message_length, 2), self.config.base))

    def accumulate_hash(
        self,
        current_hash: torch.LongTensor,
        data: torch.LongTensor,
        multiplier: int = 6364136223846793005,
        increment: int = 1,
    ) -> torch.LongTensor:
        """Accumulate hash of data on current hash.

        Method uses adapted linear congruential generator with newlib/musl parameters.

        This function has following property -
        f(x, data[T]) = f(f(x, data[:T - 1]), data[T])

        This function expects current_hash.shape and data.shape[:-1] to
        match/broadcastable.

        Args:
            current_hash: (shape,)
            data: (shape, tensor_len)
            multiplier: (int) multiplier of linear congruential generator
            increment: (int) increment of linear congruential generator

        Returns:
            updated hash (shape,)
        """
        for i in range(data.shape[-1]):
            current_hash = torch.add(current_hash, data[..., i])
            current_hash = torch.mul(current_hash, multiplier)
            current_hash = torch.add(current_hash, increment)
        return current_hash

    def update_scores(
        self,
        scores: torch.FloatTensor,
        g_values_list: list,
    ) -> torch.FloatTensor:
        """Updates scores using the g values.

        We assume that the scores are in the log space.
        Args:
            scores: Scores (batch_size, vocab_size).
            g_values: G values (batch_size, vocab_size, depth).

        Returns:
            Updated scores (batch_size, vocab_size).
        """
        _, _, depth = g_values_list[0].shape
        device = scores.device

        probs = torch.softmax(scores, dim=1)

        if self.config.keys_num == 1:
            for i in range(depth):
                g_values_at_depth = g_values_list[0][:, :, i]
                g_mass_at_depth = (g_values_at_depth * probs).sum(axis=1, keepdims=True)
                probs = probs * (1 + g_values_at_depth - g_mass_at_depth)
                
        else:
            size = 2 * self.config.keys_num
            probs_list = [probs.clone()] * size
            g_values_at_depth_list = [0] * size
            g_mass_at_depth_list = [0] * size

            for i in range(self.config.keys_num):
                for j in range(depth):
                    g_values_at_depth_list[i] = g_values_list[i][:, :, j]
                    g_values_at_depth_list[i + self.config.keys_num] = (1 - g_values_list[i])[:, :, j]

                    g_mass_at_depth_list[i] = (g_values_at_depth_list[i] * probs).sum(axis=1, keepdims=True)
                    g_mass_at_depth_list[i + self.config.keys_num] = (g_values_at_depth_list[i + self.config.keys_num] * probs).sum(axis=1, keepdims=True)
                    
                    probs_list[i] = probs_list[i] * (1 + g_values_at_depth_list[i] - g_mass_at_depth_list[i])
                    probs_list[i + self.config.keys_num] = probs_list[i + self.config.keys_num] * (1 + g_values_at_depth_list[i + self.config.keys_num] - g_mass_at_depth_list[i + self.config.keys_num])
                    
            entropy = -(probs * torch.log(probs + 1e-12)).sum(dim=1, keepdim=True)
            alpha = torch.sigmoid(entropy)

            a = sum(probs_list[:self.config.keys_num]) / self.config.keys_num
            b = sum(probs_list[self.config.keys_num:]) / self.config.keys_num

            # probs = a * (1 + alpha) - b * alpha
            # probs = a - b
            probs = a - b * alpha * 1.5

        log_probs = torch.log(probs)
        log_probs = torch.where(
            torch.isfinite(log_probs), log_probs, torch.tensor(-1e12, device=device)
        )
        return log_probs

    def update_scores_distortionary(
        self,
        scores: torch.FloatTensor,
        g_values_list: list,
        num_leaves: int,
    ) -> torch.FloatTensor:
        """Update scores using the g values for distortionary tournament watermarking.

        We assume that the scores are in the log space.
        Args:
            scores: Scores (batch_size, vocab_size).
            g_values: G values (batch_size, vocab_size, depth).
            num_leaves: Number of leaves per node in the tournament tree.

        Returns:
            Updated scores (batch_size, vocab_size).
        """
        _, _, depth = g_values_list[0].shape
        device = scores.device

        probs = torch.softmax(scores, dim=1)

        old_probs = probs
        old_log_probs = torch.log(probs)
        old_log_probs = torch.where(
            torch.isfinite(old_log_probs), old_log_probs, torch.tensor(-1e12, device=device)
        )

        if self.config.keys_num == 1:
            for i in range(depth):
                g_values_at_depth = g_values_list[0][:, :, i]
                g_mass_at_depth = (g_values_at_depth * probs).sum(axis=1, keepdims=True)
                coeff_not_in_g = (1 - g_mass_at_depth)**(num_leaves - 1)
                coeff_in_g = (1 - (1 - g_mass_at_depth)**(num_leaves)) / g_mass_at_depth
                coeffs = torch.where(
                    torch.logical_and(g_values_at_depth == 1, probs > 0),
                    coeff_in_g, coeff_not_in_g)
                probs = probs * coeffs
        else:
            size = 2 * self.config.keys_num
            probs_list = [probs.clone()] * size
            g_values_at_depth_list = [0] * size
            g_mass_at_depth_list = [0] * size
            coeff_not_in_g_list = [0] * size
            coeff_in_g_list = [0] * size
            coeffs_list = [0] * size

            for i in range(self.config.keys_num):
                for j in range(depth):
                    g_values_at_depth_list[i] = g_values_list[i][:, :, j]
                    g_values_at_depth_list[i + self.config.keys_num] = (1 - g_values_list[i])[:, :, j]

                    g_mass_at_depth_list[i] = (g_values_at_depth_list[i] * probs).sum(axis=1, keepdims=True)
                    g_mass_at_depth_list[i + self.config.keys_num] = (g_values_at_depth_list[i + self.config.keys_num] * probs).sum(axis=1, keepdims=True)

                    coeff_not_in_g_list[i] = (1 - g_mass_at_depth_list[i])**(num_leaves - 1)
                    coeff_not_in_g_list[i + self.config.keys_num] = (1 - g_mass_at_depth_list[i + self.config.keys_num])**(num_leaves - 1)

                    coeff_in_g_list[i] = (1 - (1 - g_mass_at_depth_list[i])**(num_leaves)) / g_mass_at_depth_list[i]
                    coeff_in_g_list[i + self.config.keys_num] = (1 - (1 - g_mass_at_depth_list[i + self.config.keys_num])**(num_leaves)) / g_mass_at_depth_list[i + self.config.keys_num]

                    coeffs_list[i] = torch.where(torch.logical_and(g_values_at_depth_list[i] == 1, probs > 0), coeff_in_g_list[i], coeff_not_in_g_list[i])
                    coeffs_list[i + self.config.keys_num] = torch.where(torch.logical_and(g_values_at_depth_list[i + self.config.keys_num] == 1, probs > 0), coeff_in_g_list[i + self.config.keys_num], coeff_not_in_g_list[i + self.config.keys_num])
                    
                    probs_list[i] = probs_list[i] * coeffs_list[i]
                    probs_list[i + self.config.keys_num] = probs_list[i + self.config.keys_num] * coeffs_list[i + self.config.keys_num]
                    
            entropy = -(probs * torch.log(probs + 1e-12)).sum(dim=1, keepdim=True)

            if self.config.activation_function == 'sigmoid':
                beta = torch.sigmoid(entropy) * self.config.alpha
            elif self.config.activation_function == 'relu':
                beta = torch.relu(entropy) * self.config.alpha
            elif self.config.activation_function == 'tanh':
                beta = torch.tanh(entropy) * self.config.alpha
            else:   
                raise ValueError(f"Invalid activation function: {self.config.activation_function}")

            a = sum(probs_list[:self.config.keys_num]) / self.config.keys_num
            b = sum(probs_list[self.config.keys_num:]) / self.config.keys_num

            # probs = a - b
            probs = a - b * beta

            # cond = (entropy < 0.1)
            # probs = torch.where(
            #     cond,
            #     a / 2 - b / 2,
            #     a * (1 + alpha) - b * alpha
            # )

        log_probs = torch.log(probs)
        log_probs = torch.where(
            torch.isfinite(log_probs), log_probs, torch.tensor(-1e12, device=device)
        )

        return log_probs
    
    def mean_score_numpy(self, g_values, mask):
        """
        Args:
            g_values: shape [batch_size, seq_len, watermarking_depth]
            mask: shape [batch_size, seq_len]
        Returns:
            scores: shape [batch_size]
        """
        watermarking_depth = g_values.shape[-1]
        num_unmasked = np.sum(mask, axis=1)  # shape [batch_size]
        return np.sum(g_values * np.expand_dims(mask, 2), axis=(1, 2)) / (
                watermarking_depth * num_unmasked
        )
    
    def weighted_mean_score_numpy(
        self,
        g_values: np.ndarray,
        mask: np.ndarray,
        weights: np.ndarray = None,
    ) -> np.ndarray:
        """Computes the Weighted Mean score.

        Args:
            g_values: g-values of shape [batch_size, seq_len, watermarking_depth]
            mask: A binary array shape [batch_size, seq_len] indicating which g-values
                should be used. g-values with mask value 0 are discarded
            weights: array of non-negative floats, shape [watermarking_depth]. The
                weights to be applied to the g-values. If not supplied, defaults to
                linearly decreasing weights from 10 to 1

        Returns:
            Weighted Mean scores, of shape [batch_size]. This is the mean of the
            unmasked g-values, re-weighted using weights.
        """
        watermarking_depth = g_values.shape[-1]

        if weights is None:
            weights = np.linspace(start=10, stop=1, num=watermarking_depth)

        # Normalise weights so they sum to watermarking_depth
        weights *= watermarking_depth / np.sum(weights)

        # Apply weights to g-values
        g_values = g_values * np.expand_dims(weights, axis=(0, 1))

        num_unmasked = np.sum(mask, axis=1)  # shape [batch_size]
        return np.sum(g_values * np.expand_dims(mask, 2), axis=(1, 2)) / (
            watermarking_depth * num_unmasked
        )

    def get_current_bit(self, bit_position):
        # embedding stage
        if self.config.converted_message:
            return int(self.config.converted_message[bit_position - 1])
        # extraction stage
        else:
            return 0

    def get_current_k_bit(self, bit_position):
        # embedding stage
        if self.config.converted_message:
            postions = []
            for i in range(self.config.keys_num):
                postions.append(int(self.config.converted_message[bit_position[i] - 1]))
            return postions
        # extraction stage
        else:
            return [0] * self.config.keys_num

    def _seed_rng(self, input_ids: torch.LongTensor) -> None:
        """Seed RNG from local context. Not batched, because the generators we use (like cuda.random) are not batched."""
        # Need to have enough context for seed generation
        if input_ids.shape[-1] < self.config.context_width:
            raise ValueError(f"seeding_scheme requires at least a {self.config.context_width} token prefix to seed the RNG.")

        prf_key = prf_lookup[self.config.prf_type](input_ids[-self.config.context_width:], salt_key=self.config.hash_key)
        if self.config.use_position_prf:
            position_prf_key = prf_lookup["anchored_minhash_prf"](input_ids[-2:], salt_key=self.config.hash_key)
        else:
            position_prf_key = prf_key
        self.prf_key = prf_key

        # seeding for bit position
        random.seed(position_prf_key % (2**64 - 1))
        if self.config.use_fixed_position:
            self.config.bit_position = list(range(1, self.converted_msg_length + 1))[self.position_increment % self.converted_msg_length]
        else:
            assert self.converted_msg_length % self.config.keys_num == 0
            block = random.randint(1, self.converted_msg_length // self.config.keys_num)
            positions = []
            for index in range(self.config.keys_num):
                positions.append((block - 1) * self.config.keys_num + index + 1)

        self.config.bit_position = tuple(positions)
        self.config.message_char = self.get_current_k_bit(self.config.bit_position)

        # enable for long, interesting streams of pseudorandom numbers: print(prf_key)
        self.config.rng.manual_seed(prf_key % (2**64 - 1))  # safeguard against overflow from long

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

class WorldCupState:
  """WorldCup watermarking state."""

  def __init__(
      self,
      batch_size: int,
      ngram_len: int,
      context_history_size: int,
      device: torch.device,
  ):
    """Initializes the state.

    Args:
      batch_size: Batch size.
      ngram_len: Ngram length.
      context_history_size: Size of the tensor to keep track of seen contexts.
      device: Device to use.
    """
    self.context = torch.zeros(
        (batch_size, ngram_len - 1),
        dtype=torch.int64,
        device=device,
    )
    self.context_history = torch.zeros(
        (batch_size, context_history_size),
        dtype=torch.int64,
        device=device,
    )
    self.num_calls = 0

class WorldCupLogitsProcessor(LogitsProcessor):
    """LogitsProcessor for WorldCup algorithm, process logits to add watermark."""

    def __init__(self, config: WorldCupConfig, utils: WorldCupUtils, *args, **kwargs) -> None:
        self.config = config
        self.utils = utils
        self.state = None
        
        # Initialize parameters from config
        self.ngram_len = config.ngram_len
        self.keys = torch.tensor(config.keys, device=config.device)
        self.sampling_table_size = config.sampling_table_size
        self.context_history_size = config.context_history_size
        self.device = config.device

        # Initialize sampling table
        self.sampling_table = torch.randint(
            low=0,
            high=2,
            size=(self.sampling_table_size,),
            generator=self.config.rng,
            device=self.device,
        )

        self.spike_entropies = None

        if self.config.store_spike_ents:
            self._init_spike_entropies()

    def _init_spike_entropies(self):
        alpha = torch.exp(torch.tensor(2.0)).item()
        gamma = 0.5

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
        scores_processed = scores / self.config.temperature
        batch_size, vocab_size = scores.shape

        if self.config.top_k > 0:
            top_k_result = torch.topk(scores_processed, k=self.config.top_k, dim=1)
            scores_top_k = top_k_result.values
            # scores_top_k shape [batch_size, top_k]
            top_k_indices = top_k_result.indices
            # top_k_indices shape [batch_size, top_k]
        else:
            scores_top_k = scores_processed
            top_k_indices = torch.stack([
                torch.arange(vocab_size, device=self.device)
                for _ in range(batch_size)
            ])
        
        # Initialize state if needed
        if self.state is None:
            self.state = {
                "context": torch.zeros((batch_size, self.ngram_len - 1), dtype=torch.int64, device=self.device),
                "context_history": torch.zeros((batch_size, self.context_history_size), dtype=torch.int64, device=self.device),
                "num_calls": 0
            }
        
        # Update context with last input token
        if self.state["num_calls"] > 0:
            self.state["context"] = torch.cat((self.state["context"], input_ids[:, -1:]), dim=1)
            self.state["context"] = self.state["context"][:, 1:]
        
        self.state["num_calls"] += 1

        self.config.rng = torch.Generator(device=input_ids.device) if self.config.rng is None else self.config.rng

        message_list = []
        for b_idx, input_seq in enumerate(input_ids):
            self.utils._seed_rng(input_ids=input_seq)
            message_list.append(self.config.message_char)
            self.config.positions[self.config.bit_position].append(self.config.message_char)
                
        g_values_0_list = []
        for i in range(self.config.keys_num):
            # Generate ngram keys and sample g values
            self.keys = torch.tensor(self.config.keys_list[i], device=self.config.device)
            ngram_keys, hash_context = self._compute_keys(self.state["context"], top_k_indices)
            g_values_0 = self.sample_g_values(ngram_keys)
            g_values_0_list.append(g_values_0)

        g_values_1_list = []
        for i in range(self.config.keys_num):
            g_values_1 = 1 - g_values_0_list[i]
            g_values_1_list.append(g_values_1)

        g_values_list = [torch.zeros_like(g_values_0_list[0]) for _ in range(self.config.keys_num)]
        
        for b_idx, message_char_list in enumerate(message_list):
            for i in range(self.config.keys_num):
                g_values_list[i][b_idx] = g_values_0_list[i][b_idx] if message_char_list[i] == 0 else g_values_1_list[i][b_idx]

        # for idx, message_char in enumerate(message_list):
        #     g_values[idx] = g_values[idx] if message_char == 1 else 1 - g_values[idx]

        # g_values = g_values if self.message_char == 1 else 1 - g_values

        if self.config.watermark_mode == "non-distortionary":
            # Update scores based on g values
            updated_scores = self.utils.update_scores(scores_top_k, g_values_list)
            
            # Check for repeated context
            hash_context = hash_context[:, None]
            is_repeated = (self.state["context_history"] == hash_context).any(dim=1, keepdim=True)[0]
            # Update context history
            self.state["context_history"] = torch.cat((hash_context, self.state["context_history"]), dim=1)[:, :-1]

        elif self.config.watermark_mode == "distortionary":
            # Update scores based on g values
            updated_scores = self.utils.update_scores_distortionary(scores_top_k, g_values_list, self.config.num_leaves)
            
            # Disable context repetition check
            is_repeated = torch.tensor([False] * batch_size, device=self.device)

        for b_idx, _ in enumerate(input_ids):
            if self.config.store_spike_ents:
                if self.spike_entropies is None:
                    self.spike_entropies = [[] for _ in range(input_ids.shape[0])]
                self.spike_entropies[b_idx].append(self._compute_spike_entropy(scores[b_idx]))

        # Return original scores if context is repeated, otherwise return updated scores
        return torch.where(is_repeated.unsqueeze(1), scores, updated_scores)

    def _compute_keys(self, context: torch.LongTensor, top_k_indices: torch.LongTensor) -> tuple[torch.LongTensor, torch.LongTensor]:
        """Compute ngram keys for given context and possible next tokens."""
        batch_size = context.shape[0]
        
        # Initial hash of context
        hash_result = torch.ones(batch_size, device=self.device, dtype=torch.long)
        hash_context = self.utils.accumulate_hash(hash_result, context)
        
        # Compute hash for each possible continuation
        hash_result = torch.vmap(self.utils.accumulate_hash, in_dims=(None, 1), out_dims=1)(
            hash_context, top_k_indices[:, :, None]
        )
        
        # Add watermarking keys
        keys = self.keys[None, None, :, None]
        hash_result = torch.vmap(self.utils.accumulate_hash, in_dims=(None, 2), out_dims=2)(
            hash_result, keys
        )
        
        return hash_result, hash_context

    def sample_g_values(self, ngram_keys: torch.LongTensor) -> torch.LongTensor:
        """Sample g values from pre-computed sampling table."""
        ngram_keys = ngram_keys % self.sampling_table_size
        sampling_table = self.sampling_table.reshape((1, 1, self.sampling_table_size))
        return torch.take_along_dim(sampling_table, indices=ngram_keys, dim=2)
    
    def compute_g_values(
        self,
        input_ids: torch.LongTensor,
    ) -> torch.LongTensor:
        """Computes g values for each ngram from the given sequence of tokens.

        Args:
            input_ids: Input token ids (batch_size, input_len).

        Returns:
            G values (batch_size, input_len - (ngram_len - 1), depth).
        """ 
        ngrams = input_ids.unfold(dimension=1, size=self.ngram_len, step=1)
        ngram_keys = self.compute_ngram_keys(ngrams)
        return self.sample_g_values(ngram_keys)
    
    def compute_ngram_keys(
      self,
        ngrams: torch.LongTensor,
    ) -> torch.LongTensor:
        """Computes random keys for each ngram and depth.

        Args:
            ngrams: Ngrams (batch_size, num_ngrams, ngram_len).

        Returns:
            ngram keys (batch_size, num_ngrams, depth).
        """
        if len(ngrams.shape) != 3:
            raise ValueError(
                "Ngrams should be of shape (batch_size, num_ngrams, ngram_len), but"
                f" is {ngrams.shape}"
        )
        if ngrams.shape[2] != self.ngram_len:
            raise ValueError(
                "Ngrams should be of shape (batch_size, num_ngrams, ngram_len),"
                f" where ngram_len is {self.ngram_len}, but is {ngrams.shape}"
            )
        batch_size, _, _ = ngrams.shape

        hash_result = torch.ones(batch_size, device=self.device, dtype=torch.long)
        # hash_result shape [batch_size,]
        # ngrams shape [batch_size, num_ngrams, ngram_len]
        hash_result = torch.vmap(
            self.utils.accumulate_hash, in_dims=(None, 1), out_dims=1
        )(hash_result, ngrams)
        # hash_result shape [batch_size, num_ngrams]

        keys = self.keys[None, None, :, None]
        # hash_result shape [batch_size, num_ngrams]
        # keys shape [1, 1, depth, 1]
        hash_result = torch.vmap(
            self.utils.accumulate_hash, in_dims=(None, 2), out_dims=2
        )(hash_result, keys)
        # hash_result shape [batch_size, num_ngrams, depth]

        return hash_result

    def compute_eos_token_mask(
        self,
        input_ids: torch.LongTensor,
        eos_token_id: int,
    ) -> torch.LongTensor:
        """Computes repetitions mask.

        1 stands for ngrams that don't contain EOS tokens and vice versa.

        Args:
            input_ids: Input token ids (batch_size, input_len).
            eos_token_id: EOS token ID.

        Returns:
            EOS token mask (batch_size, input_len).
        """
        noneos_masks = []
        all_eos_equated = input_ids == eos_token_id
        for eos_equated in all_eos_equated:
            nonzero_idx = torch.nonzero(eos_equated)
            noneos_mask = torch.ones_like(eos_equated)
            if nonzero_idx.shape[0] != 0:
                noneos_mask[nonzero_idx[0][0]:] = 0
            noneos_masks.append(noneos_mask)
        return torch.stack(noneos_masks, dim=0)

    def compute_context_repetition_mask(
        self,
        input_ids: torch.LongTensor,
    ) -> torch.LongTensor:
        """Computes repetition mask.

        0 and 1 stand for repeated and not repeated context n-1 grams respectively.

        Args:
            input_ids: Input token ids (batch_size, input_len).

        Returns:
            Repetitions mask (batch_size, input_len - (ngram_len - 1)).
        """
        batch_size, _ = input_ids.shape
        state = WorldCupState(
            batch_size=batch_size,
            ngram_len=self.ngram_len,
            context_history_size=self.context_history_size,
            device=self.device,
        )
        contexts = input_ids[:, :-1].unfold(
            dimension=1,
            size=self.ngram_len - 1,
            step=1,
        )
        _, num_contexts, _ = contexts.shape

        are_repeated_contexts = []
        for i in range(num_contexts):
            context = contexts[:, i, :]
            hash_result = torch.ones(batch_size, device=self.device, dtype=torch.long)
            context_hash = self.utils.accumulate_hash(hash_result, context)[
                :, None
            ]
            is_repeated_context = (state.context_history == context_hash).any(
                dim=1,
                keepdim=True,
            )
            are_repeated_contexts.append(is_repeated_context)
            state.context_history = torch.concat(
                (context_hash, state.context_history),
                dim=1,
            )[:, :-1]
        are_repeated_contexts = torch.concat(are_repeated_contexts, dim=1)

        return torch.logical_not(are_repeated_contexts)


class WorldCup(BaseWatermark):
    """Top-level class for WorldCup algorithm."""

    def __init__(self, algorithm_config: str | WorldCupConfig, transformers_config: TransformersConfig | None = None, *args, **kwargs) -> None:
        if isinstance(algorithm_config, str):
            self.config = WorldCupConfig(algorithm_config, transformers_config)
        elif isinstance(algorithm_config, WorldCupConfig):
            self.config = algorithm_config
        else:
            raise TypeError("algorithm_config must be either a path string or a SynthIDConfig instance")
        
        self.utils = WorldCupUtils(self.config)
        self.logits_processor = WorldCupLogitsProcessor(self.config, self.utils)

        self.config.detector_name = 'weighted_mean' if self.config.keys_num == 1 else 'mean'
        print(f"Detector: {self.config.detector_name}")
        self.detector = get_detector(self.config.detector_name, self.logits_processor)
    
    def generate_watermarked_text(self, *args, **kwargs) -> str:
        """Generate watermarked text."""
        generate_with_watermark = partial(
            self.config.generation_model.generate,
            logits_processor=LogitsProcessorList([self.logits_processor]), 
            **self.config.gen_kwargs,
        )
        return generate_with_watermark, self.logits_processor

    def detect_watermark(self, text: str, return_dict: bool = True, *args, **kwargs):
        """Detect watermark in the text.
        
        Args:
            text (str): Text to detect watermark in
            return_dict (bool): Whether to return results as dictionary
            
        Returns:
            Union[Dict[str, Union[bool, float]], Tuple[bool, float]]: Detection results
        """
        # Encode text to token ids
        encoded_text = self.config.generation_tokenizer(
            text, 
            return_tensors="pt", 
            add_special_tokens=False
        )["input_ids"].to(self.config.device)

        self.config.rng = torch.Generator(device=encoded_text.device) if self.config.rng is None else self.config.rng
        
        s_time = time.time()
        positions = defaultdict(list)
        tokens = defaultdict(list)
        for _, input_seq in enumerate(encoded_text):
            for index in range(self.config.ngram_len - 1, len(input_seq)):
                input_ids = input_seq[:index]
                self.utils._seed_rng(input_ids=input_ids)
                positions[self.config.bit_position].append(index - self.config.ngram_len + 1)
                tokens[self.config.bit_position].append(input_seq[index])

        g_values_0_list = []
        for i in range(self.config.keys_num):
            # Generate ngram keys and sample g values
            self.logits_processor.keys = torch.tensor(self.config.keys_list[i], device=self.config.device)
            g_values_0 = self.logits_processor.compute_g_values(encoded_text)
            g_values_0_list.append(g_values_0)

        g_values_1_list = []
        for i in range(self.config.keys_num):
            g_values_1 = 1 - g_values_0_list[i]
            g_values_1_list.append(g_values_1)

        # g_values_1 = 1 - g_values_0

        # Create eos mask
        eos_mask = self.logits_processor.compute_eos_token_mask(
            input_ids=encoded_text,
            eos_token_id=self.config.generation_tokenizer.eos_token_id
        )[:, self.config.ngram_len - 1:]
        
        if self.config.watermark_mode == "non-distortionary":
            # Compute context repetition mask
            context_repetition_mask = self.logits_processor.compute_context_repetition_mask(
                input_ids=encoded_text
            )
        
            # Combine masks
            combined_mask = context_repetition_mask * eos_mask
        
        elif self.config.watermark_mode == "distortionary":
            combined_mask = eos_mask
        
        # Calculate mean score
        g_values_np_list = [0] * 2 * self.config.keys_num
        for i in range(self.config.keys_num):
            g_values_np_list[i] = g_values_0_list[i].cpu().numpy()
            g_values_np_list[i + self.config.keys_num] = g_values_1_list[i].cpu().numpy()

        mask_np = combined_mask.cpu().numpy()
        
        z_score, pred_message = self.detector.detect(g_values_np_list, mask_np, positions, self.config.message_length, self.config.keys_num)

        e_time = time.time()

        return z_score, pred_message, e_time - s_time
