import time
import torch
import random
import pickle

import numpy as np

from math import sqrt
from typing import List
from scipy import special
from functools import partial
from transformers import LogitsProcessor, LogitsProcessorList

from utils.generalizedReedSolomon import Generalized_Reed_Solomon

from ..base import BaseWatermark, BaseConfig
from ..auto_config import TransformersConfig

class SegMarkConfig(BaseConfig):
    """Config class for SegMark algorithm, load config file and initialize parameters."""
    def initialize_parameters(self) -> None:
        """Initialize algorithm-specific parameters."""
        self.base = self.config_dict['base']
        self.seed = self.config_dict['seed']
        self.method = self.config_dict['method']
        self.gamma = self.config_dict['gamma']
        self.delta = self.config_dict['delta']
        self.ngram = self.config_dict['ngram']
        self.seeding = self.config_dict['seeding']
        self.salt_key = self.config_dict['salt_key']
        self.message_length = self.config_dict['message_length']
        self.store_spike_ents = self.config_dict['store_spike_ents']

        self.gf_segments_num, self.segments_num, self.segment_bit = self._initialize_segments_num_and_bit(self.message_length)

        if self.method == 'rsbh':
            with open(f"./watermark/segmark/balanced_hash/map_freq_{self.config_dict['target_model_name'].lower()}.pkl", 'rb') as f:
                self.bh_mapping = pickle.load(f)

        self.message = None
        self.segments = None
        self.gf_segments = None
        self.converted_message = None
        self.hashtable = torch.randperm(1000003)
        self.rng = torch.Generator()
        self.eos_id = self.transformers_config.tokenizer.eos_token_id

    def _initialize_segments_num_and_bit(self, message_length):
        if message_length == 16:
            return (6, 4, 4)
        elif message_length == 24:
            return (5, 3, 8)
        elif message_length == 32:
            return (6, 4, 8)
        elif message_length == 48:
            return (10, 6, 8)
        elif message_length == 64:
            return (12, 8, 8)

class SegMarkUtils(SegMarkConfig):
    """Utility class for SegMark algorithm, contains helper functions."""
    def __init__(self, config: SegMarkConfig, *args, **kwargs) -> None:
        self.config = config

        self.rs = Generalized_Reed_Solomon(
            field_size=2,
            message_length=self.config.gf_segments_num,
            payload_length=self.config.segments_num,
            symbol_size=self.config.segment_bit,
            p_factor=1
        )

    def hashint(self, integer_tensor: torch.LongTensor) -> torch.LongTensor:
        return self.config.hashtable[integer_tensor.cpu() % len(self.config.hashtable)] # basically attributes each element a random int, based on its original value

    def get_seed_rng(self, input_ids: torch.LongTensor) -> int: # input_ids is likely to be ngrams in tensor like [x^-h, x^{-h+1},..., x^{-1}]
        if self.config.seeding == 'hash':
            seed = self.config.seed
            for i in input_ids:
                seed = (seed * self.config.salt_key + i.item()) % (2 ** 64 - 1)
        elif self.config.seeding == 'additive':
            seed = self.config.salt_key * torch.sum(input_ids).item()
            seed = self.hashint(seed)
        elif self.config.seeding == 'skip':
            seed = self.config.salt_key * input_ids[0].item()
            seed = self.hashint(seed)
        elif self.config.seeding == 'min':
            seed = self.hashint(self.config.salt_key * input_ids)
            seed = torch.min(seed).item()
        return seed
    
    def set_message(self, binary_msg: str = ""):
        # self.config.message = binary_msg
        self.config.message = random.randint(0, 2 ** self.config.message_length - 1)

        # 1. divide original message into segments
        mask = 2 ** self.config.segment_bit - 1
        self.config.segments = [
            (int(self.config.message) >> (self.config.segment_bit * i)) & mask for i in range(self.config.segments_num)
        ]
        # 2. encode segments with RS
        self.config.gf_segments = [int(i) for i in self.rs.encode(self.config.segments)]

    def score_tok(self, ngram_tokens, token_id):
        seed = self.get_seed_rng(ngram_tokens)
        self.config.rng.manual_seed(seed)
        r_length = self.config.vocab_size
        scores = torch.zeros(r_length) # scores tensor of all possible payloads
        vocab_permutation = torch.randperm(r_length, generator=self.config.rng)
        greenlist = vocab_permutation[:int(self.config.gamma * r_length)] # gamma * n toks in the greenlist
        scores[greenlist] = 1 
        return scores.roll(-token_id.item()) 

    def get_aggregate_scores(self, input_ids: List[str], scoring_method: str="none"):
        bsz = len(input_ids)

        score_lists = [[] for i in range(bsz)]
        ntoks_arr = []
        random_int_list = []
        for ii in range(bsz):
            total_len = len(input_ids[ii])
            start_pos = self.config.ngram + 1
            # aggr scores for each payload segments
            rt_aggr_list = [torch.zeros(2 ** self.config.segment_bit) for i in range(self.config.gf_segments_num)]
            seen_ntuples = set()
            for cur_pos in range(start_pos, total_len):
                ngram_tokens = input_ids[ii][cur_pos-self.config.ngram:cur_pos] # h
                if scoring_method == 'v1': # v1: only count unique [x^{-h}, x^{-h+1}, ..., x^{-1}]
                    tup_for_unique = tuple(ngram_tokens)
                    if tup_for_unique in seen_ntuples:
                        continue
                    seen_ntuples.add(tup_for_unique)
                elif scoring_method == 'v2': # v2: only count unique [x^{-h}, x^{-h+1}, ..., x^{-1}, x^0]
                    tup_for_unique = tuple(ngram_tokens + input_ids[ii][cur_pos:cur_pos+1])
                    if tup_for_unique in seen_ntuples:
                        continue
                    seen_ntuples.add(tup_for_unique)
                rt = self.score_tok(ngram_tokens, input_ids[ii][cur_pos]) 
                rt = rt[:(2**self.config.segment_bit)] # rt: contribution of token t on each payloads

                # determine which segment current token is embedding
                if self.config.method == 'rs':
                    random_int = torch.randint(low=0, high=self.config.gf_segments_num, size=(1,), generator=self.config.rng).item() 
                elif self.config.method == 'rsbh':
                    random_int = self.config.bh_mapping[ngram_tokens[0].item()]

                rt_aggr_list[random_int] += rt

                random_int_list.append(random_int)

            for i in range(self.config.gf_segments_num):
                score_lists[ii].append(rt_aggr_list[i].numpy())
            # num of scores vecctor being sumed is (total_len - 1 - start_pos + 1 = total_len - start_pos)
            ntoks_arr.append(total_len - start_pos) 
        return score_lists, np.asarray(ntoks_arr), random_int_list

    def get_decoded_payload(self, scores: List[List[np.ndarray]]) -> List[int]:
        """
        get decoded payload from scores (bsz, gf_segment_nums, num_of_candidate_payloads_in_each_segment)
        :return: List[int], list of decoded payload of each sample
        """
        bsz = len(scores) 
        payloads = []
        # for each sample
        for b_idx in range(bsz):
            max_value_of_segments = []
            # for each segment inside one sample
            for i in range(self.config.gf_segments_num):
                max_value_of_segments.append(np.argmax(scores[b_idx][i], axis=-1).item())

            payload = 0
            try:
                payload_in_segs = self.rs.decode(max_value_of_segments)
            except (ZeroDivisionError, IndexError) as e:
                # directly return non-corrected payload when error
                print(f"{e} in RS decode!")
                payload_in_segs = max_value_of_segments[:self.config.segments_num]

            for i in range(self.config.segments_num):
                payload += int(payload_in_segs[i]) << (i * self.config.segment_bit)

            payloads.append(payload)

        return payloads

    def get_pvalue_segment_based(self, scores: List[List[np.ndarray]], token_num: np.ndarray, eps: float=1e-200):
        """
        :param score: shape is (bsz, gf_segments_num, 2**segment_bit), i.e. COUNT array in paper for each sample in batch
        :return: zscore and pvalue for each sample in batch
        """
        bsz = len(scores)
        zscores = []
        pvalues = []
        for ii in range(bsz):
            max_of_sum = sum([np.max(score_of_seg) for score_of_seg in scores[ii]])
            try:
                zscore = (max_of_sum - 0.5 * token_num[ii]) / (0.5 * sqrt(token_num[ii]))
            except:
                zscore = 0
            pvalue = 0.5 * special.erfc(zscore / np.sqrt(2))
            zscores.append(zscore)
            pvalues.append(max(pvalue, eps))

        return zscores, pvalues

class SegMarkLogitsProcessor(SegMarkUtils, LogitsProcessor):
    """LogitsProcessor class for SegMark algorithm, modifies logits distribution."""
    def __init__(self, config: SegMarkConfig, utils: SegMarkUtils, *args, **kwargs) -> None:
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
        """Call with previous context as input_ids, and scores for next token."""

        _, vocab_size = scores.shape
        scores = scores.clone()
        
        ngram_tokens = input_ids[:, input_ids.shape[1]-self.config.ngram:input_ids.shape[1]]

        for ii in range(ngram_tokens.shape[0]): # batch of texts
            # generate r
            seed = self.utils.get_seed_rng(ngram_tokens[ii])
            self.config.rng.manual_seed(seed)
            r_length = vocab_size
            vocab_permutation = torch.randperm(r_length, generator=self.config.rng)
            greenlist = vocab_permutation[:int(self.config.gamma * r_length)] # gamma * payload_max, index of greenlist token
            bias = torch.zeros(r_length).to(input_ids.device) # payload_max
            bias[greenlist] = self.config.delta

            if self.config.method == 'rs':
                # assign current token to one of the segment
                random_int = torch.randint(low=0, high=self.config.gf_segments_num, size=(1,), generator=self.config.rng).item() 
            elif self.config.method == 'rsbh':
                # assign current token to one segment based on mapping
                try:
                    random_int = self.config.bh_mapping[ngram_tokens[ii][0].cpu().item()]
                except:
                    random_int = self.config.bh_mapping[ngram_tokens[ii][0].cpu().item()]

            bias = bias.roll(-self.config.gf_segments[random_int])

            bias = bias[:vocab_size]  # truncate the bias tensor to vocab_size and add to scores

            scores[ii] += bias[:vocab_size] 
            scores[ii][self.config.eos_id] = -65000

        for b_idx, _ in enumerate(input_ids):
            if self.config.store_spike_ents:
                if self.spike_entropies is None:
                    self.spike_entropies = [[] for _ in range(input_ids.shape[0])]
                self.spike_entropies[b_idx].append(self._compute_spike_entropy(scores[b_idx]))

        return scores

class SegMark(BaseWatermark):
    """Top-level class for SegMark algorithm."""
    def __init__(self, algorithm_config: str | SegMarkConfig, transformers_config: TransformersConfig | None = None, *args, **kwargs) -> None:
        if isinstance(algorithm_config, str):
            self.config = SegMarkConfig(algorithm_config, transformers_config)
        elif isinstance(algorithm_config, SegMarkConfig):
            self.config = algorithm_config
        else:
            raise TypeError("algorithm_config must be either a path string or a SynthIDConfig instance")
        
        self.utils = SegMarkUtils(self.config)
        self.logits_processor = SegMarkLogitsProcessor(self.config, self.utils)
    
    def generate_watermarked_text(self, *args, **kwargs) -> str:
        """Generate watermarked text."""
        generate_with_watermark = partial(
            self.config.generation_model.generate,
            logits_processor=LogitsProcessorList([self.logits_processor]), 
            **self.config.gen_kwargs
        )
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
        )["input_ids"].to(self.config.device)

        s_time = time.time()
        scores, num_tokens, segment_allocation_list = self.utils.get_aggregate_scores(input_ids)
        payloads = self.utils.get_decoded_payload(scores)
        e_time = time.time()

        zscores, pvalues = self.utils.get_pvalue_segment_based(scores, num_tokens)
        
        return zscores[0], payloads[0], e_time - s_time