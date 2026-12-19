import math
import time
import torch
import random
import scipy.stats
import numpy as np

from functools import partial
from itertools import chain, combinations, tee
from math import sqrt, ceil, floor, log2, log
from transformers import LogitsProcessor, LogitsProcessorList

from utils.prf import prf_lookup, seeding_scheme_lookup

from ..base import BaseWatermark, BaseConfig
from ..auto_config import TransformersConfig

class MPACConfig(BaseConfig):
    """Config class for MPAC algorithm, load config file and initialize parameters."""
    def initialize_parameters(self) -> None:
        """Initialize algorithm-specific parameters."""
        self.base = self.config_dict['base']
        self.delta = self.config_dict['delta']
        self.gamma = self.config_dict['gamma']
        self.hash_key = self.config_dict['hash_key']
        self.window_size = self.config_dict['window_size']
        self.message_length = self.config_dict['message_length']
        self._initialize_seeding_scheme(self.config_dict['seeding_scheme'])
        self.store_spike_ents = self.config_dict['store_spike_ents']

        # this is lazy to allow us to co-locate on the watermarked model's device
        self.rng = torch.Generator(device=self.device)

        self.message = None
        self.message_char = None
        self.bit_position = None
        self.converted_message = None
        self.use_position_prf = False
        self.use_fixed_position = False
        self.ignore_repeated_ngrams = False
        self.bit_position_list = []

    def _initialize_seeding_scheme(self, seeding_scheme: str) -> None:
        """Initialize all internal settings of the seeding strategy from a colloquial, "public" name for the scheme."""
        self.prf_type, self.context_width, self.self_salt, self.hash_key = seeding_scheme_lookup(seeding_scheme, self.window_size)

class MPACUtils(MPACConfig):
    """Utility class for MPAC algorithm, contains helper functions."""
    def __init__(self, config: MPACConfig, *args, **kwargs) -> None:
        self.config = config
        self.converted_msg_length = len(self._numberToBase(int("1" * self.config.message_length, 2), self.config.base))

    def _seed_rng(self, input_ids: torch.LongTensor) -> None:
        """Seed RNG from local context. Not batched, because the generators we use (like cuda.random) are not batched."""
        # Need to have enough context for seed generation
        if input_ids.shape[-1] < self.config.context_width:
            raise ValueError(
                f"seeding_scheme requires at least a {self.config.context_width} token prefix to seed the RNG."
            )

        prf_key = prf_lookup[self.config.prf_type](
            input_ids[-self.config.context_width :], salt_key=self.config.hash_key
        )
        if self.config.use_position_prf:
            position_prf_key = prf_lookup["anchored_minhash_prf"](input_ids[-2:], salt_key=self.config.hash_key)
        else:
            position_prf_key = prf_key
        self.prf_key = prf_key

        # seeding for bit position
        random.seed(position_prf_key % (2**64 - 1))
        if self.config.use_fixed_position:
            self.bit_position = list(range(1, self.converted_msg_length + 1))[self.position_increment % self.converted_msg_length]
        else:
            self.bit_position = random.randint(1, self.converted_msg_length)
        self.config.message_char = self.get_current_bit(self.bit_position)
        # enable for long, interesting streams of pseudorandom numbers: print(prf_key)
        self.config.rng.manual_seed(prf_key % (2**64 - 1))  # safeguard against overflow from long

    def _compute_z_score(self, observed_count, T):
        """
        count refers to number of green tokens, T is total number of tokens
        If T <= 0, this means this position was not sampled. Return 0 for this.
        """
        if T <= 0:
            return 0
        expected_count = self.config.gamma
        numer = observed_count - expected_count * T
        denom = sqrt(T * expected_count * (1 - expected_count))
        z = numer / denom
        return z

    def _compute_max_multinomial_p_val(self, observed_count, T):
        """
        Compute the p-value by subtracting the cdf(observed_count -1) of multinomial~(T, 1/base, ... 1/base),
        which is the probability of observing a sample as extreme or more as the observed_count
        The computation follows from Levin, Bruce. "A representation for multinomial cumulative distribution functions."
        The Annals of Statistics (1981): 1123-1126.
        """
        if T <= 0:
            return 1
        poiss = scipy.stats.poisson
        normal = scipy.stats.norm
        k = self.config.base
        s = T
        a = observed_count - 1
        poiss_cdf_X = poiss.cdf(a, T / k)
        normal_approx_W = normal.cdf(0.5 / np.sqrt(T)) - normal.cdf(-0.5 / np.sqrt(T))
        log_max_multi_cdf = math.log(np.sqrt(2 * math.pi * T)) + k * math.log(poiss_cdf_X) + math.log(normal_approx_W)
        max_multi_cdf = math.exp(log_max_multi_cdf)
        p_val = 1 - min(1, max_multi_cdf)
        return p_val

    def _get_green_at_T_booleans(self, input_ids, ngram_to_watermark_lookup) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate binary list of green vs. red per token, a separate list that ignores repeated ngrams, and a list of offsets to
        convert between both representations:
        green_token_mask = green_token_mask_unique[offsets] except for all locations where otherwise a repeat would be counted
        """
        green_token_mask, green_token_mask_unique, offsets = [], [], []
        used_ngrams = {}
        unique_ngram_idx = 0
        ngram_examples = self.ngrams(input_ids.cpu().tolist(), self.config.context_width + 1 - self.config.self_salt)

        for idx, ngram_example in enumerate(ngram_examples):
            green_token_mask.append(ngram_to_watermark_lookup[ngram_example])
            if self.config.ignore_repeated_ngrams:
                if ngram_example in used_ngrams:
                    pass
                else:
                    used_ngrams[ngram_example] = True
                    unique_ngram_idx += 1
                    green_token_mask_unique.append(ngram_to_watermark_lookup[ngram_example])
            else:
                green_token_mask_unique.append(ngram_to_watermark_lookup[ngram_example])
                unique_ngram_idx += 1
            offsets.append(unique_ngram_idx - 1)
        return (torch.tensor(green_token_mask), torch.tensor(green_token_mask_unique), torch.tensor(offsets))

    def get_current_bit(self, bit_position):
        # embedding stage
        if self.config.converted_message:
            return int(self.config.converted_message[bit_position - 1])
        # extraction stage
        else:
            return 0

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

    def _predict_message(self, position_cnt, green_cnt_by_position, p_val_per_pos, num_candidates=16):
        msg_prediction = []
        confidence_per_pos = []
        for pos in range(1, self.converted_msg_length + 1):
            # find the index (digit) with the max counts of colorlist
            p_val = p_val_per_pos[pos-1]
            if position_cnt.get(pos) is None: # no allocated tokens (may happen when T / b is small)
                position_cnt[pos] = -1
                preds = random.sample(list(range(self.base)), 2)
                pred = preds[0]
                next_idx = preds[1]
                confidence_per_pos.append((-p_val, pred, next_idx, pos))

            else:
                green_counts = green_cnt_by_position[pos]
                pred, val = max(enumerate(green_counts), key=lambda x: (x[1], x[0]))
                sorted_idx = np.argsort(green_counts)
                max_idx, next_idx = sorted_idx[-1], sorted_idx[-2]
                confidence_per_pos.append((-p_val, max_idx, next_idx, pos))
            msg_prediction.append(pred)

        random_prediction_list = [msg_prediction]

        num_candidate_position = ceil(log2(num_candidates + 1))
        random.shuffle(confidence_per_pos)
        # confidence_per_pos = sorted(confidence_per_pos, key=lambda x: x[0])
        random_prediction_list = [msg_prediction]
        for idx in range(num_candidates):
            cand_msg = msg_prediction.copy()
            _, max_idx, next_idx, pos = confidence_per_pos[idx]
            cand_msg[pos - 1] = next_idx
            random_prediction_list.append(cand_msg)

        # sort by the least confident positions
        confidence_per_pos = sorted(confidence_per_pos, key=lambda x: x[0])[:num_candidate_position]
        msg_prediction_list = [msg_prediction]
        cnt = 0
        candidate_iter = iter(self.powerset(confidence_per_pos))
        while cnt < num_candidates:
            try:
                candidate = next(candidate_iter)
            except:
                break
            cand_msg = msg_prediction.copy()
            for _, max_idx, next_idx, pos in candidate:
                cand_msg[pos - 1] = next_idx
            msg_prediction_list.append(cand_msg)
            cnt += 1
        return msg_prediction_list, random_prediction_list

    def _get_colorlist_ids(self, input_ids: torch.LongTensor) -> torch.LongTensor:
        """Seed rng based on local context width and use this information to generate ids on the green list."""
        self._seed_rng(input_ids)
        vocab_permutation = torch.randperm(self.config.vocab_size, device=input_ids.device, generator=self.config.rng)
        colorlist = torch.chunk(vocab_permutation, floor(1 / self.config.gamma))
        return colorlist

    # @lru_cache(maxsize=2**32)
    def _get_ngram_score_cached(self, prefix: tuple[int], target: int, cand_msg=None):
        """Expensive re-seeding and sampling is cached."""
        ######################
        # self.converted_message = str(cand_msg) * self.converted_msg_length
        # Handle with care, should ideally reset on __getattribute__ access to self.prf_type, self.context_width, self.self_salt, self.hash_key
        # greenlist_ids = self._get_greenlist_ids(torch.as_tensor(prefix, device=self.device))
        # return True if target in greenlist_ids else False, self.bit_position
        ######################
        colorlist_ids = self._get_colorlist_ids(torch.as_tensor(prefix, device=self.config.device))
        colorlist_flag = []
        for cl in colorlist_ids[:self.config.base]:
            if target in cl:
                colorlist_flag.append(True)
            else:
                colorlist_flag.append(False)

        return colorlist_flag, self.bit_position

    def _score_ngrams_in_passage_sequential(self, input_ids: torch.Tensor):
        position_list = []
        frequencies_table = {}
        ngram_to_position_lookup = {}
        ngram_to_watermark_lookup = {}
        green_cnt_by_position = {i: [0 for _ in range(self.config.base)] for i in range(1, self.converted_msg_length + 1)}
        increment = self.config.context_width - self.config.self_salt
        # loop through tokens to get the sampled positions
        for idx in range(self.config.context_width, len(input_ids) + self.config.self_salt):
            pos = increment % self.converted_msg_length + 1
            ngram = input_ids[idx - self.config.context_width: idx + 1 - self.config.self_salt]
            ngram = tuple(ngram.tolist())
            frequencies_table[ngram] = frequencies_table.get(ngram, 0) + 1
            target = ngram[-1]
            prefix = ngram if self.config.self_salt else ngram[:-1]
            if self.config.use_fixed_position:
                colorlist_flag, _ = self._get_ngram_score_cached(prefix, target)
            else:
                colorlist_flag, pos = self._get_ngram_score_cached(prefix, target)
            for f_idx, flag in enumerate(colorlist_flag):
                if flag:
                    green_cnt_by_position[pos][f_idx] += 1
            ngram_to_watermark_lookup[ngram] = colorlist_flag
            position_list.append(pos)
            ngram_to_position_lookup[ngram] = pos
            increment += 1

        return ngram_to_watermark_lookup, frequencies_table, ngram_to_position_lookup, green_cnt_by_position, position_list

    def powerset(self, iterable):
        "powerset([1,2,3]) --> () (1,) (2,) (3,) (1,2) (1,3) (2,3) (1,2,3)"
        s = list(iterable)
        return chain.from_iterable(combinations(s, r) for r in range(1, len(s)+1))

    def ngrams(self, sequence, n, pad_left=False, pad_right=False, pad_symbol=None):
        sequence = iter(sequence)
        if pad_left:
            sequence = chain((pad_symbol,) * (n - 1), sequence)
        if pad_right:
            sequence = chain(sequence, (pad_symbol,) * (n - 1))
        iterables = tee(sequence, n)

        for i, sub_iterable in enumerate(iterables):  # For each window,
            for _ in range(i):  # iterate through every order of ngrams
                next(sub_iterable, None)  # generate the ngrams within the window.
        return zip(*iterables)  # Unpack and flattens the iterables.

class MPACLogitsProcessor(MPACUtils, LogitsProcessor):
    """LogitsProcessor class for MPAC algorithm, modifies logits distribution."""
    def __init__(self, config: MPACConfig, utils: MPACUtils, *args, **kwargs) -> None:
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
    
    def _get_greenlist_ids(self, input_ids: torch.LongTensor) -> torch.LongTensor:
        """Seed rng based on local context width and use this information to generate ids on the green list."""
        self.utils._seed_rng(input_ids)
        greenlist_size = int(self.config.vocab_size * self.config.gamma)
        vocab_permutation = torch.randperm(self.config.vocab_size, device=input_ids.device, generator=self.config.rng)
        candidate_greenlist = torch.chunk(vocab_permutation, floor(1 / self.config.gamma))
        return candidate_greenlist[self.config.message_char]

    def _score_rejection_sampling(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor, tail_rule="fixed_compute"
    ) -> list[int]:
        """Generate greenlist based on current candidate next token. Reject and move on if necessary. Method not batched.
        This is only a partial version of Alg.3 "Robust Private Watermarking", as it always assumes greedy sampling. It will still (kinda)
        work for all types of sampling, but less effectively.
        To work efficiently, this function can switch between a number of rules for handling the distribution tail.
        These are not exposed by default.
        """
        sorted_scores, greedy_predictions = scores.sort(dim=-1, descending=True)

        final_greenlist = []
        for idx, prediction_candidate in enumerate(greedy_predictions):
            greenlist_ids = self._get_greenlist_ids(
                torch.cat([input_ids, prediction_candidate[None]], dim=0)
            )  # add candidate to prefix
            if prediction_candidate in greenlist_ids:  # test for consistency
                final_greenlist.append(prediction_candidate)

            # What follows below are optional early-stopping rules for efficiency
            if tail_rule == "fixed_score":
                if sorted_scores[0] - sorted_scores[idx + 1] > self.delta:
                    break
            elif tail_rule == "fixed_list_length":
                if len(final_greenlist) == 10:
                    break
            elif tail_rule == "fixed_compute":
                if idx == 40:
                    break
            else:
                pass  # do not break early
        return torch.as_tensor(final_greenlist, device=input_ids.device)

    def _bias_greenlist_logits(self, scores: torch.Tensor, colorlist_mask: torch.Tensor, greenlist_bias: float, denylist_flag=False) -> torch.Tensor:
        if denylist_flag:
            scores[colorlist_mask] = 0
        else:
            scores[colorlist_mask] = scores[colorlist_mask] + greenlist_bias
        return scores

    def _calc_greenlist_mask(self, scores: torch.FloatTensor, greenlist_token_ids) -> torch.BoolTensor:
        # Cannot lose loop, greenlists might have different lengths
        green_tokens_mask = torch.zeros_like(scores, dtype=torch.bool)
        for b_idx, greenlist in enumerate(greenlist_token_ids):
            if len(greenlist) > 0:
                green_tokens_mask[b_idx][greenlist] = True
        return green_tokens_mask

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """Call with previous context as input_ids, and scores for next token."""

        #TODO: batchify ecc with feedback
        list_of_greenlist_ids = [None for _ in input_ids]  # Greenlists could differ in length
        list_of_blacklist_ids = [[] for _ in input_ids]

        for b_idx, input_seq in enumerate(input_ids):
            if self.config.self_salt:
                greenlist_ids = self._score_rejection_sampling(input_seq, scores[b_idx])
            else:
                greenlist_ids = self._get_greenlist_ids(input_seq)
            list_of_greenlist_ids[b_idx] = greenlist_ids
            if self.config.use_fixed_position:
                self.position_increment += 1
            self.config.bit_position_list.append(self.config.bit_position)

            if self.config.store_spike_ents:
                if self.spike_entropies is None:
                    self.spike_entropies = [[] for _ in range(input_ids.shape[0])]
                self.spike_entropies[b_idx].append(self._compute_spike_entropy(scores[b_idx]))

        green_tokens_mask = self._calc_greenlist_mask(scores=scores, greenlist_token_ids=list_of_greenlist_ids)
        scores = self._bias_greenlist_logits(scores=scores, colorlist_mask=green_tokens_mask, greenlist_bias=self.config.delta)

        return scores

class MPAC(BaseWatermark):
    """Top-level class for MPAC algorithm."""
    def __init__(self, algorithm_config: str | MPACConfig, transformers_config: TransformersConfig | None = None, *args, **kwargs) -> None:
        if isinstance(algorithm_config, str):
            self.config = MPACConfig(algorithm_config, transformers_config)
        elif isinstance(algorithm_config, MPACConfig):
            self.config = algorithm_config
        else:
            raise TypeError("algorithm_config must be either a path string or a SynthIDConfig instance")
        
        self.utils = MPACUtils(self.config)
        self.logits_processor = MPACLogitsProcessor(self.config, self.utils)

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
        )["input_ids"][0].to(self.config.device)

        s_time = time.time()
        ngram_to_watermark_lookup, frequencies_table, ngram_to_position_lookup, green_cnt_by_position, position_list = self.utils._score_ngrams_in_passage_sequential(input_ids)

        # count positions for all tokens
        position_cnt = {}
        for k, v in ngram_to_position_lookup.items():
            freq = frequencies_table[k]
            position_cnt[v] = position_cnt.get(v, 0) + freq

        # compute confidence per position
        p_val_per_position = []
        for p in range(1, self.utils.converted_msg_length + 1):
            all_green_cnt = np.array(green_cnt_by_position[p])
            green_cnt = max(all_green_cnt)
            if position_cnt.get(p) is None:
                position_cnt[p] = 0
            T = position_cnt.get(p)
            # binom_pval = self._compute_binom_p_val(green_cnt, T)
            multi_pval = self.utils._compute_max_multinomial_p_val(green_cnt, T)
            p_val_per_position.append(multi_pval)

        # predict message
        list_decoded_msg, ran_list_decoded_msg = self.utils._predict_message(position_cnt, green_cnt_by_position, p_val_per_position, len(p_val_per_position))
        best_prediction = list_decoded_msg[0]

        # use the predicted message to select ngram_to_watermark_lookup
        for ngram, green_token in ngram_to_watermark_lookup.items():
            pos = ngram_to_position_lookup[ngram]
            msg = best_prediction[pos - 1]
            ngram_to_watermark_lookup[ngram] = ngram_to_watermark_lookup[ngram][msg]

        pred_message = "".join([str(x) for x in best_prediction])
        e_time = time.time()

        # green_token_mask, green_unique, offsets = self.utils._get_green_at_T_booleans(input_ids, ngram_to_watermark_lookup)

        # Count up scores over all ngrams
        if self.config.ignore_repeated_ngrams:
            # Method that only counts a green/red hit once per unique ngram.
            # New num total tokens scored (T) becomes the number unique ngrams.
            # We iterate over all unique token ngrams in the input, computing the greenlist
            # induced by the context in each, and then checking whether the last
            # token falls in that greenlist.
            # compute it again in case
            position_cnt = {}
            for k, v in ngram_to_position_lookup.items():
                position_cnt[v] = position_cnt.get(v, 0) + 1
            num_tokens_scored = len(frequencies_table.keys())
            green_token_count = sum(ngram_to_watermark_lookup.values())
        else:
            num_tokens_scored = sum(frequencies_table.values())
            # assert num_tokens_scored == len(input_ids) - self.config.context_width + self.config.self_salt, "Error for num_tokens_scored"
            green_token_count = sum(freq * outcome for freq, outcome in zip(frequencies_table.values(), ngram_to_watermark_lookup.values()))

        z_score = self.utils._compute_z_score(green_token_count, num_tokens_scored)

        return z_score, pred_message, e_time - s_time