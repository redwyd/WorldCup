import math
import torch
import warnings
import numpy as np

from typing import List, Dict, Union
from sklearn.metrics import roc_auc_score, roc_curve

from transformers import logging
logging.set_verbosity_error()

class BaseTextQualityAnalyzer:
    """Base class for text quality analyzer."""

    def __init__(self) -> None:
        pass

    def analyze(self, text: str):
        pass
    
class PPLCalculator(BaseTextQualityAnalyzer):
    """Perplexity calculator for text quality analysis."""

    def __init__(self, model, tokenizer, device='cuda') -> None:
        """
            Initialize the perplexity calculator.

            Parameters:
                model: The language model for perplexity calculation.
                tokenizer: The tokenizer for the language model.
                device (str): The device to use for the calculation.
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    def analyze(self, text: str):
        """Calculate the perplexity of the given text."""
        criterion = torch.nn.CrossEntropyLoss()
        encoded_text = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(self.device)
        logits = self.model(torch.unsqueeze(encoded_text, 0), return_dict=True).logits[0]
        loss = criterion(logits[:-1], encoded_text[1:])
        ppl = torch.exp(loss)
        return ppl.item()


class LogDiversityAnalyzer(BaseTextQualityAnalyzer):
    """Log diversity analyzer for text quality analysis."""
    
    def __init__(self) -> None:
        super().__init__()

    def _eval_text(self, text: str, ngram: int):
        """Evaluate text to compute the number of unique and total n-grams."""
        tokens = text.split()
        ngram_set = set()
        total_ngrams = 0

        for i in range(len(tokens) - ngram + 1):
            ngram_set.add(" ".join(tokens[i:i + ngram]))
            total_ngrams += 1

        return len(ngram_set), total_ngrams

    def _eval_one_instance(self, text: str, ngram_list: list):
        """Evaluate a single text instance for multiple n-gram lengths."""
        results = {}
        for n in ngram_list:
            unique, total = self._eval_text(text, n)
            results[n] = {"unique": unique, "total": total}
        unique_tokens = set(text.split())
        return results, unique_tokens

    def analyze(self, text: str):
        """Analyze text to compute log diversity based on n-gram uniqueness."""
        ngram_list = [2, 3, 4]
        prediction_results = {n: {"unique": 0, "total": 0} for n in ngram_list}
        unique_token_set = set()

        stripped_text = text.strip()
        ngram_results, unique_tokens = self._eval_one_instance(stripped_text, ngram_list)

        unique_token_set.update(unique_tokens)

        for n in ngram_list:
            prediction_results[n]["unique"] += ngram_results[n]["unique"]
            prediction_results[n]["total"] += ngram_results[n]["total"]

        # Compute diversity scores for each n-gram length
        diversity_scores = [
            1 - (prediction_results[n]["unique"] / prediction_results[n]["total"])
            for n in ngram_list
        ]

        # Overall diversity is the product of individual n-gram diversities
        overall_diversity = (1 - diversity_scores[0] / 100) * (1 - diversity_scores[1] / 100) * (1 - diversity_scores[2] / 100)
        log_diversity = -math.log(max(1 - overall_diversity, math.exp(-20)))

        return log_diversity

class DetectionResult:
    """Detection result."""

    def __init__(self, gold_label: bool, detect_result: Union[bool, float]) -> None:
        """
            Initialize the detection result.

            Parameters:
                gold_label (bool): The expected watermark presence.
                detect_result (Union[bool, float]): The detection result.
        """
        self.gold_label = gold_label
        self.detect_result = detect_result

class FundamentalSuccessRateCalculator(object):
    """
        Calculator for fundamental success rates of watermark detection.

        This class specifically handles the calculation of success rates for scenarios involving
        watermark detection after fixed thresholding. It provides metrics based on comparisons
        between expected watermarked results and actual detection outputs.

        Use this class when you need to evaluate the effectiveness of watermark detection algorithms
        under fixed thresholding conditions.
    """

    def __init__(self, labels: List[str] = ['TPR', 'TNR', 'FPR', 'FNR', 'P', 'R', 'F1', 'ACC']) -> None:
        """
            Initialize the fundamental success rate calculator.

            Parameters:
                labels (List[str]): The list of metric labels to include in the output.
        """
        self.labels = labels
    
    def _compute_metrics(self, inputs: List[DetectionResult]) -> Dict[str, float]:
        """Compute metrics based on the provided inputs."""
        TP = sum(1 for d in inputs if d.detect_result and d.gold_label)
        TN = sum(1 for d in inputs if not d.detect_result and not d.gold_label)
        FP = sum(1 for d in inputs if d.detect_result and not d.gold_label)
        FN = sum(1 for d in inputs if not d.detect_result and d.gold_label)

        TPR = TP / (TP + FN) if TP + FN else 0.0
        FPR = FP / (FP + TN) if FP + TN else 0.0
        TNR = TN / (TN + FP) if TN + FP else 0.0
        FNR = FN / (FN + TP) if FN + TP else 0.0
        P = TP / (TP + FP) if TP + FP else 0.0
        R = TP / (TP + FN) if TP + FN else 0.0
        F1 = 2 * (P * R) / (P + R) if P + R else 0.0
        ACC = (TP + TN) / (len(inputs)) if inputs else 0.0

        return {
            'TPR': TPR, 'TNR': TNR, 'FPR': FPR, 'FNR': FNR,
            'P': P, 'R': R, 'F1': F1, 'ACC': ACC
        }

    def calculate(self, watermarked_result: List[bool], non_watermarked_result: List[bool]) -> Dict[str, float]:
        """calculate success rates of watermark detection based on provided results."""
        inputs = [DetectionResult(True, x) for x in watermarked_result] + [DetectionResult(False, x) for x in non_watermarked_result]
        metrics = self._compute_metrics(inputs)
        return {label: metrics[label] for label in self.labels if label in metrics}
    
class DynamicThresholdSuccessRateCalculator(object):
    def __init__(self, 
                 labels: List[str] = ['TPR', 'TNR', 'FPR', 'FNR', 'P', 'R', 'F1', 'ACC'], 
                 rule='best', 
                 target_fpr=None,
                 reverse=False) -> None:
        """
            Initialize the dynamic threshold success rate calculator.

            Parameters:
                labels (List[str]): The list of metric labels to include in the output.
                rule (str): The rule for determining the threshold. Choose from 'best' or 'target_fpr'.
                target_fpr (float): The target false positive rate to achieve.
                reverse (bool): Whether to reverse the sorting order of the detection results.
                                True: higher values are considered positive.
                                False: lower values are considered positive.
        """
        self.labels = labels
        self.rule = rule
        self.target_fpr = target_fpr
        self.reverse = reverse

    def _find_best_threshold(self, inputs: List[DetectionResult]) -> float:
        """Find the best threshold that maximizes F1."""
        best_threshold = 0
        best_metrics = None
        for i in range(len(inputs) - 1):
            threshold = (inputs[i].detect_result + inputs[i + 1].detect_result) / 2
            metrics = self._compute_metrics(inputs, threshold)
            if best_metrics is None or metrics['F1'] > best_metrics['F1']:
                best_threshold = threshold
                best_metrics = metrics
        return best_threshold

    def _find_threshold_by_fpr(self, inputs: List[DetectionResult]) -> float:
        """Find the threshold that achieves the target FPR."""
        threshold = 0
        for i in range(len(inputs) - 1):
            threshold = (inputs[i].detect_result + inputs[i + 1].detect_result) / 2
            metrics = self._compute_metrics(inputs, threshold)
            if metrics['FPR'] <= self.target_fpr:
                break
        return threshold

    def _find_threshold(self, inputs: List[DetectionResult]) -> float:
        """Find the threshold based on the specified rule."""
        sorted_inputs = sorted(inputs, key=lambda x: x.detect_result, reverse=self.reverse)
        
        # If the rule is to find the best threshold by maximizing accuracy
        if self.rule == 'best':
            return self._find_best_threshold(sorted_inputs)
        else:
            # If the rule is to find the threshold that achieves the target FPR
            return self._find_threshold_by_fpr(sorted_inputs)

    def _compute_fpr_tpr_auroc(self, inputs: List[DetectionResult]):
        # Calculate the AUROC
        labels = np.array([])
        scores = np.array([])
        if not self.reverse:
            for x in inputs:
                labels = np.append(labels, x.gold_label)
                scores = np.append(scores, x.detect_result)
        else:
            for x in inputs:
                labels = np.append(labels, 1 - x.gold_label)
                scores = np.append(scores, x.detect_result)
        scores[np.isnan(scores)] = 0
        auroc = roc_auc_score(labels, scores)
        fprs, tprs, thresholds = roc_curve(labels, scores)
        return fprs, tprs, float(auroc), thresholds
    
    def _compute_metrics(self, inputs: List[DetectionResult], threshold: float) -> Dict[str, float]:
        """Compute metrics based on the provided inputs and threshold."""
        if not self.reverse:
            TP = sum(1 for x in inputs if x.detect_result >= threshold and x.gold_label)
            FP = sum(1 for x in inputs if x.detect_result >= threshold and not x.gold_label)
            TN = sum(1 for x in inputs if x.detect_result < threshold and not x.gold_label)
            FN = sum(1 for x in inputs if x.detect_result < threshold and x.gold_label)
        else:
            TP = sum(1 for x in inputs if x.detect_result <= threshold and x.gold_label)
            FP = sum(1 for x in inputs if x.detect_result <= threshold and not x.gold_label)
            TN = sum(1 for x in inputs if x.detect_result > threshold and not x.gold_label)
            FN = sum(1 for x in inputs if x.detect_result > threshold and x.gold_label)

        FPRs, TPRs, AUROC, _ = self._compute_fpr_tpr_auroc(inputs)

        metrics = {
            'TPR': TP / (TP + FN) if TP + FN else 0,
            'FPR': FP / (FP + TN) if FP + TN else 0,
            'TNR': TN / (TN + FP) if TN + FP else 0,
            'FNR': FN / (FN + TP) if FN + TP else 0,
            'P': TP / (TP + FP) if TP + FP else 0,
            'R': TP / (TP + FN) if TP + FN else 0,
            'F1': 2 * TP / (2 * TP + FP + FN) if 2 * TP + FP + FN else 0,
            'ACC': (TP + TN) / (len(inputs)) if inputs else 0,
            'AUROC': AUROC,
            'FPRs': FPRs.tolist(),
            'TPRs': TPRs.tolist(),
        }
        return metrics
    
    def calculate(self, watermarked_result: List[float], non_watermarked_result: List[float]) -> Dict[str, float]:
        inputs = [DetectionResult(True, x) for x in watermarked_result] + [DetectionResult(False, x) for x in non_watermarked_result]
        threshold = self._find_threshold(inputs)
        metrics = self._compute_metrics(inputs, threshold)
        return {label: metrics[label] for label in self.labels if label in metrics}

class DownstreamTaskMetrics(object):
    def __init__(self, metric):
        self.metric = metric
        if self.metric == 'bertscore':
            from bert_score import BERTScorer
            self.scorer = BERTScorer(model_type="roberta-large", rescale_with_baseline=True, lang='en')
        elif self.metric == 'rouge':
            from rouge_score import rouge_scorer
            self.scorer = rouge_scorer.RougeScorer(['rouge1'], use_stemmer=True)

    def compute(self, text, reference=None, prompt=None):
        """Compute different downstream task performance using different metrics"""
        if self.metric == 'bertscore':
            P, R, F1 = self.scorer.score(text, reference)
            return float(F1)
        elif self.metric == 'rouge':
            score = self.scorer.score(text, reference)['rouge1'][-1]
            return score
        elif self.metric == 'codesim':
            from fuzzywuzzy import fuzz
            score = fuzz.ratio(text, reference) / 100
            return score
        elif self.metric == 'acc':
            digits = ''
            for ch in reversed(text):
                if ch.isdigit():
                    digits = ch + digits
                elif digits:
                    break
            return digits
        elif self.metric == 'bleu':
            from nltk import word_tokenize 
            from nltk.translate.bleu_score import sentence_bleu
            reference = word_tokenize(reference)
            text = word_tokenize(text)
            score = sentence_bleu([reference], text)
            return score
        elif self.metric == 'gpt4':
            from utils.utils import OpenAIAPI
            # system_prompt = """You are a strict text-quality evaluator.
            # Evaluate the text across:
            # - Fluency (Naturalness, grammar, smoothness of expression.)
            # - Coherence (Logical flow and structural clarity.)
            # - Informativeness (Substance, meaningful content, avoidance of emptiness.)
            # - Accuracy (Factual or conceptual correctness.)
            # - Style & readability (Clarity, appropriateness of tone and wording.)
            # - Relevance (How well the text fits the given task or prompt.)
            # Use these criteria internally. Do NOT output analysis or reasoning.
            # Output ONLY one integer final score (0–100)."""
            system_prompt = "You are an evaluator. Your task is to compare a candidate text against a reference text (which serves as the ground truth) and produce a single final quality score.\nEvaluation Criteria:\n1. Fluency (Naturalness): How natural, grammatical, and readable the candidate text is.\n2. Adequacy: How well the candidate preserves the meaning of the reference.\n3. Coherence: How logically consistent and well-structured the candidate text is.\n4. Relevance: How well the content matches the intent and key information of the reference.\n5. Style Consistency: How closely the candidate matches the tone and style of the reference.\nScoring:\n- For each criterion, assign a score from 1 to 10.\n- Compute the final score as the average of all criterion scores.\n- Output ONLY the final numerical score (e.g., 3.8). Do not explain, justify, or output intermediate scores."
            openai_util = OpenAIAPI(model='gpt-4o', temperature=1.0, system_content=system_prompt)
            score = openai_util.get_result(f"Reference Text: {prompt + reference}\nCandidate Text: {prompt + text}\nScore: ")
            return float(score)
        elif self.metric == 'mauve':
            import mauve
            out = mauve.compute_mauve(p_text=text, q_text=reference, verbose=False)
            return out.mauve
        elif self.metric == 'diversity':
            log_diversity_analyzer = LogDiversityAnalyzer()
            score = log_diversity_analyzer.analyze(text)
            return score