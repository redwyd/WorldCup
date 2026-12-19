import os
import json
import time
import torch
import argparse
import numpy as np
import math
import sentence_transformers

from tqdm import tqdm
from functools import partial
from collections import defaultdict
from utils.utils import bitacc
from utils.generation import (
    generate,     
    load_model,
    load_hf_dataset, 
    tokenize_for_generation,
    check_input_lengths,
    check_output_lengths,
    decode_message_with_ecc
)
from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorWithPadding, BertTokenizer, BertForMaskedLM, T5Tokenizer, T5ForConditionalGeneration
from sentence_transformers import SentenceTransformer
from utils.transformers_config import TransformersConfig
from utils.metrics import PPLCalculator, DynamicThresholdSuccessRateCalculator, FundamentalSuccessRateCalculator, DownstreamTaskMetrics
from utils.attack import WordDeletion, SynonymSubstitution, ContextAwareSynonymSubstitution, GPTParaphraser, BackTranslation, DipperParaphraser, CopyPaste
from watermark.auto_watermark import AutoWatermark

class Watermarking(object):
    def __init__(self, args):
        self.args = args

        # self.tokenizer = AutoTokenizer.from_pretrained(args.target_model_path, trust_remote_code=True)
        # self.model = AutoModelForCausalLM.from_pretrained(args.target_model_path, trust_remote_code=True, dtype=torch.bfloat16).to(self.device).eval()
        # self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.tokenizer, self.device = load_model(args)

        # with open('./config/MAX.json', 'r') as f1, open('./config/MIN.json', 'r') as f2:
        #     max_config_dict = json.load(f1)
        #     min_config_dict = json.load(f2)

        # self.max_new_tokens = max_config_dict[args.dataset_name]
        # self.min_new_tokens = min_config_dict[args.dataset_name]

        self.max_new_tokens = args.max_new_tokens
        self.min_new_tokens = args.min_new_tokens

        if 'llama3' in self.args.target_model_name.lower():
            vocab_size = 128256
        elif 'qwen3' in self.args.target_model_name.lower():
            vocab_size = 151936
        else:
            vocab_size = self.tokenizer.vocab_size

        self.transformers_config = TransformersConfig(
            model=self.model,
            tokenizer=self.tokenizer,
            target_model_name=self.args.target_model_name,
            device=self.device,
            # vocab_size=128256 if 'llama3' in self.args.target_model_name.lower() else self.tokenizer.vocab_size,
            vocab_size=vocab_size,
            max_new_tokens=self.max_new_tokens,
            do_sample=True,
            top_k=50,
            top_p=0.95,
            temperature=1.0,
            no_repeat_ngram_size=self.args.no_repeat_ngram_size,
            pad_token_id=self.tokenizer.eos_token_id,
        )

        self.watermark = AutoWatermark.load(
            algorithm_name=f'{self.args.watermark_algorithm}',
            algorithm_config=f'config/{self.args.watermark_algorithm}.json',
            transformers_config=self.transformers_config,
            base=self.args.base,
            seed=self.args.seed,
            keys_num=self.args.keys_num,
            message_length=self.args.message_length,
            store_spike_ents=True,
            target_model_name=self.args.target_model_name,
        )

        self.data_collator = DataCollatorWithPadding(tokenizer=self.tokenizer, padding=True, pad_to_multiple_of=8)
        self.generate_with_watermark, self.watermark_processor = self.watermark.generate_watermarked_text()
        self.generate_without_watermark = self.watermark.generate_unwatermarked_text()

        self.tokenize_prompts = partial(tokenize_for_generation, tokenizer=self.tokenizer, args=args)

        self.input_check = partial(check_input_lengths, min_prompt_len=0)

        # if 'WorldCup' in self.args.watermark_algorithm:
        #     self.output_check = partial(check_output_lengths, min_output_len=self.min_new_tokens)
        # else:
        #     self.output_check = partial(check_output_lengths, min_output_len=10)       

        self.output_check = partial(check_output_lengths, min_output_len=self.min_new_tokens)

        print(f"\033[34m{args}\033[0m")

    def generate_watermark(self):
        dataset = load_hf_dataset(self.model, self.args)
        dataset_w_prompts = dataset.map(self.tokenize_prompts, batched=False)
        dataset_input_len_filtered = dataset_w_prompts.filter(self.input_check, batched=False)
        columns_to_remove = ["input_ids"]

        generation_partial = partial(
            generate,
            data_collator=self.data_collator,
            generate_without_watermark=self.generate_without_watermark,
            generate_with_watermark=self.generate_with_watermark,
            watermark_processor=self.watermark_processor,
            tokenizer=self.tokenizer,
            device=self.device,
            args=self.args,
        )

        dataset_w_generations = dataset_input_len_filtered.map(
            generation_partial,
            batched=True,
            batch_size=self.args.batch_size,
            remove_columns=columns_to_remove,
        )
 
        processed_examples = []
        ds_iterator = iter(dataset_w_generations)
        i = 0
        total_steps = 0
        pbar = tqdm(total=self.args.dataset_size)
        
        with open(self.args.output_json_filename, 'w') as f:

            while i < self.args.dataset_size:
                try:
                    ex = next(ds_iterator)
                    total_steps += 1
                except StopIteration:
                    break

                if self.output_check(ex):
                    i += 1
                    pbar.update(1)
                    processed_examples.append(ex)

                    f.write(json.dumps(ex, ensure_ascii=False) + '\n')

        pbar.close()
        print(f"\033[32mGeneration Finished!\033[0m")

    def detect_watermark(self):
        metric_list = self.args.metrics.split(",")

        one_evaluation = []
        all_evaluation = defaultdict(float)
        if 'z_score' in metric_list:
            """Compute watermark z-score, f1-score, bit accuracy"""
            results = []
            w_z_score_list = []
            u_z_score_list = []
            w_prediction_list = []
            message_list = []
            bit_acc_list = []
            message_extracted_rate_list = []
            wm_time_list = []
            no_wm_time_list = []
            decoding_time_list = []
            encode_decode_time_list = []
            entropy_list = []
            w_len_list = []
            u_len_list = []
            with open(self.args.output_json_filename, 'r') as f:
                lines = f.readlines()
                for line in tqdm(lines):
                    line = json.loads(line)

                    natural_text = line['natural_text']
                    watermarked_text = line['w_wm_output']
                    unwatermarked_text = line['no_wm_output']
                    self.watermark.config.message = line['message']
                    wm_time = line['wm_encoding_time']
                    no_wm_time = line['non_wm_encoding_time']
                    original_message = line.get('original_message', line['message'])

                    # s_time = time.time()
                    # message_length 已经是编码后的总长度，不需要修改
                    w_z_score, w_prediction_encoded, decoding_time = self.watermark.detect_watermark(watermarked_text)
                    
                    # decoding_time = time.time() - s_time
                    
                    if self.args.use_ecc:
                        # self.args.message_length 是编码后的总长度
                        # 计算海明码参数：根据编码后的总长度计算校验位数和原始消息长度
                        m = 0
                        while 2 ** m < self.args.message_length + 1:
                            m += 1
                        info_bits = self.args.message_length - m  # 原始消息长度 = 总长度 - 校验位数
                        encoded_length = self.args.message_length  # 编码后的总长度
                        ecc_params = {'info_bits': info_bits, 'parity_bits': m, 'encoded_length': encoded_length}
                        
                        # 确保检测到的消息长度正确
                        if len(w_prediction_encoded) < encoded_length:
                            w_prediction_encoded = w_prediction_encoded + '0' * (encoded_length - len(w_prediction_encoded))
                        elif len(w_prediction_encoded) > encoded_length:
                            w_prediction_encoded = w_prediction_encoded[:encoded_length]
                        
                        w_prediction = decode_message_with_ecc(
                            w_prediction_encoded, 
                            self.args.message_length,  # 编码后的总长度
                            ecc_params=ecc_params
                        )
                    else:
                        w_prediction = w_prediction_encoded

                    if self.args.unwatermarked_text_source == 'generated':
                        u_z_score, _, _ = self.watermark.detect_watermark(unwatermarked_text)
                    elif self.args.unwatermarked_text_source == 'natural':
                        u_z_score, _, _ = self.watermark.detect_watermark(natural_text)

                    w_z_score_list.append(w_z_score)
                    u_z_score_list.append(u_z_score)
                    w_prediction_list.append(w_prediction)
                    message_list.append(original_message)
                    wm_time_list.append(wm_time)
                    no_wm_time_list.append(no_wm_time)
                    decoding_time_list.append(decoding_time)
                    encode_decode_time_list.append(decoding_time + wm_time)
                    # entropy_list.append(np.mean(line['spike_entropies']))
                    w_len_list.append(line['w_wm_output_length'])
                    u_len_list.append(line['no_wm_output_length'])

                    if self.args.watermark_algorithm != 'SegMark':
                        # if len(w_prediction) != len(original_message):
                        #     continue
                        bit_acc = sum(1 for b1, b2 in zip(w_prediction, original_message) if b1 == b2) / len(original_message)
                    else:
                        bit_acc = bitacc(w_prediction, original_message, self.args.message_length) / self.args.message_length

                    is_message_extracted = (bit_acc == 1.0)
                    bit_acc_list.append(bit_acc)
                    message_extracted_rate_list.append(is_message_extracted)

                    line['w_z_score'] = w_z_score
                    line['u_z_score'] = u_z_score 
                    line['bit_acc'] = bit_acc
                    line['pred_message'] = w_prediction
                    line['pred_message_encoded'] = w_prediction_encoded
                    line['decoding_time'] = decoding_time
                    line['encoding_decoding_time'] = decoding_time + wm_time
                    # line['spike_entropies'] = np.mean(line['spike_entropies'])
                    line['message_extracted_rate'] = is_message_extracted

                    one_evaluation.append(line)

            calculator = DynamicThresholdSuccessRateCalculator(
                labels=['TPR', 'TNR', 'FPR', 'FNR', 'P', 'R', 'F1', 'ACC', 'AUROC'],
                rule='best',
                # target_fpr=1e-4,
                reverse=False
            )
            # calculator = FundamentalSuccessRateCalculator(
            #     labels=['TPR', 'TNR', 'FPR', 'FNR', 'P', 'R', 'F1', 'ACC'],
            # )

            watermark_score = calculator.calculate(w_z_score_list, u_z_score_list)

            all_evaluation['watermark score'] = watermark_score
            all_evaluation['bit accuaracy'] = np.mean(bit_acc_list)
            all_evaluation['spike_entropy'] = np.mean(entropy_list)
            all_evaluation['watermark time'] = np.mean(wm_time_list)
            all_evaluation['unwatermark time'] = np.mean(no_wm_time_list)
            all_evaluation['decoding time'] = np.mean(decoding_time_list)
            all_evaluation['total time'] = np.mean(encode_decode_time_list)
            all_evaluation['w_wm_avg_length'] = np.mean(w_len_list)
            all_evaluation['u_wm_avg_length'] = np.mean(u_len_list)
            all_evaluation['message extracted rate'] = np.mean(message_extracted_rate_list)

        torch.cuda.empty_cache()

        if 'ppl' in metric_list:
            """Compute text perplexity (PPL)"""
            print("Computing perplexity...")

            ppl_model = AutoModelForCausalLM.from_pretrained(self.args.eval_model_path, trust_remote_code=True, dtype=torch.bfloat16).to(self.device).eval()
            ppl_tokenizer = AutoTokenizer.from_pretrained(self.args.eval_model_path, trust_remote_code=True, dtype=torch.bfloat16)

            ppl_calculator = PPLCalculator(
                model = ppl_model,
                tokenizer = ppl_tokenizer,
                device = self.device
            )

            natural_text_ppl_list = []
            watermarked_text_ppl_list = []
            unwatermarked_text_ppl_list = []

            with open(self.args.output_json_filename, 'r') as f:
                lines = f.readlines()
                for idx, line in enumerate(tqdm(lines)):
                    line = json.loads(line)

                    natural_text = line['natural_text']
                    watermarked_text = line['w_wm_output']
                    unwatermarked_text = line['no_wm_output']

                    natural_text_ppl = ppl_calculator.analyze(natural_text)

                    try:
                        unwatermarked_text_ppl = ppl_calculator.analyze(unwatermarked_text)
                        watermarked_text_ppl = ppl_calculator.analyze(watermarked_text)
                    except:
                        unwatermarked_text_ppl = np.median(unwatermarked_text_ppl_list) if np.isnan(unwatermarked_text_ppl) else unwatermarked_text_ppl
                        watermarked_text_ppl = np.median(watermarked_text_ppl_list) if np.isnan(watermarked_text_ppl) else watermarked_text_ppl

                    one_evaluation[idx]['natural_text_ppl'] = natural_text_ppl
                    one_evaluation[idx]['watermarked_text_ppl'] = watermarked_text_ppl
                    one_evaluation[idx]['unwatermarked_text_ppl'] = unwatermarked_text_ppl

                    natural_text_ppl_list.append(natural_text_ppl)
                    watermarked_text_ppl_list.append(watermarked_text_ppl)
                    unwatermarked_text_ppl_list.append(unwatermarked_text_ppl)

            median_natural_text_ppl = np.median(natural_text_ppl_list)
            median_watermarked_text_ppl = np.median(watermarked_text_ppl_list)
            median_unwatermarked_text_ppl = np.median(unwatermarked_text_ppl_list)

            all_evaluation['natural ppl'] = median_natural_text_ppl
            all_evaluation['watermarked ppl'] = median_watermarked_text_ppl
            all_evaluation['unwatermarked ppl'] = median_unwatermarked_text_ppl

        if 'bleu' in metric_list:
            print("Computing bleuscore...")
            downstream_task_metric = DownstreamTaskMetrics('bleu') 

            w_bleu_score_list = []
            u_bleu_score_list = []
            with open(self.args.output_json_filename, 'r') as f:
                lines = f.readlines()
                for idx, line in enumerate(tqdm(lines)):
                    line = json.loads(line)

                    w_bleu_score = downstream_task_metric.compute(line['w_wm_output'], reference=line['natural_text'])
                    u_bleu_score = downstream_task_metric.compute(line['no_wm_output'], reference=line['natural_text'])

                    w_bleu_score_list.append(w_bleu_score)
                    u_bleu_score_list.append(u_bleu_score)

                    one_evaluation[idx]['w_bleu_score'] = w_bleu_score
                    one_evaluation[idx]['u_bleu_score'] = u_bleu_score

            all_evaluation['watermarked bleu score'] = np.mean(w_bleu_score_list)
            all_evaluation['unwatermarked bleu score'] = np.mean(u_bleu_score_list)

        if 'rouge' in metric_list:
            print("Computing rougescore...")
            downstream_task_metric = DownstreamTaskMetrics('rouge') 

            w_rouge_score_list = []
            u_rouge_score_list = []
            with open(self.args.output_json_filename, 'r') as f:
                lines = f.readlines()
                for idx, line in enumerate(tqdm(lines)):
                    line = json.loads(line)

                    w_rouge_score = downstream_task_metric.compute(line['w_wm_output'], reference=line['natural_text'])
                    u_rouge_score = downstream_task_metric.compute(line['no_wm_output'], reference=line['natural_text'])

                    w_rouge_score_list.append(w_rouge_score)
                    u_rouge_score_list.append(u_rouge_score)

                    one_evaluation[idx]['w_rouge_score'] = w_rouge_score
                    one_evaluation[idx]['u_rouge_score'] = u_rouge_score

            all_evaluation['watermarked rouge score'] = np.mean(w_rouge_score_list)
            all_evaluation['unwatermarked rouge score'] = np.mean(u_rouge_score_list)
            
        if 'bertscore' in metric_list:
            print("Computing bertscore...")
            downstream_task_metric = DownstreamTaskMetrics('bertscore') 

            w_bert_score_list = []
            u_bert_score_list = []
            with open(self.args.output_json_filename, 'r') as f:
                lines = f.readlines()
                for idx, line in enumerate(tqdm(lines)):
                    line = json.loads(line)

                    w_bert_score = downstream_task_metric.compute([line['w_wm_output']], reference=[line['natural_text']])
                    u_bert_score = downstream_task_metric.compute([line['no_wm_output']], reference=[line['natural_text']])

                    w_bert_score_list.append(w_bert_score)
                    u_bert_score_list.append(u_bert_score)

                    one_evaluation[idx]['w_bert_score'] = w_bert_score
                    one_evaluation[idx]['u_bert_score'] = u_bert_score

            all_evaluation['watermarked bert score'] = np.mean(w_bert_score_list)
            all_evaluation['unwatermarked bert score'] = np.mean(u_bert_score_list)

        if 'acc' in metric_list:
            print("Computing accuracy...")
            downstream_task_metric = DownstreamTaskMetrics('acc') 

            w_acc_score_list = []
            u_acc_score_list = []
            with open(self.args.output_json_filename, 'r') as f:
                lines = f.readlines()
                for idx, line in enumerate(tqdm(lines)):
                    line = json.loads(line)

                    w_answer = downstream_task_metric.compute(line['w_wm_output'])
                    u_answer = downstream_task_metric.compute(line['no_wm_output'])
                    n_answer = str(line['answer'])

                    w_acc_score_list.append(w_answer == n_answer)
                    u_acc_score_list.append(u_answer == n_answer)

                    one_evaluation[idx]['w_answer'] = w_answer
                    one_evaluation[idx]['u_answer'] = u_answer

            all_evaluation['watermarked acc score'] = np.mean(w_acc_score_list)
            all_evaluation['unwatermarked acc score'] = np.mean(u_acc_score_list)

        if 'codesim' in metric_list:
            print("Computing codesimscore...")
            downstream_task_metric = DownstreamTaskMetrics('codesim') 

            w_sim_score_list = []
            u_sim_score_list = []
            with open(self.args.output_json_filename, 'r') as f:
                lines = f.readlines()
                for idx, line in enumerate(tqdm(lines)):
                    line = json.loads(line)

                    w_sim_score = downstream_task_metric.compute([line['w_wm_output']], reference=[line['natural_text']])
                    u_sim_score = downstream_task_metric.compute([line['no_wm_output']], reference=[line['natural_text']])

                    w_sim_score_list.append(w_sim_score)
                    u_sim_score_list.append(u_sim_score)

                    one_evaluation[idx]['w_sim_score'] = w_sim_score
                    one_evaluation[idx]['u_sim_score'] = u_sim_score

            all_evaluation['watermarked sim score'] = np.mean(w_sim_score_list)
            all_evaluation['unwatermarked sim score'] = np.mean(u_sim_score_list)

        if 'gpt4' in metric_list:
            print("Computing gpt4score...")
            downstream_task_metric = DownstreamTaskMetrics('gpt4') 

            w_gpt4_score_list = []
            u_gpt4_score_list = []
            with open(self.args.output_json_filename, 'r') as f:
                lines = f.readlines()
                for idx, line in enumerate(tqdm(lines)):
                    line = json.loads(line)

                    w_gpt4_score = downstream_task_metric.compute(line['w_wm_output'], prompt=line['prompt'], reference=line['natural_text'])
                    u_gpt4_score = downstream_task_metric.compute(line['no_wm_output'], prompt=line['prompt'], reference=line['natural_text'])

                    w_gpt4_score_list.append(w_gpt4_score)
                    u_gpt4_score_list.append(u_gpt4_score)

                    one_evaluation[idx]['w_gpt4_score'] = w_gpt4_score
                    one_evaluation[idx]['u_gpt4_score'] = u_gpt4_score

            all_evaluation['watermarked gpt4 score'] = np.mean(w_gpt4_score_list)
            all_evaluation['unwatermarked gpt4 score'] = np.mean(u_gpt4_score_list)
        
        if 'mauve' in metric_list:
            print("Computing mauve...")
            downstream_task_metric = DownstreamTaskMetrics('mauve')

            p_text_list = []
            q_text_list = []
            references = []
            with open(self.args.output_json_filename, 'r') as f:
                lines = f.readlines()
                for idx, line in enumerate(tqdm(lines)):
                    line = json.loads(line)

                    p_text_list.append(line['w_wm_output'])
                    q_text_list.append(line['no_wm_output'])
                    references.append(line['natural_text'])

            all_evaluation['watermarked mauve'] = downstream_task_metric.compute(p_text_list, references)
            all_evaluation['unwatermarked mauve'] = downstream_task_metric.compute(q_text_list, references)

        if 'diversity' in metric_list:
            downstream_task_metric = DownstreamTaskMetrics('diversity')

            w_diversity_score_list = []
            u_diversity_score_list = []
            n_diversity_score_list = []
            with open(self.args.output_json_filename, 'r') as f:
                lines = f.readlines()
                for line in tqdm(lines):
                    line = json.loads(line)

                    try:
                        w_diversity_score = downstream_task_metric.compute(line['w_wm_output'])
                        u_diversity_score = downstream_task_metric.compute(line['no_wm_output'])
                        n_diversity_score = downstream_task_metric.compute(line['natural_text'])
                    except:
                        continue

                    w_diversity_score_list.append(w_diversity_score)
                    u_diversity_score_list.append(u_diversity_score)
                    n_diversity_score_list.append(n_diversity_score)

            all_evaluation['watermarked diversity'] = np.mean(w_diversity_score_list)
            all_evaluation['unwatermarked diversity'] = np.mean(u_diversity_score_list)
            all_evaluation['natural text diversity'] = np.mean(n_diversity_score_list)

        with open(self.args.eval_json_filename, 'w') as f:
            one_evaluation.insert(0, all_evaluation)
            json.dump(one_evaluation, f, indent=2, ensure_ascii=False)
        
        print(f"\033[31m{all_evaluation}\033[0m")
        print(f"\033[32mEvaluation Finished!\033[0m")

    def attack_watermark(self):
        attacker = None
        # attack_file = f'{self.args.output_dir}/{self.args.dataset_name}/{self.args.target_model_name}/{self.args.keys_num}_keys/{self.args.message_length}_bits/{self.max_new_tokens}_tokens/None/{self.args.watermark_algorithm}_no.jsonl'
        # attack_file = f'{self.args.output_dir}/{self.args.dataset_name}/{self.args.target_model_name}/{self.args.keys_num}_keys/{self.args.message_length}_bits/250_tokens/None/{self.args.watermark_algorithm}_yes.jsonl'
        attack_file = f'{self.args.output_dir}/{self.args.dataset_name}/{self.args.target_model_name}/{self.args.keys_num}_keys/{self.args.message_length}_bits/{self.args.max_new_tokens}_tokens/{self.args.version}/None/{self.args.watermark_algorithm}.jsonl'
        attackers = ['Word-D', 'Doc-P-Dipper-1', 'Word-S-DICT', 'Word-S-BERT', 'Doc-P-Dipper-2', 'Copy-Paste', 'Translation', 'Doc-P-GPT']

        for attack_name in attackers:
            self.args.attack_name = attack_name
            eval_json_dir = f'./{self.args.output_dir}/{self.args.dataset_name}/{self.args.target_model_name}/{self.args.keys_num}_keys/{self.args.message_length}_bits/{self.args.max_new_tokens}_tokens/{self.args.version}/{self.args.attack_name}/'

            if os.path.exists(eval_json_dir + f'{self.args.watermark_algorithm}.json'):
                continue

            if self.args.attack_name == 'Word-D':
                attacker = WordDeletion(ratio=0.2)
            elif self.args.attack_name == 'Word-S-DICT':
                attacker = SynonymSubstitution(ratio=0.2)
            elif self.args.attack_name == 'Word-S-BERT':
                attacker = ContextAwareSynonymSubstitution(
                    ratio=0.3,
                    tokenizer=BertTokenizer.from_pretrained('xxx/model/bert-large-uncased/'),
                    model=BertForMaskedLM.from_pretrained('xxx/model/bert-large-uncased/').to(self.device)
                )
            elif self.args.attack_name == 'Copy-Paste':
                attacker = CopyPaste(self.args, self.tokenizer, cp_attack_type='triple-single', cp_attack_insertion_len="30%", cp_attack_num_insertions=3)
            elif self.args.attack_name == 'Doc-P-GPT':
                attacker = GPTParaphraser(openai_model='gpt-4o', prompt='Please rewrite the following text: ')
            elif self.args.attack_name == 'Translation':
                attacker = BackTranslation(self.device)
            elif self.args.attack_name == 'Doc-P-Dipper-1':
                attacker = DipperParaphraser(
                    tokenizer=T5Tokenizer.from_pretrained('xxx/model/t5-v1_1-xxl/', legacy=False),
                    model=T5ForConditionalGeneration.from_pretrained('xxx/model/dipper-paraphraser-xxl/',device_map='auto',dtype=torch.bfloat16),
                    lex_diversity=0, order_diversity=0, sent_interval=1, max_new_tokens=256, do_sample=True, top_p=0.75, top_k=None
                )
            elif self.args.attack_name == 'Doc-P-Dipper-2':
                attacker = DipperParaphraser(
                    tokenizer=T5Tokenizer.from_pretrained('xxx/model/t5-v1_1-xxl/', legacy=False),
                    model=T5ForConditionalGeneration.from_pretrained('xxx/model/dipper-paraphraser-xxl/',device_map='auto',dtype=torch.bfloat16),
                    lex_diversity=20, order_diversity=20, sent_interval=1, max_new_tokens=256, do_sample=True, top_p=0.75, top_k=None
                )
    
            one_evaluation = []
            bit_acc_list = []
            w_z_score_list = []
            u_z_score_list = []
            with open(attack_file, 'r') as f:
                lines = f.readlines()
                for line in tqdm(lines):
                    line = json.loads(line)

                    natural_text = line['natural_text']
                    watermarked_text = line['w_wm_output']
                    unwatermarked_text = line['no_wm_output']
                    self.watermark.config.message = line['message']
                    
                    original_message = line.get('original_message', line['message'])

                    reference = line['prompt'] if 'Dipper' in self.args.attack_name else unwatermarked_text

                    if attacker:
                        try:
                            attack_watermark_text = attacker.attack(watermarked_text, reference) if self.args.attack_name == 'Copy-Paste' or 'Dipper' in self.args.attack_name else attacker.attack(watermarked_text)
                        except:
                            continue
                    else:
                        # Encode prompt
                        encoded_watermark_text = self.tokenizer(watermarked_text, return_tensors="pt", add_special_tokens=False)["input_ids"][:,:self.args.max_new_tokens].to(self.device)
                        # unwatermarked text
                        encoded_unwatermarked_text = self.tokenizer(unwatermarked_text, return_tensors="pt", add_special_tokens=False)["input_ids"][:,:self.args.max_new_tokens].to(self.device)
                        # natural text
                        encoded_natural_text = self.tokenizer(natural_text, return_tensors="pt", add_special_tokens=False)["input_ids"][:,:self.args.max_new_tokens].to(self.device)

                        # Decode
                        attack_watermark_text = self.tokenizer.batch_decode(encoded_watermark_text, skip_special_tokens=True)[0]
                        unwatermarked_text = self.tokenizer.batch_decode(encoded_unwatermarked_text, skip_special_tokens=True)[0]
                        natural_text = self.tokenizer.batch_decode(encoded_natural_text, skip_special_tokens=True)[0]

                    w_z_score, w_prediction_encoded, _ = self.watermark.detect_watermark(attack_watermark_text)
                    u_z_score, _, _= self.watermark.detect_watermark(unwatermarked_text)
                    
                    if self.args.use_ecc:
                        m = 0
                        while 2 ** m < self.args.message_length + 1:
                            m += 1
                        info_bits = self.args.message_length - m 
                        encoded_length = self.args.message_length 
                        ecc_params = {'info_bits': info_bits, 'parity_bits': m, 'encoded_length': encoded_length}
                        
                        if len(w_prediction_encoded) < encoded_length:
                            w_prediction_encoded = w_prediction_encoded + '0' * (encoded_length - len(w_prediction_encoded))
                        elif len(w_prediction_encoded) > encoded_length:
                            w_prediction_encoded = w_prediction_encoded[:encoded_length]
                        
                        w_prediction = decode_message_with_ecc(
                            w_prediction_encoded, 
                            self.args.message_length,
                            ecc_params=ecc_params
                        )
                    else:
                        w_prediction = w_prediction_encoded

                    line['attack_watermark_text'] = attack_watermark_text
                    line['attack_w_z_score'] = w_z_score
                    line['pred_message'] = w_prediction
                    line['pred_message_encoded'] = w_prediction_encoded 

                    w_z_score_list.append(w_z_score)
                    u_z_score_list.append(u_z_score)

                    if self.args.watermark_algorithm != 'SegMark':
                        bit_acc = sum(1 for b1, b2 in zip(w_prediction, original_message) if b1 == b2) / len(original_message)
                    else:
                        bit_acc = bitacc(w_prediction, original_message, self.args.message_length) / self.args.message_length

                    bit_acc_list.append(bit_acc)

                    one_evaluation.append(line)

                calculator = DynamicThresholdSuccessRateCalculator(
                    labels=['TPR', 'TNR', 'FPR', 'FNR', 'P', 'R', 'F1', 'ACC', 'AUROC', 'FPRs', 'TPRs'],
                    rule='best',
                    reverse=False
                )
                # calculator = FundamentalSuccessRateCalculator(
                #     labels=['TPR', 'TNR', 'FPR', 'FNR', 'P', 'R', 'F1', 'ACC'],
                # )

                watermark_score = calculator.calculate(w_z_score_list, u_z_score_list)
                watermark_score['bit_accuracy'] = np.mean(bit_acc_list)
                
                one_evaluation.insert(0, watermark_score)
            
            os.makedirs(eval_json_dir, exist_ok=True)
            with open(eval_json_dir + f'{self.args.watermark_algorithm}.json', 'w') as f:
                json.dump(one_evaluation, f, indent=2, ensure_ascii=False)

            print(f"\033[31mBit Accuracy: {watermark_score['bit_accuracy']}\033[0m")
        print(f"\033[32mEvaluation Finished!\033[0m")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='train', help='generate or detect watermarked text')
    parser.add_argument('--watermark_type', type=str, default='G', help='diffusion watermark type')
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--version', type=str, default='1_window', help='version')
    parser.add_argument('--keys_num', type=int, default=1, help='g-value funtion numbers')
    parser.add_argument('--no_repeat_ngram_size', type=int, default=4, help='no_repeat_ngram_size')
    parser.add_argument('--attack_name', type=str, default='None', help='attack name')
    parser.add_argument('--dataset_name', type=str, default='c4', help='dataset name')
    parser.add_argument("--limit_indices", type=int, default=None, help="The number of examples (first N) to pull from the dataset")
    parser.add_argument("--batch_size", type=int, default=4, help="The batch size to use for generation",)
    parser.add_argument("--window_size", type=int, default=2, help="The window size of hash function",)
    parser.add_argument('--dataset_size', type=int, default=500, help='minimum number of valid generations')
    parser.add_argument('--max_new_tokens', type=int, default=200, help='max new tokens')
    parser.add_argument('--min_new_tokens', type=int, default=50, help='min new tokens')
    parser.add_argument("--base", type=int, default=2, help="Base (radix) of message")
    parser.add_argument('--message_length', type=int, default=16, help='message length')
    parser.add_argument('--watermark_algorithm', type=str, default='KGW', help='watermark algorithm')
    parser.add_argument('--unwatermarked_text_source', type=str, default='natural', help='unwatermark text source')
    parser.add_argument('--output_dir', type=str, help='output dir')
    parser.add_argument('--target_model_name', type=str, help='target model name')
    parser.add_argument('--target_model_path', type=str, help='target model path')
    parser.add_argument('--eval_model_path', type=str, help='eval model path')
    parser.add_argument('--metrics', type=str, help='evaluation metrics')
    parser.add_argument('--input_json_filename', type=str, help='input json filename')
    parser.add_argument('--output_json_filename', type=str, help='output json filename')
    parser.add_argument('--eval_json_filename', type=str, help='evaluation json filename')
    parser.add_argument('--use_ecc', type=str, default='False', help='whether to use error correction code (True or False)')
    args = parser.parse_args()
    
    # 将字符串转换为布尔值
    args.use_ecc = args.use_ecc.lower() in ('true', '1', 'yes', 'on')

    # if not os.path.exists(args.input_json_filename):
    #     sampling_json(
    #         num=args.dataset_size,
    #         seed=args.seed,
    #         origin_file=f'./data/{args.dataset_name}/{args.dataset_name}.jsonl',
    #         sample_file=args.input_json_filename
    #     )

    watermarking = Watermarking(args)

    # if args.mode == 'train':
    #     watermarking.generate_watermark()
    # else:
    #     watermarking.detect_watermark()

    if args.mode == 'train':
        watermarking.generate_watermark()
        watermarking.detect_watermark()
    elif args.mode == 'test':
        # torch.cuda.empty_cache()
        watermarking.attack_watermark()

if __name__ == '__main__':
    main()
    