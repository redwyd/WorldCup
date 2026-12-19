import time
import json
import torch
import random
import math
from math import comb
from tokenizers import Tokenizer
from datasets import load_dataset, IterableDataset
from transformers import DataCollatorWithPadding, LlamaTokenizer, AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM

def load_model(args):
    """Load and return the model and tokenizer"""

    args.is_seq2seq_model = any(
        [(model_type in args.target_model_path) for model_type in ["t5", "T0"]]
    )
    args.is_decoder_only_model = any(
        [(model_type in args.target_model_path.lower()) for model_type in ["gpt", "opt", "bloom", "llama", "mistral", "gemma", "qwen", "deepseek", "ministral"]]
    )

    if args.is_seq2seq_model:
        model = AutoModelForSeq2SeqLM.from_pretrained(args.target_model_path)
    elif args.is_decoder_only_model:
        model = AutoModelForCausalLM.from_pretrained(args.target_model_path, torch_dtype=torch.bfloat16)
    else:
        raise ValueError(f"Unknown model type: {args.target_model_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()

    if args.is_decoder_only_model:
        padding_side = "left"
    else:
        raise NotImplementedError("Need to check how to handle padding for seq2seq models when calling generate")
    
    tokenizer = AutoTokenizer.from_pretrained(args.target_model_path, padding_side=padding_side)
    # for GPT2 and other variants that do not have padding tokens
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer, device

def add_idx(example, idx):
    example.update({"idx": idx})
    return example

def load_hf_dataset(model, args):
    # dataset_path = f'output_len/{args.dataset_name}/{args.target_model_name}/{args.no_repeat_ngram_size}_ngram/{args.message_length}_bits/300_tokens/None/WorldCup.jsonl'
    dataset_path = args.input_json_filename

    dataset = load_dataset(
        'json',
        split='train',
        data_files=dataset_path,
        streaming=True,
    )

    args.__dict__.update(
        {
            "model_max_length": model.config.max_position_embeddings,
            "truncate_input_for_prompt": False,
            "input_col_name": "prompt",
            "ref_output_col_name": 'natural_text',
        }
    )

    indexed_dataset = dataset.map(add_idx, batched=False, with_indices=True)

    if isinstance(indexed_dataset, IterableDataset):
        shuffled_dataset = indexed_dataset.shuffle(seed=args.seed, buffer_size=100000)

        limited_dataset = (
            shuffled_dataset.take(args.limit_indices)
            if args.limit_indices is not None
            else shuffled_dataset
        )
    else:
        shuffled_dataset = indexed_dataset.shuffle(seed=args.seed)

        limited_dataset = (
            shuffled_dataset.select(range(args.limit_indices))
            if args.limit_indices is not None
            else shuffled_dataset
        )

    if args.limit_indices is None:
        try:
            args.limit_indices = len(limited_dataset)
        except Exception as e:
            # can't infer length of dataset, probably because it's an IterableDataset
            pass

    return limited_dataset

def check_input_lengths(
    example,
    min_sample_len=0,
    min_prompt_len=0,
    min_completion_len=0,
    max_input_len=None,
    max_new_tokens=None,
):
    orig_sample_length = example["orig_sample_length"]
    prompt_length = example["prompt_length"]
    real_completion_length = example["baseline_completion_length"]

    if max_input_len is not None:
        assert (
            max_new_tokens is not None
        ), "need to specify max_new_tokens if max_input_length is specified"

    conds = all(
        [
            orig_sample_length >= min_sample_len,
            prompt_length >= min_prompt_len,
            real_completion_length >= min_completion_len,
            (
                ((prompt_length + max_new_tokens) <= max_input_len)
                if max_input_len is not None
                else True
            ),
        ]
    )
    return conds

def check_output_lengths(example, min_output_len=0):
    # FIXME, maybe should check baseline completion length too
    no_wm_output_len = example["no_wm_output_length"]
    w_wm_output_len = example["w_wm_output_length"]
    conds = all(
        [
            no_wm_output_len >= min_output_len,
            w_wm_output_len >= min_output_len,
        ]
    )
    return conds

def tokenize_only(
    example: dict,
    args=None,
    input_col_name: str = "text",
    ref_output_col_name: str = None,
    tokenize_ref_output: bool = False,
    tokenizer=None,
    model_max_length=None,
):
    """take hf dataset entry and preprocess it for completion by a model
    (but don't truncate) where the dataset optionally has a secondary column
    that is the reference output to be scored against"""

    """take hf dataset entry and preprocess it for completion by a model"""
    assert input_col_name in example, f"expects {input_col_name} field to be present"
    if ref_output_col_name is not None:
        assert ref_output_col_name in example, f"expects {ref_output_col_name} field to be present"

    if args.dataset_name in ['qa', 'math', 'sum', 'trans', 'code']:
        # if 'llama3' in args.target_model_name.lower():
        #     example['system_prompt'] = json.loads(example['system_prompt'])
        #     messages = [
        #         {
        #             "role": "system", 
        #             "content": example['system_prompt'][0]
        #         },
        #     ]
        #     for i in range(1, len(example['system_prompt'])):
        #         messages.append(
        #             {
        #                 "role": "user", 
        #                 "content": example['system_prompt'][i]['user']
        #             }
        #         )
        #         messages.append(
        #             {
        #                 "role": "system", 
        #                 "content": example['system_prompt'][i]['system']
        #             }
        #         )
        #     messages.append(
        #         {
        #             "role": "user", 
        #             "content": example[input_col_name]
        #         }
        #     )

            # messages = [
            #     {
            #         "role": "system", 
            #         "content": example['system_prompt']
            #     },
            #     {
            #         "role": "user", 
            #         "content": example[input_col_name]
            #     },
            # ]
        # elif 'ministral' in args.target_model_name.lower():
        #     messages = [
        #         {
        #             "role": "user", 
        #             "content": example['system_prompt']
        #         },
        #         {
        #             "role": "user", 
        #             "content": example[input_col_name]
        #         },
        #     ]
        # else:
        messages = [
            {
                "role": "user", 
                "content": example['system_prompt'] + example[input_col_name]
            },
        ]

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False # Switches between thinking and non-thinking modes. Default is True.
        ) 
    else:
        text = example[input_col_name]

    # tokenize input
    input_ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=model_max_length)["input_ids"]

    example.update({"input_ids": input_ids})

    if tokenize_ref_output:
        # NOTE not sure this logic is useful/required
        if ref_output_col_name is not None:
            # tokenize ref output
            ref_output_ids = tokenizer(
                example[ref_output_col_name],
                return_tensors="pt",
                truncation=True,
                max_length=model_max_length,
            )["input_ids"]

        tokd_input_len, tokd_ref_output_length = input_ids.shape[1], ref_output_ids.shape[1]
        if tokd_input_len + tokd_ref_output_length > model_max_length:
            # truncate the ref output
            original_ref_output_len = tokd_ref_output_length
            ref_output_ids = ref_output_ids[:, : model_max_length - tokd_input_len]
            if original_ref_output_len != ref_output_ids.shape[1]:
                print(
                    "Right truncating output, input+ref output too long for model. "
                    "Note, since this is generation time truncating the reference doesn't affect anything really."
                )

        example.update({"ref_output_ids": ref_output_ids})

    return example

def tokenize_for_generation(
    example: dict,
    tokenizer: Tokenizer = None,
    args: dict = None,
):
    # preprocessing, generation & scoring
    assert isinstance(example, dict), "Expect no batch dimension currently!"

    tokenize_ref_output = True  # NOTE, note really sure how necessary this is
    # preprocess for model generation/completion
    example = tokenize_only(
        example,
        args=args,
        input_col_name=args.input_col_name,
        ref_output_col_name=args.ref_output_col_name,
        tokenizer=tokenizer,
        tokenize_ref_output=tokenize_ref_output,
        model_max_length=args.model_max_length,
    )
    # Parse the results of tokenization. Simple, since
    # the prompt and baseline completion are from the raw text
    re_decoded_input = example[args.input_col_name]
    decoded_baseline_completion = example[args.ref_output_col_name]
    prompt_len = example["input_ids"].shape[1]
    baseline_completion_len = example["ref_output_ids"].shape[1]
    full_sample_len = prompt_len + baseline_completion_len
    # for now, remove this here, since it's not used downstream
    example.pop("ref_output_ids")

    example.update(
        {
            "truncated_input": re_decoded_input,
            "baseline_completion": decoded_baseline_completion,
            "orig_sample_length": full_sample_len,
            "prompt_length": prompt_len,
            "baseline_completion_length": baseline_completion_len,
        }
    )
    return example
    
def collate_batch(input_ids: list, collator: DataCollatorWithPadding = None):
    """collate batch of input_ids into a padded batch of tensors"""
    assert (
        input_ids[0].shape[0] == 1 and input_ids[0].shape[1] > 0
    ), "expecting batch dimension of each tensor to be 1"
    # remove batch dimension for each tensor
    input_ids = [x.squeeze(0) for x in input_ids]
    return collator({"input_ids": input_ids})["input_ids"]

def generate(
    examples,
    data_collator=None,
    generate_without_watermark=None,
    generate_with_watermark=None,
    watermark_processor=None,
    tokenizer=None,
    device=None,
    args=None,
):
    input_ids = collate_batch(input_ids=examples["input_ids"], collator=data_collator).to(device)
    attention_mask = torch.ones(input_ids.shape, dtype=torch.long, device=device)

    msg_length = args.message_length
    use_ecc = getattr(args, 'use_ecc', False)
    
    if use_ecc:
        # msg_length 是编码后的总长度
        # 计算海明码参数：根据编码后的总长度计算校验位数和原始消息长度
        m = 0
        while 2 ** m < msg_length + 1:
            m += 1
        info_bits = msg_length - m  # 原始消息长度 = 总长度 - 校验位数
        encoded_length = msg_length  # 编码后的总长度
        ecc_params = {'info_bits': info_bits, 'parity_bits': m, 'encoded_length': encoded_length}
        
        msg_binary, msg_encoded = sample_message(msg_length, use_ecc=True, ecc_params=ecc_params)

        if len(msg_encoded) != encoded_length:
            if len(msg_encoded) < encoded_length:
                msg_encoded = msg_encoded + '0' * (encoded_length - len(msg_encoded))
            else:
                msg_encoded = msg_encoded[:encoded_length]
    else:
        msg_binary, msg_encoded = sample_message(msg_length, use_ecc=False)
    
    watermark_processor.utils.set_message(msg_encoded)
    messages = [watermark_processor.utils.config.message] * len(examples['input_ids'])
    original_messages = [msg_binary] * len(examples['input_ids'])

    with torch.no_grad():

        if args.seed is not None:
            torch.manual_seed(args.seed)

        s_time = time.time()
        output_without_watermark = generate_without_watermark(input_ids=input_ids, attention_mask=attention_mask)
        non_wm_time = time.time() - s_time

        s_time = time.time()
        output_with_watermark = generate_with_watermark(input_ids=input_ids, attention_mask=attention_mask)
        wm_time = time.time() - s_time

        output_without_watermark = output_without_watermark[:, input_ids.shape[-1] :]
        output_with_watermark = output_with_watermark[:, input_ids.shape[-1] :]

        decoded_output_without_watermark = tokenizer.batch_decode(output_without_watermark, skip_special_tokens=True)
        decoded_output_with_watermark = tokenizer.batch_decode(output_with_watermark, skip_special_tokens=True)

        example_nums = len(decoded_output_without_watermark)
        
        EOS_TOKEN_ID = tokenizer.pad_token_id if 'llama3' in args.target_model_name.lower() else tokenizer.eos_token_id
        
        examples.update(
            {
                "no_wm_output": decoded_output_without_watermark,
                "w_wm_output": decoded_output_with_watermark,
                "message": messages,
                "original_message": original_messages,
                "no_wm_output_length": (output_without_watermark != EOS_TOKEN_ID)
                .sum(dim=-1)
                .tolist(),
                "w_wm_output_length": (output_with_watermark != EOS_TOKEN_ID)
                .sum(dim=-1)
                .tolist(),
                # "positions": [len(watermark_processor.config.positions.keys())],
                'wm_encoding_time': [wm_time] * example_nums,
                'non_wm_encoding_time': [non_wm_time] * example_nums
            }
        )

        if watermark_processor.spike_entropies is not None:
            examples["spike_entropies"] = watermark_processor._get_and_clear_stored_spike_ents()
            examples["spike_entropies"] = [
                ents[:num_toks]
                for ents, num_toks in zip(examples["spike_entropies"], examples["w_wm_output_length"])
            ]

    return examples

def hamming_encode(data_bits):
    """
    海明码编码函数
    参数:
        data_bits: 数据位列表（0和1的列表）
    返回:
        编码后的位列表（包含数据位和校验位）
    """
    k = len(data_bits)
    # 计算需要的校验位数 m: 2^m >= k + m + 1
    m = 0
    while 2 ** m < k + m + 1:
        m += 1
    
    n = k + m  # 总长度
    encoded = [0] * n
    
    # 将数据位放到非2的幂次位置
    data_idx = 0
    for i in range(1, n + 1):
        if (i & (i - 1)) != 0:  # 不是2的幂次
            if data_idx < k:
                encoded[i - 1] = data_bits[data_idx]
                data_idx += 1
    
    # 计算校验位（放在2的幂次位置：1, 2, 4, 8, ...）
    for i in range(m):
        parity_pos = 2 ** i  # 校验位位置（1-indexed）
        parity = 0
        # 计算该校验位覆盖的所有位置
        for j in range(1, n + 1):
            if (j & parity_pos) != 0:  # 位置j的二进制表示中，第i位为1
                parity ^= encoded[j - 1]
        encoded[parity_pos - 1] = parity
    
    return encoded

def hamming_decode(encoded_bits):
    """
    海明码解码函数（带错误纠正）
    参数:
        encoded_bits: 编码后的位列表（可能包含错误）
    返回:
        解码后的数据位列表
    """
    n = len(encoded_bits)
    # 创建副本以避免修改原始列表
    encoded_bits = list(encoded_bits)
    
    # 计算校验位数（从总长度反推）
    # 对于长度为n的编码，校验位数m满足：2^m >= n + 1
    m = 0
    while 2 ** m < n + 1:
        m += 1
    
    # 计算校验位并检测错误位置
    error_pos = 0
    for i in range(m):
        parity_pos = 2 ** i
        if parity_pos > n:
            break
        parity = 0
        for j in range(1, n + 1):
            if (j & parity_pos) != 0:
                parity ^= encoded_bits[j - 1]
        if parity != 0:
            error_pos += parity_pos
    
    # 如果有错误，纠正它
    if error_pos > 0 and error_pos <= n:
        encoded_bits[error_pos - 1] ^= 1
    
    # 提取数据位（非2的幂次位置）
    data_bits = []
    for i in range(1, n + 1):
        if (i & (i - 1)) != 0:  # 不是2的幂次
            data_bits.append(encoded_bits[i - 1])
    
    return data_bits

def sample_message(msg_length, use_ecc=False, ecc_params=None):
    if use_ecc:
        # 使用海明码
        # msg_length 是编码后的总长度，需要计算原始消息长度
        if ecc_params is None:
            # 根据编码后的总长度，计算需要的校验位数和原始消息长度
            # 对于长度为 n 的编码，校验位数 m 满足：2^m >= n + 1
            m = 0
            while 2 ** m < msg_length + 1:
                m += 1
            info_bits = msg_length - m  # 原始消息长度 = 总长度 - 校验位数
            if info_bits <= 0:
                raise ValueError(f"message_length {msg_length} is too small for Hamming code. Need at least {m + 1} bits.")
            ecc_params = {'info_bits': info_bits, 'parity_bits': m, 'encoded_length': msg_length}
        else:
            if 'encoded_length' not in ecc_params:
                ecc_params['encoded_length'] = msg_length
            if 'parity_bits' not in ecc_params:
                # 根据编码后的总长度计算校验位数
                m = 0
                while 2 ** m < ecc_params['encoded_length'] + 1:
                    m += 1
                ecc_params['parity_bits'] = m
            if 'info_bits' not in ecc_params:
                ecc_params['info_bits'] = ecc_params['encoded_length'] - ecc_params['parity_bits']
        
        info_bits = ecc_params['info_bits']
        encoded_length = ecc_params['encoded_length']
        
        # 生成随机消息
        msg_decimal = random.getrandbits(info_bits)
        msg_binary = format(msg_decimal, f"0{info_bits}b")
        data_bits = [int(bit) for bit in msg_binary]
        
        # 使用海明码编码
        encoded_list = hamming_encode(data_bits)
        msg_encoded = ''.join(map(str, encoded_list))
        
        # 确保编码后的长度正好等于 encoded_length
        if len(msg_encoded) != encoded_length:
            if len(msg_encoded) < encoded_length:
                msg_encoded = msg_encoded + '0' * (encoded_length - len(msg_encoded))
            else:
                msg_encoded = msg_encoded[:encoded_length]
    else:
        msg_decimal = random.getrandbits(msg_length)
        msg_binary = format(msg_decimal, f"0{msg_length}b")
        msg_encoded = msg_binary

    return msg_binary, msg_encoded

def decode_message_with_ecc(encoded_message, msg_length, ecc_params=None):
    # 使用海明码
    # msg_length 是编码后的总长度（message_length）
    if ecc_params is None:
        # 根据编码后的总长度，计算需要的校验位数和原始消息长度
        m = 0
        while 2 ** m < msg_length + 1:
            m += 1
        info_bits = msg_length - m  # 原始消息长度 = 总长度 - 校验位数
        ecc_params = {'info_bits': info_bits, 'parity_bits': m, 'encoded_length': msg_length}
    else:
        if 'encoded_length' not in ecc_params:
            ecc_params['encoded_length'] = msg_length
        if 'parity_bits' not in ecc_params:
            m = 0
            while 2 ** m < ecc_params['encoded_length'] + 1:
                m += 1
            ecc_params['parity_bits'] = m
        if 'info_bits' not in ecc_params:
            ecc_params['info_bits'] = ecc_params['encoded_length'] - ecc_params['parity_bits']
    
    info_bits = ecc_params['info_bits']
    expected_length = ecc_params['encoded_length']
    
    if len(encoded_message) != expected_length:
        if len(encoded_message) < expected_length:
            encoded_message = encoded_message + '0' * (expected_length - len(encoded_message))
        else:
            encoded_message = encoded_message[:expected_length]
    
    try:
        encoded_list = [int(bit) for bit in encoded_message]
    except (ValueError, TypeError) as e:
        if len(encoded_message) >= info_bits:
            return encoded_message[:info_bits]
        else:
            return encoded_message + '0' * (info_bits - len(encoded_message))
    
    if len(encoded_list) != expected_length:
        if len(encoded_list) < expected_length:
            encoded_list = encoded_list + [0] * (expected_length - len(encoded_list))
        else:
            encoded_list = encoded_list[:expected_length]
    
    try:
        # 使用海明码解码
        decoded_list = hamming_decode(encoded_list)
        
        if decoded_list is None or len(decoded_list) == 0:
            raise ValueError("Hamming decode returned empty result")
        
        # 确保长度正确
        if len(decoded_list) < info_bits:
            decoded_list = decoded_list + [0] * (info_bits - len(decoded_list))
        elif len(decoded_list) > info_bits:
            decoded_list = decoded_list[:info_bits]
        
        decoded_binary = ''.join(map(str, decoded_list))
        return decoded_binary
        
    except (TypeError, ValueError, IndexError, AttributeError) as e:
        if len(encoded_message) >= info_bits:
            return encoded_message[:info_bits]
        else:
            return encoded_message + '0' * (info_bits - len(encoded_message))