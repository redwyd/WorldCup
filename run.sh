export CUDA_VISIBLE_DEVICES='6'

seed=42

# basic settings
mode='train' # train <-> generate & test <-> detect
watermark_algorithm='WorldCup' # BiMark MPAC SegMark WorldCup
unwatermarked_text_source='generated' # natural or generated
use_ecc=False  # True or False, whether to use error correction code

if [ $mode == 'train' ]; then
    attack_name='None' # Word-D Word-S-DICT Word-S-BERT Copy-Paste Doc-P-GPT Translation Doc-P-Dipper-1 Doc-P-Dipper-2
else
    attack_name='None' # Word-D Word-S-DICT Word-S-BERT Copy-Paste Doc-P-GPT Translation Doc-P-Dipper-1 Doc-P-Dipper-2
fi

# version='leaves=2'

# WorldCup
keys_num=1

if [ $watermark_algorithm != 'WorldCup' ]; then
    keys_num=1
fi

# data
dataset_name="c4" # c4 opengen qa sum math trans
dataset_size=200

# model
target_model_name='Llama3-8B-Base' # Llama3-8B-Base Gemma2-9B-Base Llama3.1-8B-Instruct Gemma2-9B-it Qwen3-14B Ministral-8B-Instruct
target_model_path=/home/yidan/LLM/${target_model_name}
eval_model_name='vicuna-13b-v1.5' # vicuna-13b-v1.5 llama2-13b-chat-hf
eval_model_path=/home/yidan/LLM/${eval_model_name}

# generation
base=2
batch_size=16

if [ $dataset_name == 'c4' ]; then
    message_length=16
    max_new_tokens=256
    min_new_tokens=64
    metrics='z_score,ppl'
    # metrics='z_score'
elif [ $dataset_name == 'trans' ]; then
    message_length=2
    max_new_tokens=64
    min_new_tokens=16
    metrics='z_score,bleu'
elif [ $dataset_name == 'qa' ]; then
    message_length=32
    max_new_tokens=256
    min_new_tokens=64
    metrics='z_score,gpt4'
elif [ $dataset_name == 'sum' ]; then
    message_length=16
    max_new_tokens=64
    min_new_tokens=32
    metrics='z_score,rouge'
elif [ $dataset_name == 'math' ]; then
    message_length=4
    max_new_tokens=256
    min_new_tokens=64
    metrics='z_score,acc'
elif [ $dataset_name == 'opengen' ]; then
    message_length=16
    max_new_tokens=128
    min_new_tokens=128
    metrics='z_score,ppl'
else
    echo "Invalid datasets"
fi
# evaluation
# metrics='z_score'
# metrics='z_score,ppl'
# metrics='z_score,bertscore,rouge,gpt4,diversity,ppl,bleu'

# path
OUTPUT_DIR="output"
input_json_filename=./data/${dataset_name}/${dataset_name}.jsonl # datasets path
output_json_filepath=./${OUTPUT_DIR}/${dataset_name}/${target_model_name}/${keys_num}_keys/${message_length}_bits/${max_new_tokens}_tokens/${attack_name} #/${version}
output_json_filename=${output_json_filepath}/${watermark_algorithm}.jsonl
eval_json_filename=${output_json_filepath}/${watermark_algorithm}.json

# logs
LOG_DIR=./log/${mode}/${dataset_name}/${target_model_name}/${watermark_type}/${keys_num}_keys/${message_length}_bits/${max_new_tokens}_tokens #/${version}

mkdir -p ${LOG_DIR}
mkdir -p ${output_json_filepath}

if [ $mode == 'train' ]; then
    LOG_FILE=${LOG_DIR}/${watermark_algorithm}_seed_${seed}.log
elif [ $mode == 'test' ]; then
    # mkdir -p ./ppl/${watermark_algorithm}
    LOG_FILE=${LOG_DIR}/${watermark_algorithm}_${unwatermarked_text_source}_${attack_name}_seed_${seed}.log
else
    echo "Invalid mode"
fi

# nohup python -m debugpy --listen 7777 --wait-for-client main.py \
nohup python main.py \
    --seed=${seed} \
    --mode=${mode} \
    --base=${base} \
    --version=${version} \
    --use_ecc=${use_ecc} \
    --keys_num=${keys_num} \
    --metrics=${metrics} \
    --batch_size=${batch_size} \
    --attack_name=${attack_name} \
    --dataset_name=${dataset_name} \
    --dataset_size=${dataset_size} \
    --output_dir=${OUTPUT_DIR} \
    --max_new_tokens=${max_new_tokens} \
    --min_new_tokens=${min_new_tokens} \
    --message_length=${message_length} \
    --watermark_algorithm=${watermark_algorithm} \
    --eval_model_path=${eval_model_path} \
    --target_model_name=${target_model_name} \
    --target_model_path=${target_model_path} \
    --input_json_filename=${input_json_filename} \
    --output_json_filename=${output_json_filename} \
    --eval_json_filename=${eval_json_filename} \
    --unwatermarked_text_source=${unwatermarked_text_source} \
> "$LOG_FILE" 2>&1 &