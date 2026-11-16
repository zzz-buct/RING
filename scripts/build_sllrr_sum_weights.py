import argparse
import json
from pathlib import Path, PureWindowsPath
import os
from collections import Counter
from math import log
from sklearn.feature_extraction.text import CountVectorizer
from transformers import AutoTokenizer
TOKEN_VECTORIZER = CountVectorizer(lowercase=False)
TOKENIZER = TOKEN_VECTORIZER.build_tokenizer()

def extract_unique_tokens(code_line):
    return set(TOKENIZER(code_line))

def load_jsonl(file_path):
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data

def save_jsonl(data, file_path):
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as f:
        for entry in data:
            json.dump(entry, f, ensure_ascii=False)
            f.write('\n')

def get_visible_line_count(code, tokenizer, block_size):
    code_tokens = []
    lines = code.splitlines()
    for (line_idx, code_line) in enumerate(lines):
        line_tokens = tokenizer.tokenize(code_line + '\n')
        if len(code_tokens) + len(line_tokens) <= block_size - 2:
            code_tokens.extend(line_tokens)
        else:
            return line_idx
    return len(lines)

def calculate_smoothed_log_risk_ratio_token_scores(train_data, model_tokenizer, block_size):
    modified_line_count_by_token = Counter()
    non_modified_line_count_by_token = Counter()
    total_modified_lines = 0
    total_non_modified_lines = 0
    for entry in train_data:
        code = entry.get('func_before', '')
        lines = code.splitlines()
        modified_lines = set(entry.get('lines_ground_truth', []))
        visible_line_count = get_visible_line_count(code, model_tokenizer, block_size)
        for (line_idx, code_line) in enumerate(lines[:visible_line_count]):
            unique_tokens = extract_unique_tokens(code_line)
            if line_idx in modified_lines:
                total_modified_lines += 1
                modified_line_count_by_token.update(unique_tokens)
            else:
                total_non_modified_lines += 1
                non_modified_line_count_by_token.update(unique_tokens)
    if total_modified_lines == 0:
        raise ValueError('No modified lines were found in the training split.')
    if total_non_modified_lines == 0:
        raise ValueError('No non-modified lines were found in the training split.')
    vocabulary = set(modified_line_count_by_token) | set(non_modified_line_count_by_token)
    token_scores = {}
    for token in sorted(vocabulary):
        a = modified_line_count_by_token[token]
        b = non_modified_line_count_by_token[token]
        c = total_modified_lines - a
        d = total_non_modified_lines - b
        modification_risk_with_token = (a + 0.5) / (a + b + 1.0)
        modification_risk_without_token = (c + 0.5) / (c + d + 1.0)
        raw_score = log(modification_risk_with_token / modification_risk_without_token)
        token_scores[token] = max(0.0, raw_score)
    token_scores = dict(sorted(token_scores.items(), key=lambda item: (-item[1], item[0])))
    return (token_scores, total_modified_lines, total_non_modified_lines)

def calculate_sum_line_weights(code, token_scores):
    line_weights = []
    for code_line in code.splitlines():
        unique_tokens = extract_unique_tokens(code_line)
        line_weight = sum((token_scores.get(token, 0.0) for token in sorted(unique_tokens)))
        line_weights.append(float(line_weight))
    return line_weights

def attach_line_weights(data, token_scores):
    weighted_data = []
    for entry in data:
        weighted_entry = dict(entry)
        weighted_entry['line_weights'] = calculate_sum_line_weights(weighted_entry.get('func_before', ''), token_scores)
        weighted_data.append(weighted_entry)
    return weighted_data

def process_fold(fold_index, data_location, output_dir, model_tokenizer, block_size):
    train_path = os.path.join(data_location, f'CWE_train{fold_index}_unix_{block_size}.jsonl')
    val_path = os.path.join(data_location, f'CWE_val{fold_index}_unix_{block_size}.jsonl')
    test_path = os.path.join(data_location, f'CWE_test{fold_index}_unix_{block_size}.jsonl')
    for file_path in (train_path, val_path, test_path):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f'Input file not found: {file_path}')
    train_data = load_jsonl(train_path)
    val_data = load_jsonl(val_path)
    test_data = load_jsonl(test_path)
    (token_scores, total_modified_lines, total_non_modified_lines) = calculate_smoothed_log_risk_ratio_token_scores(train_data=train_data, model_tokenizer=model_tokenizer, block_size=block_size)
    fold_output_dir = os.path.join(output_dir, f'fold{fold_index}')
    os.makedirs(fold_output_dir, exist_ok=True)
    token_score_path = os.path.join(fold_output_dir, 'token_scores.json')
    with open(token_score_path, 'w', encoding='utf-8') as f:
        json.dump(token_scores, f, indent=2, ensure_ascii=False)
    save_jsonl(attach_line_weights(train_data, token_scores), os.path.join(fold_output_dir, 'train.jsonl'))
    save_jsonl(attach_line_weights(val_data, token_scores), os.path.join(fold_output_dir, 'val.jsonl'))
    save_jsonl(attach_line_weights(test_data, token_scores), os.path.join(fold_output_dir, 'test.jsonl'))
    print(f'Fold {fold_index}: modified lines={total_modified_lines}, non-modified lines={total_non_modified_lines}, tokens={len(token_scores)}')
    print(f'Fold {fold_index}: saved to {fold_output_dir}')
SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = '../models/unixcoder-base-nine'

def relative_path(value):
    value = str(value)
    if not value or Path(value).is_absolute() or PureWindowsPath(value).drive or PureWindowsPath(value).root or value.startswith('~'):
        raise ValueError(f'Expected a relative path from scripts/: {value!r}')
    return os.path.normpath(value)
BLOCK_SIZE = 512
NUM_FOLDS = 5

def build_dataset_jobs():
    return [{'dataset_name': 'bigvul', 'data_location': os.path.join('.', 'data', 'bigvul'), 'output_dir': os.path.join('.', 'data', 'bigvul', 'sllrr_sum')}, {'dataset_name': 'megavul/java', 'data_location': os.path.join('.', 'data', 'megavul', 'java'), 'output_dir': os.path.join('.', 'data', 'megavul', 'java', 'sllrr_sum')}, {'dataset_name': 'megavul/c_cpp', 'data_location': os.path.join('.', 'data', 'megavul', 'c_cpp'), 'output_dir': os.path.join('.', 'data', 'megavul', 'c_cpp', 'sllrr_sum')}]

def main():
    os.chdir(SCRIPT_DIR)
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['all', 'bigvul', 'megavul_java', 'megavul_c_cpp'], default='all')
    parser.add_argument('--tokenizer_name', default=MODEL_PATH)
    parser.add_argument('--block_size', type=int, default=BLOCK_SIZE)
    parser.add_argument('--folds', default='1,2,3,4,5')
    args = parser.parse_args()
    if args.block_size < 3:
        parser.error('block_size must be >=3')
    try:
        folds = [int(f.strip()) for f in args.folds.split(',')]
    except ValueError:
        parser.error('folds must be comma-separated positive integers')
    if not folds or len(folds) != len(set(folds)) or min(folds) < 1:
        parser.error('folds must be unique positive integers')
    tokenizer_name = relative_path(args.tokenizer_name)
    if not Path(tokenizer_name).is_dir():
        raise FileNotFoundError(f'Local tokenizer directory not found: {tokenizer_name}')
    model_tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, local_files_only=True)
    for job in build_dataset_jobs():
        tag = job['dataset_name'].replace('/', '_')
        if args.dataset not in ('all', tag):
            continue
        print(f'Dataset: {tag}')
        for fold in folds:
            process_fold(fold, job['data_location'], job['output_dir'], model_tokenizer, args.block_size)
if __name__ == '__main__':
    main()
