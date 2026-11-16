import argparse
import difflib
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path, PureWindowsPath
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from transformers import AutoTokenizer
SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = '../models/unixcoder-base-nine'

def relative_path(value):
    value = str(value)
    if not value or Path(value).is_absolute() or PureWindowsPath(value).drive or PureWindowsPath(value).root or value.startswith('~'):
        raise ValueError(f'Expected a relative path from scripts/: {value!r}')
    return os.path.normpath(value)
PROJECT_ROOT = Path('..')
BIGVUL_DATASET_PATH = PROJECT_ROOT / 'dataset' / 'bigvul' / 'MSR_data_cleaned.json'
BIGVUL_OUTPUT_DIR = Path('data') / 'bigvul'
MEGAVUL_DATASET_ROOT = PROJECT_ROOT / 'dataset' / 'megavul'
OUTPUT_ROOT = Path('data') / 'megavul'
LANGUAGE_CONFIG = {'java': {'input': MEGAVUL_DATASET_ROOT / 'java' / 'megavul.json', 'output': OUTPUT_ROOT / 'java'}, 'c_cpp': {'input': MEGAVUL_DATASET_ROOT / 'c_cpp' / 'megavul.json', 'output': OUTPUT_ROOT / 'c_cpp'}}

def parse_args():
    parser = argparse.ArgumentParser(description='Preprocess BigVul and MegaVul with UniXcoder.')
    parser.add_argument('--dataset', choices=['all', 'bigvul', 'megavul', 'megavul_java', 'megavul_c_cpp'], default='all', help='Default: BigVul plus both MegaVul languages.')
    parser.add_argument('--language', choices=['all', 'java', 'c_cpp'], default='all', help='Language selection for --dataset all or megavul.')
    parser.add_argument('--tokenizer_name', default=None, help='Relative local UniXcoder path from scripts/; default ../models/unixcoder-base-nine.')
    parser.add_argument('--min_cwe_count', type=int, default=20)
    parser.add_argument('--n_splits', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--align_existing', action='store_true',
                        help='Copy existing *_unix_512.jsonl to corresponding unsuffixed files; keep existing folds, Unix-512 and Unix-1024 files unchanged.')
    args = parser.parse_args()
    if args.min_cwe_count < 1 or args.n_splits < 2:
        parser.error('min_cwe_count must be >=1; n_splits must be >=2')
    return args

def resolve_tokenizer_name(tokenizer_name):
    path = relative_path(tokenizer_name or MODEL_PATH)
    if not Path(path).is_dir():
        raise FileNotFoundError(f'Local tokenizer directory not found: {path}')
    return path

def is_vulnerable(value):
    if value is True:
        return True
    if isinstance(value, int):
        return value == 1
    if isinstance(value, str):
        return value.strip().lower() in {'1', 'true', 'yes'}
    return False

def normalize_cwe_label(label):
    label = str(label).strip()
    if not label:
        return None
    generic_labels = {'cwe-other', 'nvd-cwe-other', 'nvd-cwe-noinfo', 'other', 'others'}
    if label.lower() in generic_labels:
        return 'others'
    return label

def normalize_cwe_ids(value):
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    normalized = []
    seen = set()
    for item in value:
        if item is None:
            continue
        item = normalize_cwe_label(item)
        if item is None:
            continue
        if item not in seen:
            seen.add(item)
            normalized.append(item)
    return normalized

def make_function_group_id(entry, func_before):
    identity = '\n'.join([str(entry.get('repo_name', '') or ''), str(entry.get('file_path', '') or ''), str(entry.get('func_name', '') or ''), str(entry.get('parameter_list_signature_before', '') or ''), func_before])
    return hashlib.sha256(identity.encode('utf-8')).hexdigest()

def write_jsonl(data, file_path):
    with open(file_path, 'w', encoding='utf-8') as f:
        for entry in data:
            json.dump(entry, f)
            f.write('\n')

def load_jsonl(file_path):
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data

def strip_internal_fields(entry):
    return {k: v for (k, v) in entry.items() if not k.startswith('__')}

def build_single_cwe_records(raw_data):
    grouped_records = defaultdict(list)
    groups_with_multi_cwe = set()
    for entry in raw_data:
        if not is_vulnerable(entry.get('is_vul')):
            continue
        func_before = entry.get('func_before', '') or ''
        func_after = entry.get('func', entry.get('func_after', '')) or ''
        if not func_before.strip() or not func_after.strip():
            continue
        group_id = make_function_group_id(entry, func_before)
        cwe_ids = normalize_cwe_ids(entry.get('cwe_ids'))
        if len(cwe_ids) > 1:
            groups_with_multi_cwe.add(group_id)
            continue
        if len(cwe_ids) == 0:
            cwe_id = 'others'
        else:
            cwe_id = cwe_ids[0]
        grouped_records[group_id].append({'func_before': func_before, 'func_after': func_after, 'CWE ID': cwe_id, '__group_id': group_id})
    groups_with_conflicting_labels = set()
    for (group_id, records) in grouped_records.items():
        labels = {record['CWE ID'] for record in records}
        if len(labels) > 1:
            groups_with_conflicting_labels.add(group_id)
    ambiguous_groups = groups_with_multi_cwe | groups_with_conflicting_labels
    output = []
    for (group_id, records) in grouped_records.items():
        if group_id in ambiguous_groups:
            continue
        output.extend(records)
    return output

def find_lines_with_char_positions(func_code, fixed_func):
    func_code_lines = func_code.splitlines(keepends=True)
    fixed_func_lines = fixed_func.splitlines(keepends=True)
    differ = difflib.Differ()
    diff = list(differ.compare(func_code_lines, fixed_func_lines))
    func_code_index = 0
    lines = []
    for line in diff:
        if line.startswith('- '):
            deleted_line_text = line[2:]
            if deleted_line_text.strip():
                if func_code_index not in lines:
                    lines.append(func_code_index)
            func_code_index += 1
        elif line.startswith('  '):
            func_code_index += 1
    return lines

def build_group_index(data):
    group_to_indices = defaultdict(list)
    group_to_label = {}
    for (idx, entry) in enumerate(data):
        group_id = entry['__group_id']
        label = entry['CWE ID']
        if group_id in group_to_label and group_to_label[group_id] != label:
            raise ValueError(f'Group {group_id} has conflicting labels: {group_to_label[group_id]} vs {label}')
        group_to_label[group_id] = label
        group_to_indices[group_id].append(idx)
    group_ids = list(group_to_indices.keys())
    group_labels = [group_to_label[group_id] for group_id in group_ids]
    return (group_ids, group_labels, group_to_indices)

def filter_classes_for_group_split(data, n_splits=5):
    (_, group_labels, _) = build_group_index(data)
    unique_group_counts = Counter(group_labels)
    min_required_groups = 2 * n_splits
    removed = {label: count for (label, count) in unique_group_counts.items() if count < min_required_groups}
    kept_labels = set(unique_group_counts) - set(removed)
    filtered = [entry for entry in data if entry['CWE ID'] in kept_labels]
    return filtered

def create_stratified_group_splits(data, k=5, seed=42):
    (group_ids, group_labels, group_to_indices) = build_group_index(data)
    group_label_counts = Counter(group_labels)
    too_small = {label: count for (label, count) in group_label_counts.items() if count < k}
    if too_small:
        raise ValueError(f'Some CWE classes contain fewer unique function groups than the requested {k} folds: {too_small}')
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    splits = []
    for (train_group_idx, holdout_group_idx) in skf.split(group_ids, group_labels):
        train_group_ids = [group_ids[i] for i in train_group_idx]
        holdout_group_ids = [group_ids[i] for i in holdout_group_idx]
        train_data = []
        holdout_data = []
        for group_id in train_group_ids:
            train_data.extend((data[i] for i in group_to_indices[group_id]))
        for group_id in holdout_group_ids:
            holdout_data.extend((data[i] for i in group_to_indices[group_id]))
        splits.append((train_data, holdout_data))
    return splits

def split_holdout_to_eval_and_test(holdout_data, split_ratio=0.5, seed=42):
    (group_ids, group_labels, group_to_indices) = build_group_index(holdout_data)
    holdout_label_counts = Counter(group_labels)
    too_small = {label: count for (label, count) in holdout_label_counts.items() if count < 2}
    if too_small:
        raise ValueError(f'A holdout fold contains fewer than 2 unique function groups for some CWE classes, so stratified validation/test splitting is impossible: {too_small}')
    sss = StratifiedShuffleSplit(n_splits=1, test_size=split_ratio, random_state=seed)
    eval_data = []
    test_data = []
    for (eval_group_idx, test_group_idx) in sss.split(group_ids, group_labels):
        eval_group_ids = [group_ids[i] for i in eval_group_idx]
        test_group_ids = [group_ids[i] for i in test_group_idx]
        for group_id in eval_group_ids:
            eval_data.extend((holdout_data[i] for i in group_to_indices[group_id]))
        for group_id in test_group_ids:
            test_data.extend((holdout_data[i] for i in group_to_indices[group_id]))
    return (eval_data, test_data)

def assert_no_group_leakage(train_data, val_data, test_data):
    train_groups = {entry['__group_id'] for entry in train_data}
    val_groups = {entry['__group_id'] for entry in val_data}
    test_groups = {entry['__group_id'] for entry in test_data}
    if train_groups & val_groups:
        raise RuntimeError('Function-group leakage detected between train and validation.')
    if train_groups & test_groups:
        raise RuntimeError('Function-group leakage detected between train and test.')
    if val_groups & test_groups:
        raise RuntimeError('Function-group leakage detected between validation and test.')

def save_split_jsonl(data, file_path):
    with open(file_path, 'w', encoding='utf-8') as f:
        for entry in data:
            json.dump(strip_internal_fields(entry), f)
            f.write('\n')

def convert_examples_to_features(input_file, output_file, tokenizer, token_limit=512):
    kept = 0
    with open(output_file, 'w', encoding='utf-8') as output_f:
        with open(input_file, 'r', encoding='utf-8') as input_f:
            for line in input_f:
                json_obj = json.loads(line)
                code = json_obj.get('func_before', '')
                line_info = json_obj.get('lines_ground_truth', [])
                lines = code.splitlines()
                if -1 in line_info:
                    continue
                sparse_matrix = [1 if x in line_info else 0 for x in range(len(lines))][:token_limit]
                sparse_matrix += [-1] * (token_limit - len(sparse_matrix))
                code_tokens = []
                for (ind, code_line) in enumerate(lines):
                    line_token = tokenizer.tokenize(code_line + '\n')
                    if len(code_tokens) + len(line_token) <= token_limit - 2:
                        code_tokens.extend(line_token)
                    else:
                        for i in range(ind, len(sparse_matrix)):
                            sparse_matrix[i] = -1
                        break
                if 1 not in sparse_matrix:
                    continue
                kept += 1
                output_f.write(json.dumps(json_obj) + '\n')
    return kept

def atomic_copy(source, destination):
    payload = Path(source).read_bytes()
    destination = Path(destination)
    pending = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=destination.name + '.', suffix='.tmp', delete=False) as stream:
            pending = Path(stream.name)
            stream.write(payload)
        os.replace(pending, destination)
    finally:
        if pending is not None and pending.exists():
            pending.unlink()

def align_existing_files(jobs, n_splits=5):
    pairs = []
    counts = {}
    for dataset, output_dir in jobs:
        for fold in range(1, n_splits + 1):
            split_counts = {}
            for split in ('train', 'val', 'test'):
                source = output_dir / f'CWE_{split}{fold}_unix_512.jsonl'
                destination = output_dir / f'CWE_{split}{fold}.jsonl'
                rows = load_jsonl(source)
                if not rows:
                    raise ValueError(f'Empty Unix-512 reference: {source}')
                if any(not isinstance(row, dict) or not isinstance(row.get('func_before'), str)
                       or not row.get('CWE ID') or not isinstance(row.get('lines_ground_truth'), list)
                       for row in rows):
                    raise ValueError(f'Invalid Unix-512 reference: {source}')
                pairs.append((source, destination))
                split_counts[split] = len(rows)
            counts[dataset, fold] = split_counts
    for source, destination in pairs:
        atomic_copy(source, destination)
    for (dataset, fold), sizes in counts.items():
        print(f'{dataset} Fold {fold}: train={sizes["train"]}, val={sizes["val"]}, test={sizes["test"]}; raw=unix_512')

def finalize_split_files(output_dir, tokenizer, n_splits, dataset):
    for fold in range(1, n_splits + 1):
        for split in ('test', 'val', 'train'):
            source = output_dir / f'CWE_{split}{fold}.jsonl'
            for limit in (1024, 512):
                convert_examples_to_features(source, output_dir / f'CWE_{split}{fold}_unix_{limit}.jsonl', tokenizer, limit)
    align_existing_files([(dataset, output_dir)], n_splits)

def preprocess_language(language, tokenizer, min_cwe_count=20, n_splits=5, seed=42):
    input_path = LANGUAGE_CONFIG[language]['input']
    output_dir = LANGUAGE_CONFIG[language]['output']
    output_dir.mkdir(parents=True, exist_ok=True)
    if not input_path.exists():
        raise FileNotFoundError(f'MegaVul input file not found: {input_path}')
    filtering1_path = output_dir / 'megavul_filtering1.jsonl'
    filtering2_path = output_dir / 'megavul_filtering2.jsonl'
    filtering3_path = output_dir / 'megavul_filtering3.jsonl'
    filtering4_path = output_dir / 'megavul_filtering4.jsonl'
    filtering5_path = output_dir / 'megavul_filtering5.jsonl'
    print(f'Preprocessing MegaVul language: {language}')
    with open(input_path, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    if not isinstance(raw_data, list):
        raise ValueError(f'Expected MegaVul JSON root to be a list, got {type(raw_data).__name__}')
    filtering1_data = build_single_cwe_records(raw_data)
    write_jsonl(filtering1_data, filtering1_path)
    data = load_jsonl(filtering1_path)
    cwe_counts = Counter((entry['CWE ID'] for entry in data))
    filtering2_data = [entry for entry in data if cwe_counts[entry['CWE ID']] >= min_cwe_count]
    write_jsonl(filtering2_data, filtering2_path)
    data = load_jsonl(filtering2_path)
    filtering3_data = [entry for entry in data if entry.get('func_before') != entry.get('func_after')]
    write_jsonl(filtering3_data, filtering3_path)
    data = load_jsonl(filtering3_path)
    filtering4_data = []
    for entry in data:
        func_before = entry['func_before']
        func_after = entry['func_after']
        lines_ground_truth = find_lines_with_char_positions(func_before, func_after)
        entry['lines_ground_truth'] = lines_ground_truth
        if lines_ground_truth:
            filtering4_data.append(entry)
    write_jsonl(filtering4_data, filtering4_path)
    splitting_data = filter_classes_for_group_split(filtering4_data, n_splits=n_splits)
    write_jsonl(splitting_data, filtering5_path)
    splits = create_stratified_group_splits(splitting_data, k=n_splits, seed=seed)
    for fold_idx in range(n_splits):
        (train_data, holdout_data) = splits[fold_idx]
        (eval_data, test_data) = split_holdout_to_eval_and_test(holdout_data, split_ratio=0.5, seed=seed)
        assert_no_group_leakage(train_data, eval_data, test_data)
        train_file = output_dir / f'CWE_train{fold_idx + 1}.jsonl'
        val_file = output_dir / f'CWE_val{fold_idx + 1}.jsonl'
        test_file = output_dir / f'CWE_test{fold_idx + 1}.jsonl'
        save_split_jsonl(train_data, train_file)
        save_split_jsonl(eval_data, val_file)
        save_split_jsonl(test_data, test_file)
    finalize_split_files(output_dir, tokenizer, n_splits, f'MegaVul-{language}')

def create_bigvul_splits(file_path, k=5, seed=42):
    data = load_jsonl(file_path)
    labels = [entry['CWE ID'] for entry in data]
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return [([data[i] for i in train_idx], [data[i] for i in holdout_idx]) for (train_idx, holdout_idx) in skf.split(data, labels)]

def split_bigvul_holdout(holdout_data, split_ratio=0.5, seed=42):
    labels = [entry['CWE ID'] for entry in holdout_data]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=split_ratio, random_state=seed)
    for (eval_idx, test_idx) in sss.split(holdout_data, labels):
        return ([holdout_data[i] for i in eval_idx], [holdout_data[i] for i in test_idx])

def preprocess_bigvul(tokenizer, min_cwe_count=20, n_splits=5, seed=42):
    output_dir = BIGVUL_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f'Preprocessing BigVul: {BIGVUL_DATASET_PATH}')
    with open(BIGVUL_DATASET_PATH, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    stage1 = [{'func_before': entry.get('func_before', ''), 'func_after': entry.get('func_after', ''), 'CWE ID': entry['CWE ID']} for entry in raw_data.values() if 'CWE ID' in entry and entry.get('vul') == '1']
    write_jsonl(stage1, output_dir / 'MSR_filtering1.jsonl')
    counts = Counter((entry['CWE ID'] for entry in stage1))
    stage2 = [entry for entry in stage1 if counts[entry['CWE ID']] >= min_cwe_count]
    write_jsonl(stage2, output_dir / 'MSR_filtering2.jsonl')
    stage3 = [entry for entry in stage2 if entry.get('func_before') != entry.get('func_after')]
    write_jsonl(stage3, output_dir / 'MSR_filtering3.jsonl')
    stage4 = []
    for entry in stage3:
        entry['lines_ground_truth'] = find_lines_with_char_positions(entry['func_before'], entry['func_after'])
        if entry['CWE ID'] == '':
            entry['CWE ID'] = 'others'
        if entry['lines_ground_truth']:
            stage4.append(entry)
    final_path = output_dir / 'MSR_filtering4.jsonl'
    write_jsonl(stage4, final_path)
    splits = create_bigvul_splits(final_path, k=n_splits, seed=seed)
    for (fold, (train, holdout)) in enumerate(splits, 1):
        (val, test) = split_bigvul_holdout(holdout, split_ratio=0.5, seed=seed)
        for (name, records) in (('train', train), ('val', val), ('test', test)):
            write_jsonl(records, output_dir / f'CWE_{name}{fold}.jsonl')
    finalize_split_files(output_dir, tokenizer, n_splits, 'BigVul')

def main():
    os.chdir(SCRIPT_DIR)
    args = parse_args()
    if args.dataset in ('all', 'megavul'):
        languages = ['java', 'c_cpp'] if args.language == 'all' else [args.language]
    elif args.dataset == 'megavul_java':
        languages = ['java']
    elif args.dataset == 'megavul_c_cpp':
        languages = ['c_cpp']
    else:
        languages = []
    if args.align_existing:
        jobs = [('BigVul', BIGVUL_OUTPUT_DIR)] if args.dataset in ('all', 'bigvul') else []
        jobs += [(f'MegaVul-{language}', LANGUAGE_CONFIG[language]['output']) for language in languages]
        align_existing_files(jobs, args.n_splits)
        return
    tokenizer_name = resolve_tokenizer_name(args.tokenizer_name)
    print(f'Loading UniXcoder tokenizer from: {tokenizer_name}')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, local_files_only=True)
    if args.dataset in ('all', 'bigvul'):
        preprocess_bigvul(tokenizer, args.min_cwe_count, args.n_splits, args.seed)
    for language in languages:
        preprocess_language(language, tokenizer, args.min_cwe_count, args.n_splits, args.seed)
if __name__ == '__main__':
    main()
