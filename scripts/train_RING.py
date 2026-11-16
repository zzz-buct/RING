from __future__ import absolute_import, division, print_function
import argparse
import csv
import json
import logging
import math
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler
from tqdm import tqdm
from transformers import RobertaConfig, RobertaModel, RobertaTokenizer, get_linear_schedule_with_warmup
logger = logging.getLogger(__name__)
SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = '../models/unixcoder-base-nine'

def relative_path(value):
    value = str(value)
    if not value or Path(value).is_absolute() or PureWindowsPath(value).drive or PureWindowsPath(value).root or value.startswith('~'):
        raise ValueError(f'Expected a relative path from scripts/: {value!r}')
    return os.path.normpath(value)
BIGVUL_CWE_LABELS = ['CWE-119', 'others', 'CWE-20', 'CWE-399', 'CWE-125', 'CWE-264', 'CWE-200', 'CWE-189', 'CWE-416', 'CWE-190', 'CWE-362', 'CWE-476', 'CWE-787', 'CWE-284', 'CWE-254', 'CWE-310', 'CWE-415', 'CWE-732', 'CWE-404', 'CWE-19', 'CWE-79', 'CWE-59', 'CWE-17', 'CWE-400', 'CWE-772', 'CWE-269', 'CWE-22', 'CWE-835', 'CWE-369', 'CWE-18', 'CWE-287', 'CWE-285', 'CWE-704', 'CWE-617', 'CWE-134', 'CWE-358']
CWE_LABELS = list(BIGVUL_CWE_LABELS)
LABEL2ID = {label: idx for (idx, label) in enumerate(CWE_LABELS)}
OTHER_GROUP_NAME = 'others'
GROUP_META: Dict[str, Any] = {}
GROUP_NAMES: List[str] = []
GROUP2ID: Dict[str, int] = {}
CWE_TO_GROUP: Dict[str, str] = {}
CWE_LABEL_ID_TO_GROUP_ID: List[int] = []

def normalize_cwe_id(x: Any) -> Optional[str]:
    if x is None:
        return None
    if isinstance(x, list):
        if not x:
            return None
        x = x[0]
    x = str(x).strip()
    if not x:
        return None
    if x.lower() in {'nan', 'none', 'null'}:
        return None
    if x.lower() in {'others', 'other', 'cwe-other', 'nvd-cwe-other', 'nvd-cwe-noinfo'}:
        return 'others'
    if re.fullmatch('\\d+', x):
        return f'CWE-{int(x)}'
    m = re.search('CWE[-_ ]?(\\d+)', x, flags=re.IGNORECASE)
    if m:
        return f'CWE-{int(m.group(1))}'
    return x

def cwe_sort_key(x: str):
    if x == 'others':
        return (0, -1, x)
    m = re.match('CWE-(\\d+)$', x)
    if m:
        return (0, int(m.group(1)), x)
    return (1, 10 ** 9, x)

def read_csv_dict_rows_with_encoding_fallback(csv_path: str) -> Tuple[List[Dict[str, str]], str]:
    encodings = ['utf-8-sig', 'utf-8', 'gb18030', 'gbk', 'cp1252', 'latin1']
    last_error = None
    for enc in encodings:
        try:
            with open(csv_path, 'r', encoding=enc, newline='') as f:
                reader = csv.DictReader(f)
                rows = [dict(row) for row in reader]
            return (rows, enc)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise RuntimeError(f'Cannot decode {csv_path} with encodings {encodings}; last_error={last_error}')

def parse_view1000_parent_entries(related_text: str) -> List[Tuple[str, bool]]:
    related_text = str(related_text or '')
    parents: List[Tuple[str, bool]] = []
    for seg in related_text.split('::'):
        seg = seg.strip()
        if not seg:
            continue
        if 'NATURE:ChildOf' not in seg:
            continue
        if 'VIEW ID:1000' not in seg:
            continue
        m = re.search('CWE\\s*ID\\s*:\\s*(\\d+)', seg, flags=re.IGNORECASE)
        if not m:
            continue
        parent = normalize_cwe_id(m.group(1))
        is_primary = bool(re.search('ORDINAL\\s*:\\s*Primary', seg, flags=re.IGNORECASE))
        if parent:
            parents.append((parent, is_primary))
    merged: Dict[str, bool] = {}
    for (parent, is_primary) in parents:
        merged[parent] = bool(merged.get(parent, False) or is_primary)
    return sorted(merged.items(), key=lambda x: (not x[1], cwe_sort_key(x[0])))

def load_cwe1000_depth_taxonomy(csv_path: str, root_id: str='CWE-1000') -> Dict[str, Any]:
    csv_path = relative_path(csv_path)
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f'CWE-1000 CSV not found: {csv_path}')
    (rows, encoding) = read_csv_dict_rows_with_encoding_fallback(csv_path)
    cwe_info: Dict[str, Dict[str, Any]] = {}
    raw_parent_map: Dict[str, List[str]] = defaultdict(list)
    raw_primary_parent_map: Dict[str, List[str]] = defaultdict(list)
    for row in rows:
        cwe_id = normalize_cwe_id(row.get('CWE-ID', row.get('CWE ID', row.get('ID', ''))))
        if not cwe_id:
            continue
        cwe_info[cwe_id] = {'id': cwe_id, 'name': str(row.get('Name', '') or '').strip()}
        for (parent, is_primary) in parse_view1000_parent_entries(row.get('Related Weaknesses', '')):
            raw_parent_map[cwe_id].append(parent)
            if is_primary:
                raw_primary_parent_map[cwe_id].append(parent)
    if root_id not in cwe_info:
        cwe_info[root_id] = {'id': root_id, 'name': 'CWE-1000 View Root'}
    canonical_parent: Dict[str, Optional[str]] = {root_id: None}
    for child in sorted([x for x in cwe_info if x != root_id], key=cwe_sort_key):
        primary = [p for p in raw_primary_parent_map.get(child, []) if p in cwe_info and p != child]
        all_parents = [p for p in raw_parent_map.get(child, []) if p in cwe_info and p != child]
        if primary:
            parent = sorted(set(primary), key=cwe_sort_key)[0]
        elif all_parents:
            parent = sorted(set(all_parents), key=cwe_sort_key)[0]
        else:
            parent = root_id
        canonical_parent[child] = parent

    def creates_cycle(node: str, parent: Optional[str]) -> bool:
        seen = {node}
        cur = parent
        while cur is not None:
            if cur in seen:
                return True
            seen.add(cur)
            cur = canonical_parent.get(cur)
        return False
    for child in sorted([x for x in cwe_info if x != root_id], key=cwe_sort_key):
        if creates_cycle(child, canonical_parent.get(child)):
            canonical_parent[child] = root_id
    child_map: Dict[str, List[str]] = defaultdict(list)
    for (child, parent) in canonical_parent.items():
        if parent is not None:
            child_map[parent].append(child)
    for parent in list(child_map.keys()):
        child_map[parent] = sorted(set(child_map[parent]), key=cwe_sort_key)
    depths: Dict[str, int] = {root_id: 0}
    queue = [root_id]
    while queue:
        node = queue.pop(0)
        for child in child_map.get(node, []):
            depths[child] = depths[node] + 1
            queue.append(child)
    return {'csv_path': csv_path, 'csv_encoding': encoding, 'root_id': root_id, 'cwe_info': cwe_info, 'canonical_parent': canonical_parent, 'child_map': dict(child_map), 'depths': depths}

def cwe1000_path_to_root(cwe_id: str, taxonomy: Dict[str, Any]) -> List[str]:
    root_id = taxonomy['root_id']
    if cwe_id not in taxonomy['cwe_info']:
        return []
    path: List[str] = []
    seen = set()
    cur: Optional[str] = cwe_id
    while cur is not None and cur not in seen:
        seen.add(cur)
        path.append(cur)
        if cur == root_id:
            break
        cur = taxonomy['canonical_parent'].get(cur)
    if path and path[-1] != root_id:
        path.append(root_id)
    return path

def cwe1000_ancestor_at_depth(cwe_id: str, target_depth: int, taxonomy: Dict[str, Any]) -> Optional[str]:
    path = cwe1000_path_to_root(cwe_id, taxonomy)
    if not path:
        return None
    depths = taxonomy['depths']
    exact = [node for node in path if int(depths.get(node, -1)) == int(target_depth)]
    if exact:
        return exact[0]
    cwe_depth = int(depths.get(cwe_id, -1))
    if 0 <= cwe_depth < target_depth:
        return cwe_id
    return None

def make_group_name(group_node: str, taxonomy: Dict[str, Any]) -> str:
    if group_node == OTHER_GROUP_NAME:
        return OTHER_GROUP_NAME
    info = taxonomy['cwe_info'].get(group_node, {})
    name = str(info.get('name', '') or '').strip()
    if name:
        return f'{group_node}: {name}'
    return group_node

def set_cwe_label_space(labels: List[str]):
    global CWE_LABELS, LABEL2ID
    normalized = []
    seen = set()
    for label in labels:
        label = normalize_cwe_id(label)
        if label is None or label in seen:
            continue
        seen.add(label)
        normalized.append(label)
    if not normalized:
        raise ValueError('No valid CWE labels were found.')
    CWE_LABELS = normalized
    LABEL2ID = {label: idx for (idx, label) in enumerate(CWE_LABELS)}

def discover_cwe_labels_from_training_folds(weighted_location: str, folds: List[str]) -> List[str]:
    labels = set()
    for fold in folds:
        train_path = os.path.join(weighted_location, f'fold{fold}', 'train.jsonl')
        if not os.path.exists(train_path):
            raise FileNotFoundError(f'Training file not found: {train_path}')
        with open(train_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                js = json.loads(line)
                label = normalize_cwe_id(js.get('CWE ID'))
                if label is not None:
                    labels.add(label)
    return sorted(labels, key=cwe_sort_key)

def validate_weighted_data_labels(weighted_location: str, folds: List[str]):
    unknown = set()
    for fold in folds:
        for split in ('train', 'val', 'test'):
            file_path = os.path.join(weighted_location, f'fold{fold}', f'{split}.jsonl')
            if not os.path.exists(file_path):
                raise FileNotFoundError(f'Input file not found: {file_path}')
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    js = json.loads(line)
                    label = normalize_cwe_id(js.get('CWE ID'))
                    if label not in LABEL2ID:
                        unknown.add(str(label))
    if unknown:
        raise ValueError('Unknown CWE labels found in weighted data: ' + ', '.join(sorted(unknown)))

def normalize_megavul_language(language: str) -> str:
    language = str(language).strip().lower()
    if language == 'java':
        return 'java'
    if language in {'c', 'cpp', 'c_cpp', 'c-cpp', 'c/c++'}:
        return 'c_cpp'
    raise ValueError(f'Unsupported MegaVul language: {language}')

def configure_dataset_paths(args):
    script_dir = Path('.')
    if args.dataset == 'bigvul':
        args.language = None
        dataset_tag = 'bigvul'
        default_weighted = script_dir / 'data' / 'bigvul' / 'sllrr_sum'
    else:
        args.language = normalize_megavul_language(args.language)
        dataset_tag = f'megavul_{args.language}'
        default_weighted = script_dir / 'data' / 'megavul' / args.language / 'sllrr_sum'
    if args.weighted_location is None:
        args.weighted_location = str(default_weighted)
    if args.output_dir is None:
        args.output_dir = str(script_dir / 'outputs' / f'sllrr_sum_CWE_cwe1000_depth1_{dataset_tag}_unix_{args.block_size}')
    if args.cwe_csv_path is None:
        args.cwe_csv_path = str(script_dir / 'cwe_1000' / '1000.csv')
    if args.tokenizer_name is None:
        args.tokenizer_name = args.model_name_or_path

def initialize_group_metadata(args):
    global GROUP_META, GROUP_NAMES, GROUP2ID
    global CWE_TO_GROUP, CWE_LABEL_ID_TO_GROUP_ID
    taxonomy = load_cwe1000_depth_taxonomy(args.cwe_csv_path, root_id=args.cwe1000_root_id)
    cwe_to_group: Dict[str, str] = {}
    cwe_to_group_node: Dict[str, str] = {}
    group_to_cwe_labels: Dict[str, List[str]] = defaultdict(list)
    missing = []
    for cwe in CWE_LABELS:
        if cwe == 'others':
            group_node = OTHER_GROUP_NAME
        elif cwe not in taxonomy['cwe_info']:
            group_node = OTHER_GROUP_NAME
            missing.append(cwe)
        else:
            group_node = cwe1000_ancestor_at_depth(cwe, args.cwe1000_group_depth, taxonomy)
            if group_node is None:
                group_node = OTHER_GROUP_NAME
                missing.append(cwe)
        group_name = make_group_name(group_node, taxonomy)
        cwe_to_group[cwe] = group_name
        cwe_to_group_node[cwe] = group_node
        group_to_cwe_labels[group_name].append(cwe)
    group_names = sorted(group_to_cwe_labels.keys(), key=lambda g: (g == OTHER_GROUP_NAME, cwe_sort_key(cwe_to_group_node[group_to_cwe_labels[g][0]])))
    group2id = {g: i for (i, g) in enumerate(group_names)}
    cwe_label_id_to_group_id = [group2id[cwe_to_group[cwe]] for cwe in CWE_LABELS]
    GROUP_META = {'taxonomy_csv_path': taxonomy['csv_path'], 'taxonomy_csv_encoding': taxonomy['csv_encoding'], 'grouping_strategy': f'cwe1000_depth{args.cwe1000_group_depth}_grouping', 'group_names': group_names, 'group2id': group2id, 'cwe_to_group': cwe_to_group, 'cwe_to_group_node': cwe_to_group_node, 'group_to_cwe_labels': {g: sorted(v, key=cwe_sort_key) for (g, v) in group_to_cwe_labels.items()}, 'cwe_label_id_to_group_id': cwe_label_id_to_group_id, 'missing_cwes': missing}
    GROUP_NAMES = group_names
    GROUP2ID = group2id
    CWE_TO_GROUP = cwe_to_group
    CWE_LABEL_ID_TO_GROUP_ID = cwe_label_id_to_group_id
    if missing:
        logger.warning("CWE labels mapped to '%s' because they are missing/unresolved in CWE-1000 CSV: %s", OTHER_GROUP_NAME, missing)

class HierarchicalSLLRRSumModel(nn.Module):

    def __init__(self, encoder, tokenizer, args, num_cwe_labels: int, num_group_labels: int):
        super().__init__()
        self.encoder = encoder
        self.config = encoder.config
        self.tokenizer = tokenizer
        self.args = args
        self.dropout = nn.Dropout(args.dropout_probability)
        self.cwe_classifier = nn.Linear(self.config.hidden_size, num_cwe_labels)
        self.group_classifier = nn.Linear(self.config.hidden_size, num_group_labels)

    def get_line_boundaries(self, input_ids, batch_idx):
        line_boundaries = []
        current_start = 0
        for (pos, token_id) in enumerate(input_ids[batch_idx]):
            token = self.tokenizer.convert_ids_to_tokens([token_id.item()])[0]
            if token == self.tokenizer.sep_token or token == self.tokenizer.pad_token:
                if current_start < pos:
                    line_boundaries.append((current_start, pos))
                break
            if '\n' in token or token == '<EOL>' or token.startswith('Ċ'):
                line_boundaries.append((current_start, pos + 1))
                current_start = pos + 1
        return line_boundaries

    def pool_with_sllrr(self, hidden_states, input_ids, attention_mask, line_scores):
        (batch_size, seq_len, _) = hidden_states.shape
        token_weights = torch.ones((batch_size, seq_len), device=hidden_states.device, dtype=hidden_states.dtype)
        if line_scores is not None:
            for batch_idx in range(batch_size):
                line_boundaries = self.get_line_boundaries(input_ids, batch_idx)
                sample_line_scores = line_scores[batch_idx]
                for (line_idx, (start, end)) in enumerate(line_boundaries):
                    if line_idx >= len(sample_line_scores):
                        break
                    raw_line_score = float(sample_line_scores[line_idx])
                    token_weights[batch_idx, start:end] = 1.0 + self.args.sllrr_alpha * max(0.0, raw_line_score)
        token_weights = token_weights.masked_fill(~attention_mask.bool(), 0)
        attn_scores = torch.softmax(token_weights, dim=1).unsqueeze(-1)
        weighted_outputs = hidden_states * attn_scores
        pooled_output = weighted_outputs.sum(dim=1) / (attn_scores.sum(dim=1) + 1e-09)
        return pooled_output

    def forward(self, input_ids=None, attention_mask=None, line_scores=None):
        hidden_states = self.encoder(input_ids, attention_mask=attention_mask)[0]
        pooled_output = self.pool_with_sllrr(hidden_states, input_ids, attention_mask, line_scores)
        pooled_output = self.dropout(pooled_output)
        cwe_logits = self.cwe_classifier(pooled_output)
        group_logits = self.group_classifier(pooled_output)
        return (group_logits, cwe_logits)

class InputFeatures(object):

    def __init__(self, source_tokens, source_ids, source_mask, cwe_target, group_target, line_scores=None):
        self.source_tokens = source_tokens
        self.source_ids = source_ids
        self.source_mask = source_mask
        self.cwe_target = cwe_target
        self.group_target = group_target
        max_lines = 512
        if line_scores is not None:
            self.line_scores = list(line_scores[:max_lines]) + [0.0] * (max_lines - len(line_scores))
        else:
            self.line_scores = [0.0] * max_lines

def convert_examples_to_features(js, tokenizer, args):
    code = js['func_before']
    line_scores = js['line_weights']
    code_tokens = tokenizer.tokenize(code)[:args.block_size - 2]
    source_tokens = [tokenizer.cls_token] + code_tokens + [tokenizer.sep_token]
    source_ids = tokenizer.convert_tokens_to_ids(source_tokens)
    padding_length = args.block_size - len(source_ids)
    source_ids += [tokenizer.pad_token_id] * padding_length
    source_mask = [1 if token != tokenizer.pad_token_id else 0 for token in source_ids]
    cwe_id = normalize_cwe_id(js['CWE ID'])
    if cwe_id not in LABEL2ID:
        raise ValueError(f'Unknown CWE ID: {cwe_id}')
    cwe_target = LABEL2ID[cwe_id]
    group_target = GROUP2ID[CWE_TO_GROUP[cwe_id]]
    return InputFeatures(source_tokens=source_tokens, source_ids=source_ids, source_mask=source_mask, cwe_target=cwe_target, group_target=group_target, line_scores=line_scores)

class TextDataset(Dataset):

    def __init__(self, tokenizer, args, file_path):
        self.examples = []
        with open(file_path, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                js = json.loads(line)
                self.examples.append(convert_examples_to_features(js, tokenizer, args))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        e = self.examples[i]
        return (torch.tensor(e.source_ids, dtype=torch.long), torch.tensor(e.source_mask, dtype=torch.long), e.line_scores, torch.tensor(e.cwe_target, dtype=torch.long), torch.tensor(e.group_target, dtype=torch.long))

def collate_fn(batch):
    (input_ids, attention_mask, line_scores, cwe_labels, group_labels) = zip(*batch)
    return (torch.stack(input_ids), torch.stack(attention_mask), list(line_scores), torch.stack(cwe_labels), torch.stack(group_labels))

def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

def class_weights_from_dataset(dataset: Dataset, target_index: int, num_classes: int, strategy: str) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.float64)
    for i in range(len(dataset)):
        target = int(dataset[i][target_index].item())
        counts[target] += 1.0
    safe = np.maximum(counts, 1.0)
    if strategy == 'none':
        weights = np.ones_like(safe)
    elif strategy == 'inverse_freq':
        weights = 1.0 / safe
    elif strategy == 'sqrt_inverse_freq':
        weights = 1.0 / np.sqrt(safe)
    else:
        raise ValueError(f'Unknown class weight strategy: {strategy}')
    weights = weights / np.mean(weights)
    return torch.tensor(weights, dtype=torch.float)

def compute_loss(logits, labels, loss_type, weights=None):
    if loss_type == 'ce':
        return F.cross_entropy(logits, labels)
    if loss_type == 'weighted_ce':
        return F.cross_entropy(logits, labels, weight=weights.to(logits.device) if weights is not None else None)
    raise ValueError(f'Unknown loss type: {loss_type}')



def compute_metrics(cwe_logits, group_logits, cwe_labels, group_labels, args):
    cwe_preds = np.argmax(cwe_logits, axis=1)
    raw_cwe_preds = np.argmax(cwe_logits, axis=1)
    group_preds = np.argmax(group_logits, axis=1)
    result = {'accuracy': float(np.mean(cwe_preds == cwe_labels)), 'weighted_f1': float(f1_score(cwe_labels, cwe_preds, average='weighted', zero_division=0)), 'weighted_precision': float(precision_score(cwe_labels, cwe_preds, average='weighted', zero_division=0)), 'weighted_recall': float(recall_score(cwe_labels, cwe_preds, average='weighted', zero_division=0)), 'macro_f1': float(f1_score(cwe_labels, cwe_preds, average='macro', zero_division=0)), 'raw_cwe_weighted_f1': float(f1_score(cwe_labels, raw_cwe_preds, average='weighted', zero_division=0)), 'raw_cwe_macro_f1': float(f1_score(cwe_labels, raw_cwe_preds, average='macro', zero_division=0)), 'group_accuracy': float(np.mean(group_preds == group_labels)), 'group_weighted_precision': float(precision_score(group_labels, group_preds, average='weighted', zero_division=0)), 'group_weighted_recall': float(recall_score(group_labels, group_preds, average='weighted', zero_division=0)), 'group_weighted_f1': float(f1_score(group_labels, group_preds, average='weighted', zero_division=0)), 'group_macro_f1': float(f1_score(group_labels, group_preds, average='macro', zero_division=0))}
    return result

def evaluate(args, model, dataset, cwe_weights, group_weights, desc='eval'):
    dataloader = DataLoader(dataset, sampler=SequentialSampler(dataset), batch_size=args.eval_batch_size, num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn)
    model.eval()
    losses = []
    cwe_losses = []
    group_losses = []
    all_cwe_logits = []
    all_group_logits = []
    all_cwe_labels = []
    all_group_labels = []
    for batch in tqdm(dataloader, desc=desc, leave=False):
        inputs = batch[0].to(args.device)
        masks = batch[1].to(args.device)
        line_scores = batch[2]
        cwe_labels = batch[3].to(args.device)
        group_labels = batch[4].to(args.device)
        with torch.no_grad():
            (group_logits, cwe_logits) = model(inputs, attention_mask=masks, line_scores=line_scores)
            cwe_loss = compute_loss(cwe_logits, cwe_labels, args.cwe_loss_type, cwe_weights)
            group_loss = compute_loss(group_logits, group_labels, args.group_loss_type, group_weights)
            loss = args.cwe_loss_weight * cwe_loss + args.group_loss_weight * group_loss
        losses.append(loss.detach().cpu().item())
        cwe_losses.append(cwe_loss.detach().cpu().item())
        group_losses.append(group_loss.detach().cpu().item())
        all_cwe_logits.append(cwe_logits.detach().cpu().numpy())
        all_group_logits.append(group_logits.detach().cpu().numpy())
        all_cwe_labels.append(cwe_labels.detach().cpu().numpy())
        all_group_labels.append(group_labels.detach().cpu().numpy())
    cwe_logits = np.concatenate(all_cwe_logits, axis=0)
    group_logits = np.concatenate(all_group_logits, axis=0)
    cwe_labels = np.concatenate(all_cwe_labels, axis=0)
    group_labels = np.concatenate(all_group_labels, axis=0)
    result = compute_metrics(cwe_logits, group_logits, cwe_labels, group_labels, args)
    result['loss'] = float(np.mean(losses))
    result['cwe_loss'] = float(np.mean(cwe_losses))
    result['group_loss'] = float(np.mean(group_losses))
    return result

def save_checkpoint(args, model, tokenizer, fold_output_dir):
    checkpoint_dir = os.path.join(fold_output_dir, 'checkpoint-best-weighted-f1')
    os.makedirs(checkpoint_dir, exist_ok=True)
    model_to_save = model.module if hasattr(model, 'module') else model
    torch.save(model_to_save.state_dict(), os.path.join(checkpoint_dir, 'pytorch_model.bin'))
    tokenizer.save_pretrained(os.path.join(checkpoint_dir, 'tokenizer'))
    mapping = {'dataset': args.dataset, 'language': args.language, 'cwe_labels': CWE_LABELS, 'label2id': LABEL2ID, 'grouping_strategy': GROUP_META['grouping_strategy'], 'cwe1000_group_depth': args.cwe1000_group_depth, 'cwe_csv_path': GROUP_META['taxonomy_csv_path'], 'group_names': GROUP_NAMES, 'group2id': GROUP2ID, 'cwe_to_group': CWE_TO_GROUP, 'cwe_to_group_node': GROUP_META['cwe_to_group_node'], 'group_to_cwe_labels': GROUP_META['group_to_cwe_labels'], 'group_loss_weight': args.group_loss_weight, 'cwe_loss_type': args.cwe_loss_type, 'group_loss_type': args.group_loss_type}
    with open(os.path.join(checkpoint_dir, 'label_mapping.json'), 'w', encoding='utf-8') as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)
    logger.info('Saved checkpoint to %s', checkpoint_dir)

def load_checkpoint(args, model, fold_output_dir):
    checkpoint_path = os.path.join(fold_output_dir, 'checkpoint-best-weighted-f1', 'pytorch_model.bin')
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')
    state_dict = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    logger.info('Loaded checkpoint from %s', checkpoint_path)

def build_model_and_tokenizer(args):
    config = RobertaConfig.from_pretrained(args.model_name_or_path, cache_dir=args.cache_dir if args.cache_dir else None, local_files_only=True)
    tokenizer = RobertaTokenizer.from_pretrained(args.tokenizer_name, do_lower_case=args.do_lower_case, cache_dir=args.cache_dir if args.cache_dir else None, local_files_only=True)
    base_model = RobertaModel.from_pretrained(args.model_name_or_path, config=config, cache_dir=args.cache_dir if args.cache_dir else None, local_files_only=True)
    model = HierarchicalSLLRRSumModel(base_model, tokenizer, args, num_cwe_labels=len(CWE_LABELS), num_group_labels=len(GROUP_NAMES))
    return (model, tokenizer)

def get_fold_files(args, fold):
    fold_dir = os.path.join(args.weighted_location, f'fold{fold}')
    return (os.path.join(fold_dir, 'train.jsonl'), os.path.join(fold_dir, 'val.jsonl'), os.path.join(fold_dir, 'test.jsonl'))

def train_one_fold(args, fold):
    fold_output_dir = os.path.join(args.output_dir, f'fold{fold}')
    if os.path.isdir(fold_output_dir) and os.listdir(fold_output_dir) and (not args.overwrite_output_dir):
        raise FileExistsError(f'Output directory is not empty: {fold_output_dir}\nUse a new --output_dir or explicitly pass --overwrite_output_dir.')
    if args.overwrite_output_dir and os.path.isdir(fold_output_dir):
        shutil.rmtree(fold_output_dir)
    os.makedirs(fold_output_dir, exist_ok=True)
    (train_file, eval_file, test_file) = get_fold_files(args, fold)
    (model, tokenizer) = build_model_and_tokenizer(args)
    model.to(args.device)
    train_dataset = TextDataset(tokenizer, args, train_file)
    eval_dataset = TextDataset(tokenizer, args, eval_file)
    cwe_weights = class_weights_from_dataset(train_dataset, target_index=3, num_classes=len(CWE_LABELS), strategy=args.class_weight_strategy).to(args.device)
    group_weights = class_weights_from_dataset(train_dataset, target_index=4, num_classes=len(GROUP_NAMES), strategy=args.group_weight_strategy).to(args.device)
    train_dataloader = DataLoader(train_dataset, sampler=RandomSampler(train_dataset), batch_size=args.train_batch_size, num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn)
    no_decay = ['bias', 'LayerNorm.weight']
    optimizer_grouped_parameters = [{'params': [p for (n, p) in model.named_parameters() if not any((nd in n for nd in no_decay))], 'weight_decay': args.weight_decay}, {'params': [p for (n, p) in model.named_parameters() if any((nd in n for nd in no_decay))], 'weight_decay': 0.0}]
    optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate, eps=args.adam_epsilon)
    total_steps = args.epoch * math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    optimizer.zero_grad()
    best_weighted_f1 = -1.0
    best_epoch = -1
    for epoch in range(args.epoch):
        model.train()
        running_loss = 0.0
        running_cwe_loss = 0.0
        running_group_loss = 0.0
        num_steps = 0
        progress = tqdm(train_dataloader, desc=f'fold {fold} epoch {epoch + 1}')
        for (step, batch) in enumerate(progress):
            inputs = batch[0].to(args.device)
            masks = batch[1].to(args.device)
            line_scores = batch[2]
            cwe_labels = batch[3].to(args.device)
            group_labels = batch[4].to(args.device)
            (group_logits, cwe_logits) = model(inputs, attention_mask=masks, line_scores=line_scores)
            cwe_loss = compute_loss(cwe_logits, cwe_labels, args.cwe_loss_type, cwe_weights)
            group_loss = compute_loss(group_logits, group_labels, args.group_loss_type, group_weights)
            loss = args.cwe_loss_weight * cwe_loss + args.group_loss_weight * group_loss
            loss = loss / args.gradient_accumulation_steps
            loss.backward()
            running_loss += loss.item() * args.gradient_accumulation_steps
            running_cwe_loss += cwe_loss.item()
            running_group_loss += group_loss.item()
            num_steps += 1
            should_step = (step + 1) % args.gradient_accumulation_steps == 0 or step + 1 == len(train_dataloader)
            if should_step:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            progress.set_postfix(loss=round(running_loss / max(1, num_steps), 5), cwe=round(running_cwe_loss / max(1, num_steps), 5), group=round(running_group_loss / max(1, num_steps), 5))
        eval_result = evaluate(args, model, eval_dataset, cwe_weights, group_weights, desc=f'fold {fold} eval')
        logger.info('fold=%s epoch=%d val_accuracy=%.6f val_weighted_f1=%.6f', fold, epoch + 1, eval_result['accuracy'], eval_result['weighted_f1'])
        if eval_result['weighted_f1'] > best_weighted_f1:
            best_weighted_f1 = eval_result['weighted_f1']
            best_epoch = epoch + 1
            save_checkpoint(args, model, tokenizer, fold_output_dir)
    train_summary = {'dataset': args.dataset, 'language': args.language, 'fold': str(fold), 'best_epoch': int(best_epoch), 'best_eval_weighted_f1': float(best_weighted_f1), 'sllrr_alpha': float(args.sllrr_alpha), 'cwe_loss_weight': float(args.cwe_loss_weight), 'group_loss_weight': float(args.group_loss_weight), 'num_cwe_labels': int(len(CWE_LABELS)), 'num_groups': int(len(GROUP_NAMES))}
    with open(os.path.join(fold_output_dir, 'train_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(train_summary, f, ensure_ascii=False, indent=2)
    if args.do_test:
        load_checkpoint(args, model, fold_output_dir)
        test_dataset = TextDataset(tokenizer, args, test_file)
        test_result = evaluate(args, model, test_dataset, cwe_weights, group_weights, desc=f'fold {fold} test')
        save_test_result(args, fold, test_result)
        return test_result
    return train_summary

def test_one_fold(args, fold):
    fold_output_dir = os.path.join(args.output_dir, f'fold{fold}')
    (train_file, _, test_file) = get_fold_files(args, fold)
    (model, tokenizer) = build_model_and_tokenizer(args)
    model.to(args.device)
    train_dataset = TextDataset(tokenizer, args, train_file)
    test_dataset = TextDataset(tokenizer, args, test_file)
    cwe_weights = class_weights_from_dataset(train_dataset, target_index=3, num_classes=len(CWE_LABELS), strategy=args.class_weight_strategy).to(args.device)
    group_weights = class_weights_from_dataset(train_dataset, target_index=4, num_classes=len(GROUP_NAMES), strategy=args.group_weight_strategy).to(args.device)
    load_checkpoint(args, model, fold_output_dir)
    test_result = evaluate(args, model, test_dataset, cwe_weights, group_weights, desc=f'fold {fold} test')
    save_test_result(args, fold, test_result)
    return test_result

def save_test_result(args, fold, result):
    fold_output_dir = os.path.join(args.output_dir, f'fold{fold}')
    output = {'dataset': args.dataset, 'language': args.language, 'fold': str(fold), 'grouping_strategy': GROUP_META['grouping_strategy'], 'num_cwe_labels': len(CWE_LABELS), 'num_groups': len(GROUP_NAMES), 'sllrr_alpha': args.sllrr_alpha, 'cwe_loss_weight': args.cwe_loss_weight, 'group_loss_weight': args.group_loss_weight, **result}
    with open(os.path.join(fold_output_dir, 'test_results.json'), 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    logger.info('fold=%s test_accuracy=%.6f precision=%.6f recall=%.6f weighted_f1=%.6f macro_f1=%.6f', fold, result['accuracy'], result['weighted_precision'], result['weighted_recall'], result['weighted_f1'], result['macro_f1'])

def summarize_test_results(args, results):
    if not results:
        return
    keys = ['accuracy', 'weighted_f1', 'weighted_precision', 'weighted_recall', 'macro_f1', 'raw_cwe_weighted_f1', 'raw_cwe_macro_f1', 'group_accuracy', 'group_weighted_precision', 'group_weighted_recall', 'group_weighted_f1', 'group_macro_f1']
    summary = {'dataset': args.dataset, 'language': args.language, 'num_folds': len(results), 'grouping_strategy': GROUP_META['grouping_strategy'], 'num_cwe_labels': len(CWE_LABELS), 'num_groups': len(GROUP_NAMES)}
    for key in keys:
        values = [float(r[key]) for r in results if key in r]
        if values:
            summary[f'{key}_mean'] = float(np.mean(values))
            summary[f'{key}_median'] = float(np.median(values))
            summary[f'{key}_std'] = float(np.std(values))
    with open(os.path.join(args.output_dir, 'cross_fold_test_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info('***** Cross-fold test summary *****')
    logger.info('Cross-fold summary: %s', json.dumps(summary, ensure_ascii=False))

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='bigvul', choices=['bigvul', 'megavul'], type=str, help='Dataset: bigvul or megavul.')
    parser.add_argument('--language', default='java', type=str, help='MegaVul language: java or c_cpp. Aliases c/cpp are also accepted. Ignored for BigVul.')
    parser.add_argument('--output_dir', default=None, type=str, help='Optional output directory override.')
    parser.add_argument('--model_name_or_path', default=MODEL_PATH, type=str)
    parser.add_argument('--tokenizer_name', default=None, type=str, help='Defaults to --model_name_or_path.')
    parser.add_argument('--weighted_location', default=None, type=str, help='Optional precomputed SLLRR-SUM fold directory override. If omitted, it is resolved from --dataset/--language.')
    parser.add_argument('--cwe_csv_path', default=None, type=str, help='Official CWE-1000 1000.csv path. Default: ./cwe_1000/1000.csv relative to this script.')
    parser.add_argument('--block_size', default=512, type=int)
    parser.add_argument('--seed', default=123456, type=int)
    parser.add_argument('--train_batch_size', default=8, type=int)
    parser.add_argument('--eval_batch_size', default=8, type=int)
    parser.add_argument('--gradient_accumulation_steps', default=1, type=int)
    parser.add_argument('--learning_rate', default=2e-05, type=float)
    parser.add_argument('--weight_decay', default=0.0, type=float)
    parser.add_argument('--adam_epsilon', default=1e-08, type=float)
    parser.add_argument('--max_grad_norm', default=1.0, type=float)
    parser.add_argument('--warmup_ratio', default=0.1, type=float)
    parser.add_argument('--epoch', default=30, type=int)
    parser.add_argument('--dropout_probability', default=0.0, type=float)
    parser.add_argument('--cwe1000_root_id', default='CWE-1000', type=str)
    parser.add_argument('--cwe1000_group_depth', default=1, type=int)
    parser.add_argument('--sllrr_alpha', default=1.0, type=float, help='Strength of SLLRR line-score weighting before softmax pooling.')
    parser.add_argument('--cwe_loss_weight', default=1.0, type=float)
    parser.add_argument('--group_loss_weight', default=0.5, type=float)
    parser.add_argument('--cwe_loss_type', default='ce', choices=['ce', 'weighted_ce'])
    parser.add_argument('--group_loss_type', default='ce', choices=['ce', 'weighted_ce'])
    parser.add_argument('--class_weight_strategy', default='none', choices=['none', 'inverse_freq', 'sqrt_inverse_freq'])
    parser.add_argument('--group_weight_strategy', default='none', choices=['none', 'inverse_freq', 'sqrt_inverse_freq'])
    parser.add_argument('--folds', default='1,2,3,4,5', type=str)
    parser.add_argument('--GPU', default=0, type=int)
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--cache_dir', default='', type=str)
    parser.add_argument('--do_lower_case', action='store_true')
    parser.add_argument('--no_cuda', action='store_true')
    parser.add_argument('--do_train', action='store_true')
    parser.add_argument('--do_test', action='store_true')
    parser.add_argument('--overwrite_output_dir', action='store_true')
    return parser.parse_args()

def main():
    os.chdir(SCRIPT_DIR)
    args = parse_args()
    logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s', datefmt='%m/%d/%Y %H:%M:%S', level=logging.INFO)
    if not args.do_train and (not args.do_test):
        raise ValueError('Specify --do_train and/or --do_test.')
    configure_dataset_paths(args)
    folds = [x.strip() for x in args.folds.split(',') if x.strip()]
    if not folds:
        raise ValueError('No folds were specified.')
    args.output_dir = relative_path(args.output_dir)
    args.weighted_location = relative_path(args.weighted_location)
    args.cwe_csv_path = relative_path(args.cwe_csv_path)
    args.model_name_or_path = relative_path(args.model_name_or_path)
    args.tokenizer_name = relative_path(args.tokenizer_name)
    if args.cache_dir:
        args.cache_dir = relative_path(args.cache_dir)
    if not os.path.isdir(args.model_name_or_path):
        raise FileNotFoundError(f'Local model directory not found: {args.model_name_or_path}')
    if not os.path.isdir(args.tokenizer_name):
        raise FileNotFoundError(f'Local tokenizer directory not found: {args.tokenizer_name}')
    if not folds or any((not f.isdigit() or int(f) < 1 for f in folds)) or len(set(map(int, folds))) != len(folds):
        raise ValueError('folds must be distinct positive integers')
    if not os.path.isdir(args.weighted_location):
        raise FileNotFoundError(f'Weighted data directory not found: {args.weighted_location}')
    if not os.path.isfile(args.cwe_csv_path):
        raise FileNotFoundError(f'CWE-1000 CSV not found: {args.cwe_csv_path}')
    if args.dataset == 'bigvul':
        set_cwe_label_space(BIGVUL_CWE_LABELS)
    else:
        megavul_labels = discover_cwe_labels_from_training_folds(args.weighted_location, folds)
        set_cwe_label_space(megavul_labels)
    validate_weighted_data_labels(args.weighted_location, folds)
    os.makedirs(args.output_dir, exist_ok=True)
    if args.no_cuda or not torch.cuda.is_available():
        args.device = torch.device('cpu')
    else:
        torch.cuda.set_device(args.GPU)
        args.device = torch.device(f'cuda:{args.GPU}')
    set_seed(args.seed)
    initialize_group_metadata(args)
    mapping_path = os.path.join(args.output_dir, 'cwe1000_depth1_mapping.json')
    mapping_output = dict(GROUP_META)
    mapping_output['dataset'] = args.dataset
    mapping_output['language'] = args.language
    mapping_output['cwe_labels'] = CWE_LABELS
    mapping_output['label2id'] = LABEL2ID
    with open(mapping_path, 'w', encoding='utf-8') as f:
        json.dump(mapping_output, f, ensure_ascii=False, indent=2)
    logger.warning('device=%s, output_dir=%s', args.device, args.output_dir)
    test_results = []
    for fold in folds:
        set_seed(args.seed)
        if args.do_train:
            result = train_one_fold(args, fold)
            if args.do_test:
                test_results.append(result)
        else:
            result = test_one_fold(args, fold)
            test_results.append(result)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if test_results:
        summarize_test_results(args, test_results)
if __name__ == '__main__':
    main()
