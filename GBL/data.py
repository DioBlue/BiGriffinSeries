import json
import os
import pickle

import numpy as np
from torch.utils.data import Dataset
from transformers import BertTokenizer


def build_tokenizer(fnames, max_seq_len, dat_fname):
    if os.path.exists(dat_fname):
        print('loading tokenizer:', dat_fname)
        tokenizer = pickle.load(open(dat_fname, 'rb'))
    else:
        text = ''
        for fname in fnames:
            fin = open(fname, 'r', encoding='utf-8', newline='\n', errors='ignore')
            lines = fin.readlines()
            fin.close()
            for i in range(0, len(lines), 3):
                text_left, _, text_right = [s.lower().strip() for s in lines[i].partition("$T$")]
                aspect = lines[i + 1].lower().strip()
                text_raw = text_left + " " + aspect + " " + text_right
                text += text_raw + " "

        tokenizer = Tokenizer(max_seq_len)
        tokenizer.fit_on_text(text)
        pickle.dump(tokenizer, open(dat_fname, 'wb'))
    return tokenizer


def _load_word_vec(path, word2idx=None, embed_dim=300):
    fin = open(path, 'r', encoding='utf-8', newline='\n', errors='ignore')
    word_vec = {}
    for line in fin:
        tokens = line.rstrip().split()
        word, vec = ' '.join(tokens[:-embed_dim]), tokens[-embed_dim:]
        if word in word2idx.keys():
            word_vec[word] = np.asarray(vec, dtype='float32')
    return word_vec


def build_embedding_matrix(word2idx, embed_dim, dat_fname):
    if os.path.exists(dat_fname):
        print('loading embedding_matrix:', dat_fname)
        embedding_matrix = pickle.load(open(dat_fname, 'rb'))
    else:
        print('loading word vectors...')
        embedding_matrix = np.zeros((len(word2idx) + 2, embed_dim))
        fname = './glove.twitter.27B/glove.twitter.27B.' + str(embed_dim) + 'd.txt' \
            if embed_dim != 300 else './glove.42B.300d.txt'
        word_vec = _load_word_vec(fname, word2idx=word2idx, embed_dim=embed_dim)
        print('building embedding_matrix:', dat_fname)
        for word, i in word2idx.items():
            vec = word_vec.get(word)
            if vec is not None:
                embedding_matrix[i] = vec
        pickle.dump(embedding_matrix, open(dat_fname, 'wb'))
    return embedding_matrix


def pad_and_truncate(sequence, maxlen, dtype='int64', padding='post', truncating='post', value=0):
    x = (np.ones(maxlen) * value).astype(dtype)
    if truncating == 'pre':
        trunc = sequence[-maxlen:]
    else:
        trunc = sequence[:maxlen]
    trunc = np.asarray(trunc, dtype=dtype)
    if padding == 'post':
        x[:len(trunc)] = trunc
    else:
        x[-len(trunc):] = trunc
    return x


def empty_dependency_graph(tokenizer):
    return np.zeros((tokenizer.max_seq_len, tokenizer.max_seq_len), dtype=np.float32)


def parse_polarity(polarity):
    polarity = str(polarity).strip().lower()
    label_map = {
        '-1': 0,
        'negative': 0,
        '0': 1,
        'neutral': 1,
        '1': 2,
        'positive': 2,
    }
    if polarity not in label_map:
        raise ValueError('Unsupported polarity label: {}'.format(polarity))
    return label_map[polarity]


class Tokenizer(object):
    def __init__(self, max_seq_len, lower=True):
        self.lower = lower
        self.max_seq_len = max_seq_len
        self.word2idx = {}
        self.idx2word = {}
        self.idx = 1

    def fit_on_text(self, text):
        if self.lower:
            text = text.lower()
        words = text.split()
        for word in words:
            if word not in self.word2idx:
                self.word2idx[word] = self.idx
                self.idx2word[self.idx] = word
                self.idx += 1

    def text_to_sequence(self, text, reverse=False, padding='post', truncating='post'):
        if self.lower:
            text = text.lower()
        words = text.split()
        unknownidx = len(self.word2idx) + 1
        sequence = [self.word2idx[w] if w in self.word2idx else unknownidx for w in words]
        if len(sequence) == 0:
            sequence = [0]
        if reverse:
            sequence = sequence[::-1]
        return pad_and_truncate(sequence, self.max_seq_len, padding=padding, truncating=truncating)


class Tokenizer4Bert:
    def __init__(self, max_seq_len, pretrained_bert_name):
        self.tokenizer = BertTokenizer.from_pretrained(pretrained_bert_name)
        self.max_seq_len = max_seq_len

    def text_to_sequence(self, text, reverse=False, padding='post', truncating='post'):
        sequence = self.tokenizer.convert_tokens_to_ids(
            self.tokenizer.tokenize(text)[:self.max_seq_len]
        )
        if len(sequence) == 0:
            sequence = [0]
        if reverse:
            sequence = sequence[::-1]
        return pad_and_truncate(sequence, self.max_seq_len, padding=padding, truncating=truncating)


class ABSADataset(Dataset):
    def __init__(self, fname, tokenizer):
        fin = open(fname, 'r', encoding='utf-8', newline='\n', errors='ignore')
        lines = fin.readlines()
        fin.close()

        all_data = []
        for i in range(0, len(lines), 3):
            text_left, _, text_right = [s.lower().strip() for s in lines[i].partition("$T$")]
            aspect = lines[i + 1].lower().strip()
            polarity = lines[i + 2].strip()

            text_indices = tokenizer.text_to_sequence(text_left + " " + aspect + " " + text_right)
            context_indices = tokenizer.text_to_sequence(text_left + " " + text_right)
            left_indices = tokenizer.text_to_sequence(text_left)
            left_with_aspect_indices = tokenizer.text_to_sequence(text_left + " " + aspect)
            right_indices = tokenizer.text_to_sequence(text_right, reverse=True)
            right_with_aspect_indices = tokenizer.text_to_sequence(aspect + " " + text_right, reverse=True)
            aspect_indices = tokenizer.text_to_sequence(aspect)
            left_len = np.sum(left_indices != 0)
            aspect_len = np.sum(aspect_indices != 0)
            aspect_boundary = np.asarray([left_len, left_len + aspect_len - 1], dtype=np.int64)
            polarity = parse_polarity(polarity)

            text_len = np.sum(text_indices != 0)
            concat_bert_indices = tokenizer.text_to_sequence(
                '[CLS] ' + text_left + " " + aspect + " " + text_right + ' [SEP] ' + aspect + " [SEP]"
            )
            concat_segments_indices = [0] * (text_len + 2) + [1] * (aspect_len + 1)
            concat_segments_indices = pad_and_truncate(concat_segments_indices, tokenizer.max_seq_len)

            text_bert_indices = tokenizer.text_to_sequence(
                "[CLS] " + text_left + " " + aspect + " " + text_right + " [SEP]"
            )
            aspect_bert_indices = tokenizer.text_to_sequence("[CLS] " + aspect + " [SEP]")
            dependency_graph = empty_dependency_graph(tokenizer)

            data = {
                'concat_bert_indices': concat_bert_indices,
                'concat_segments_indices': concat_segments_indices,
                'text_bert_indices': text_bert_indices,
                'aspect_bert_indices': aspect_bert_indices,
                'text_indices': text_indices,
                'context_indices': context_indices,
                'left_indices': left_indices,
                'left_with_aspect_indices': left_with_aspect_indices,
                'right_indices': right_indices,
                'right_with_aspect_indices': right_with_aspect_indices,
                'aspect_indices': aspect_indices,
                'aspect_boundary': aspect_boundary,
                'dependency_graph': dependency_graph,
                'polarity': polarity,
            }
            all_data.append(data)
        self.data = all_data

    def __getitem__(self, index):
        return self.data[index]

    def __len__(self):
        return len(self.data)


class MAMSDataset(Dataset):
    def __init__(self, fname, tokenizer):
        with open(fname, 'r', encoding='utf-8') as fin:
            samples = json.load(fin)

        polarity_dict = {
            'negative': 0,
            'neutral': 1,
            'positive': 2,
        }
        all_data = []
        for sample in samples:
            tokens = [t.lower() for t in sample['token']]
            for aspect_item in sample['aspects']:
                start = aspect_item['from']
                end = aspect_item['to']
                text_left = ' '.join(tokens[:start]).strip()
                aspect = ' '.join(tokens[start:end]).strip()
                if not aspect:
                    aspect = ' '.join([t.lower() for t in aspect_item['term']]).strip()
                text_right = ' '.join(tokens[end:]).strip()

                text_indices = tokenizer.text_to_sequence(text_left + " " + aspect + " " + text_right)
                context_indices = tokenizer.text_to_sequence(text_left + " " + text_right)
                left_indices = tokenizer.text_to_sequence(text_left)
                left_with_aspect_indices = tokenizer.text_to_sequence(text_left + " " + aspect)
                right_indices = tokenizer.text_to_sequence(text_right, reverse=True)
                right_with_aspect_indices = tokenizer.text_to_sequence(aspect + " " + text_right, reverse=True)
                aspect_indices = tokenizer.text_to_sequence(aspect)
                left_len = np.sum(left_indices != 0)
                aspect_len = np.sum(aspect_indices != 0)
                aspect_boundary = np.asarray([left_len, left_len + aspect_len - 1], dtype=np.int64)
                polarity = polarity_dict[aspect_item['polarity']]

                text_len = np.sum(text_indices != 0)
                concat_bert_indices = tokenizer.text_to_sequence(
                    '[CLS] ' + text_left + " " + aspect + " " + text_right + ' [SEP] ' + aspect + " [SEP]"
                )
                concat_segments_indices = [0] * (text_len + 2) + [1] * (aspect_len + 1)
                concat_segments_indices = pad_and_truncate(concat_segments_indices, tokenizer.max_seq_len)

                text_bert_indices = tokenizer.text_to_sequence(
                    "[CLS] " + text_left + " " + aspect + " " + text_right + " [SEP]"
                )
                aspect_bert_indices = tokenizer.text_to_sequence("[CLS] " + aspect + " [SEP]")
                dependency_graph = empty_dependency_graph(tokenizer)

                data = {
                    'concat_bert_indices': concat_bert_indices,
                    'concat_segments_indices': concat_segments_indices,
                    'text_bert_indices': text_bert_indices,
                    'aspect_bert_indices': aspect_bert_indices,
                    'text_indices': text_indices,
                    'context_indices': context_indices,
                    'left_indices': left_indices,
                    'left_with_aspect_indices': left_with_aspect_indices,
                    'right_indices': right_indices,
                    'right_with_aspect_indices': right_with_aspect_indices,
                    'aspect_indices': aspect_indices,
                    'aspect_boundary': aspect_boundary,
                    'dependency_graph': dependency_graph,
                    'polarity': polarity,
                }
                all_data.append(data)
        self.data = all_data

    def __getitem__(self, index):
        return self.data[index]

    def __len__(self):
        return len(self.data)


def class_count_dict(dataset, indices=None):
    samples = dataset.data if indices is None else (dataset.data[int(i)] for i in indices)
    counts = {str(label): 0 for label in range(3)}
    for sample in samples:
        counts[str(int(sample['polarity']))] += 1
    return counts


def _sentence_group_key(sample):
    return tuple(int(v) for v in sample['text_bert_indices'])


def grouped_stratified_dev_split(dataset, val_ratio, split_seed, candidates=512):
    """Sentence-grouped, near-stratified split matching the paper dev protocol."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError('val_ratio must be in (0, 1).')

    group_to_indices = {}
    for index, sample in enumerate(dataset.data):
        group_to_indices.setdefault(_sentence_group_key(sample), []).append(index)

    group_records = []
    for indices in group_to_indices.values():
        counts = np.zeros(3, dtype=np.int64)
        for index in indices:
            counts[int(dataset.data[index]['polarity'])] += 1
        group_records.append((indices, counts))

    total_size = len(dataset)
    target_size = max(1, int(round(total_size * val_ratio)))
    total_counts = np.asarray(
        [sum(int(sample['polarity']) == label for sample in dataset.data) for label in range(3)],
        dtype=np.int64,
    )
    target_distribution = total_counts / total_counts.sum()
    rng = np.random.default_rng(split_seed)

    best_selection = None
    best_score = float('inf')
    for _ in range(candidates):
        selection = []
        val_size = 0
        val_counts = np.zeros(3, dtype=np.int64)
        for group_index in rng.permutation(len(group_records)):
            indices, counts = group_records[int(group_index)]
            if val_size >= target_size:
                break
            selection.append(int(group_index))
            val_size += len(indices)
            val_counts += counts
        train_counts = total_counts - val_counts
        if val_size == 0 or np.any(val_counts == 0) or np.any(train_counts == 0):
            continue
        dist_err = np.abs(val_counts / val_size - target_distribution).sum()
        size_err = abs(val_size - target_size) / total_size
        score = dist_err + 8.0 * size_err
        if score < best_score:
            best_score = score
            best_selection = selection

    if best_selection is None:
        raise RuntimeError('Could not construct a grouped dev split containing all classes.')

    dev_indices = sorted(i for g in best_selection for i in group_records[g][0])
    dev_set = set(dev_indices)
    train_indices = [i for i in range(total_size) if i not in dev_set]
    metadata = {
        'strategy': 'sentence_grouped_near_stratified_random_search',
        'split_seed': int(split_seed),
        'requested_val_ratio': float(val_ratio),
        'actual_val_ratio': len(dev_indices) / total_size,
        'dataset_size': total_size,
        'sentence_groups': len(group_records),
        'candidate_orderings': int(candidates),
        'score': float(best_score),
        'train_class_counts': class_count_dict(dataset, train_indices),
        'dev_class_counts': class_count_dict(dataset, dev_indices),
        'train_indices': train_indices,
        'dev_indices': dev_indices,
    }
    return train_indices, dev_indices, metadata


def load_or_create_split(dataset, dataset_name, split_manifest=None, val_ratio=0.1, split_seed=2026, candidates=512):
    from pathlib import Path
    import math

    split_path = Path(split_manifest) if split_manifest else None
    if split_path is not None and split_path.exists():
        with split_path.open('r', encoding='utf-8') as handle:
            metadata = json.load(handle)
        if metadata.get('dataset_size') != len(dataset):
            raise ValueError(f'Split manifest size mismatch for {split_path}: {metadata.get("dataset_size")} vs {len(dataset)}')
        if not math.isclose(float(metadata.get('requested_val_ratio', val_ratio)), float(val_ratio), abs_tol=1e-12):
            raise ValueError(f'Split manifest val_ratio mismatch in {split_path}')
        return metadata['train_indices'], metadata['dev_indices'], metadata

    train_indices, dev_indices, metadata = grouped_stratified_dev_split(
        dataset, val_ratio=val_ratio, split_seed=split_seed, candidates=candidates
    )
    metadata['dataset'] = dataset_name
    if split_path is not None:
        split_path.parent.mkdir(parents=True, exist_ok=True)
        with split_path.open('w', encoding='utf-8') as handle:
            json.dump(metadata, handle, indent=2, sort_keys=True)
    return train_indices, dev_indices, metadata
