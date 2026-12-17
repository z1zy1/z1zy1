"""Read-only label acceptance against registered TRAIN/VAL data and VAL strata."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch

from datasets.rcc_dataset_transformer_levir import RCCDataset
from utils.a0_grid_counts import pair_counts
from utils.a0_grid_protocol import DATASETS, validation_groups
from utils.checkpoint_integrity import sha256_file
from utils.rsaca_supplement import node
from utils.semantic_control_audit import read
from utils.semantic_controls import A0_GRID_PROTOCOL


def audit_labels(project, history_root):
    groups = validation_groups(project)
    training = read(history_root/'training.json')
    totals = {}
    for dataset in DATASETS:
        request = training['configurations'][f'runs/dense_local/dense_local_{dataset}_seed1111']
        cfg = node(request)
        cfg.train.a0_grid_group = '00'
        cfg.train.protocol_id = A0_GRID_PROTOCOL
        data = cfg.data
        manifest_path = training['inputs'][dataset]['fusion']
        if sha256_file(manifest_path) != training['input_digests'][manifest_path]:
            raise ValueError('Recorded input manifest changed')
        manifest = read(manifest_path)
        ds = RCCDataset.__new__(RCCDataset)
        ds.cfg, ds.dataset_name = cfg, dataset
        ds.s_img_dir = data.semantic_img_dir
        ds.mask_ignore_index = cfg.train.mask_ignore_index
        ds._missing_semantic_warnings = 0
        for k in ('use_semantic_maps','semantic_diff_only','semantic_diff_binary',
                  'semantic_unknown_change_class','semantic_map_root','semantic_before_phase',
                  'semantic_after_phase','semantic_diff_root','semantic_diff_phase',
                  'semantic_diff_confidence_root','semantic_diff_confidence_phase'):
            setattr(ds,k,data[k])
        strata = Counter()
        samples = Counter()
        for item in manifest['samples']:
            split,filename = item['split'],item['sample_id']
            if split not in ('train','val'):
                continue
            if any(sha256_file(p['path']) != p['sha256'] for p in item['semantic']):
                raise ValueError('Input label hash differs: '+filename)
            labels = ds._load_semantic_pair(split,filename)
            before = labels[0]
            after = labels[2] if ds.semantic_diff_only else labels[1]
            counts = pair_counts(dataset,before,after,cfg.train.semantic_ignore_index)
            samples[split] += 1
            if split != 'val':
                continue
            n = 6 if dataset == 'second_cc' else 3
            h,w = after.shape
            y,x = np.arange(14)*h//14,np.arange(14)*w//14
            a = after.numpy()[np.ix_(y,x)]
            b = before.numpy()[np.ix_(y,x)] if before is not None else np.zeros_like(a)
            sampled = set((b*n+a)[(a != b) & (a >= 0) & (b >= 0)].tolist())
            change_pairs = set(range(counts.size(1))) - ({i*n+i for i in range(n)} if before is not None else {0})
            original = {k for k in change_pairs if counts[:,k].any().item()}
            stratum = ('raw_empty' if not original else 'all_missed' if not sampled else
                        'some_missed' if original - sampled else 'all_types_sampled')
            if groups[dataset]['ids'][filename] != stratum:
                raise ValueError('Registered stratum differs: '+filename)
            strata[stratum] += 1
        totals[dataset] = dict(samples=dict(samples),validation_strata=dict(strata))
    return totals


def main():
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history-root',required=True,type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(audit_labels(Path(__file__).resolve().parents[1],args.history_root),indent=2))


if __name__ == '__main__':
    main()
