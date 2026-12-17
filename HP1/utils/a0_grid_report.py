"""Fixed-split mechanism, manual judgments, and overlap sensitivity reports."""
from collections import Counter, defaultdict
import math
from statistics import mean

from utils.a0_grid_protocol import DATASETS, validation_groups
from utils.checkpoint_integrity import sha256_file
from utils.semantic_control_audit import read
from utils.semantic_controls import A0_GRID_GROUPS, SEEDS


def paired_judgments(group_data, reference, predictions, dataset, seed, arm):
    """Use blinded, pre-registered reference eligibility and paired assessments."""
    strata = group_data['ids']
    template = set(group_data['template_match_ids'])
    missed = {sample for sample, group in strata.items() if group in ('all_missed','some_missed')}
    result = {}
    for mode, population in (('omission',missed), ('false_alarm',template)):
        counts = Counter()
        cases = []
        reference_rows = {key: value for key,value in reference.get(mode, {}).items() if key in population}
        for sample in sorted(population):
            by_type = reference_rows.get(sample)
            if mode == 'false_alarm':
                by_type = {'change': 'eligible'}
            if not by_type:
                counts['pending_reference_images'] += 1
                continue
            for type_name, eligibility in by_type.items():
                if eligibility not in ('eligible','pending','ambiguous','ineligible'):
                    raise ValueError('Unrecognized reference judgment')
                if eligibility != 'eligible':
                    counts['reference_'+eligibility] += 1
                    continue
                def outcome(group):
                    return predictions.get(dataset,{}).get(str(seed),{}).get(group,{}).get(
                        mode,{}).get(sample,{}).get(type_name,{}).get('outcome','pending')
                old,new = outcome('00'),outcome(arm)
                allowed = ('error','correct','ambiguous','pending','wrong_direction','wrong_class')
                if old not in allowed or new not in allowed:
                    raise ValueError('Unrecognized caption judgment')
                both = old in ('error','correct') and new in ('error','correct')
                counts['paired_denominator'] += int(both)
                counts[old+'→'+new] += 1
                cases.append(dict(sample=sample,type=type_name,old=old,new=new,
                                  stratum=strata[sample],template=sample in template))
        all_missed = Counter(row['old']+'→'+row['new'] for row in cases if row['stratum']=='all_missed')
        result[mode] = dict(counts=dict(counts), all_missed=dict(all_missed), cases=cases,
                            assessed_images=len({c['sample'] for c in cases
                                                 if c['old'] in ('error','correct') and c['new'] in ('error','correct')}),
                            population_images=len(population))
    return result


def overlap_slices(dataset, split, ids, group_data, parent_map=None):
    ids = set(ids)
    overlap = group_data['overlap']
    if split == 'test':
        if dataset == 'second_cc':
            hits = overlap['reversed_input_matches']
            excluded = set(hits['train_to_test']) | set(hits['val_to_test'])
        else:
            excluded = set(overlap['train_to_test_rgb'])
        if not excluded <= ids:
            raise ValueError('Test overlap IDs differ from frozen full split')
        return {'full':ids, 'excluded_overlap':ids-excluded}
    results = {'full':ids}
    if dataset == 'second_cc':
        results['filename_no_augment'] = {sample for sample in ids if 'augment' not in sample}
        if parent_map is not None:
            if (set(parent_map) != ids
                    or len(set(parent_map.values())) != overlap['validation_parent_count']):
                raise ValueError('SECOND parent IDs differ from registered counts')
            excluded = set(overlap['validation_excluded_parent_ids'])
            subset = {sample for sample in ids if parent_map[sample] not in excluded}
            if dict(Counter(group_data['ids'][sample] for sample in subset)) != overlap['validation_remaining_by_stratum']:
                raise ValueError('SECOND remaining validation strata differ')
            results['excluded_overlap_parents'] = subset
    return results


def fixed_split_cider(prediction, annotation, expected):
    """Score one full corpus and reuse its per-image values for any subsetting."""
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

    captions = read(prediction)
    res = {str(row['image_id']): [{'caption': row['caption']}] for row in captions}
    if len(res) != len(captions):
        raise ValueError('Duplicate prediction ID in sensitivity analysis')
    gts = {sample: [] for sample in res}
    for row in read(annotation)['annotations']:
        sample = str(row['image_id'])
        if sample in gts:
            gts[sample].append({'caption': row['caption']})
    if not all(gts.values()):
        raise ValueError('Missing full-split references')
    tokenizer = PTBTokenizer()
    reference = tokenizer.tokenize(gts)
    output = tokenizer.tokenize(res)
    score, values = Cider().compute_score(reference, output)
    per_image = dict(zip(reference, map(float, values)))
    if not all(math.isclose(float(value),expected,rel_tol=0,abs_tol=1e-7)
               for value in (score,mean(per_image.values()))):
        raise ValueError('Per-image CIDEr cannot reproduce the registered full score')
    return per_image


def aggregate_cider(values, slices, parent_map=None):
    results = {name: dict(count=len(ids), CIDEr=mean(values[sample] for sample in ids))
               for name, ids in slices.items()}
    if parent_map is not None:
        parents = defaultdict(list)
        for sample in slices['full']:
            parents[parent_map[sample]].append(values[sample])
        results['parent_equal'] = dict(count=len(parents), CIDEr=mean(mean(v) for v in parents.values()))
    return results


def mechanism(group_data, observations):
    if observations is None:
        return {'status':'pending', 'reason':'missing bound validation diagnostics'}
    if set(observations) != set(group_data['ids']):
        raise ValueError('Validation mechanism IDs differ')
    strata = defaultdict(list)
    for sample,row in observations.items():
        strata[group_data['ids'][sample]].append(row)
        if 0 < row['raw_coverage'] < .01:
            strata['raw_change_under_1pct'].append(row)
        if row['valid_pixels'] == 0:
            strata['all_ignored'].append(row)
        if sample in set(group_data['template_match_ids']):
            strata['template'].append(row)
    return {name: dict(count=len(rows), opens=sum(row['has'] for row in rows),
                       nonfinite=sum(not row['finite'] for row in rows),
                       **{field:mean(row[field] for row in rows) for field in
                          ('raw_coverage','nearest_coverage','gate','summary_norm','gamma',
                           'residual_ratio','global_delta_norm','missed_cell_change_pixels')})
            for name, rows in strata.items()}


def load_parent_map(path, group_data):
    if path is None:
        return None
    if sha256_file(path) != group_data['inputs_sha256']['val_index.json']:
        raise ValueError('SECOND validation parent index changed')
    payload = read(path)
    if isinstance(payload, dict):
        payload = payload.get('samples', payload.get('rows', payload.get('items')))
    return {str(row['sample_id'] if 'sample_id' in row else row['id']):row['original_id'] for row in payload}


def judgment_report(project, reference_path, reference_sha, predictions_path):
    groups = validation_groups(project)
    if reference_path is None or predictions_path is None:
        return {'status':'pending', 'reason':'manual reference and prediction judgments are pending'}
    if sha256_file(reference_path) != reference_sha:
        raise ValueError('Manual reference adjudication digest differs from pre-registered value')
    references, predictions = read(reference_path), read(predictions_path)
    return {dataset: {str(seed): {arm: paired_judgments(
        groups[dataset], references.get(dataset,{}), predictions, dataset, seed, arm)
        for arm in A0_GRID_GROUPS if arm != '00'} for seed in SEEDS} for dataset in DATASETS}


def frozen_diagnostics(project, root, payload, sensitivity):
    from utils.a0_grid_protocol import matrix_entries
    from utils.semantic_control_audit import verify_frozen_files
    groups = validation_groups(project)
    parent = load_parent_map(project/'configs/a0_grid_second_val_index.json',groups['second_cc'])
    result = {}
    for d,seed,arm,run in matrix_entries(root):
        key = run.relative_to(root).as_posix()
        item = payload['runs'][key]
        verify_frozen_files(item)
        historical = item.get('historical')
        val_prediction = item['validation_prediction']
        observed = None
        if historical:
            # Optional replay diagnostics are accepted only once bound by freeze.
            path = item.get('validation_diagnostics')
            if path and path in item['files']:
                observed = read(path)
            test_prediction = historical['test_prediction']
            test_score = historical['test_metrics']['CIDEr']
        else:
            from pathlib import Path
            target = Path(item['config']['exp_dir'])/item['config']['exp_name']
            test_prediction = target/'captions/test.json'
            test_score = read(target/'test_score.json')['metrics']['CIDEr']
            path = Path(val_prediction).parent/'a0_grid_diagnostics.json'
            if str(path) in item['files']:
                observed = read(path)
        entry = {'mechanism':mechanism(groups[d],observed)}
        if sensitivity:
            manifest = read(item['manifest'])
            annotation = manifest['artifacts']['eval_anno_path']['path']
            for split,path,cider in (('val',val_prediction,item['validation_metrics']['CIDEr']),
                                      ('test',test_prediction,test_score)):
                ids = {r['sample_id'] for r in manifest['samples'] if r['split'] == split}
                parents = parent if d == 'second_cc' and split == 'val' else None
                slices = overlap_slices(d,split,ids,groups[d],parents)
                try:
                    values = fixed_split_cider(path,annotation,cider)
                    if set(values) != ids:
                        raise ValueError('Sensitivity split coverage differs')
                    entry[split] = aggregate_cider(values,slices,parents)
                except (ImportError,OSError,ValueError) as error:
                    entry[split] = {'status':'unavailable','reason':str(error)}
        result[key] = entry
    if sensitivity:
        for d,seed,arm,run in matrix_entries(root):
            if arm == '00':
                continue
            current = result[run.relative_to(root).as_posix()]
            baseline = result[f'runs/00/a0_00_{d}_seed{seed}']
            for split in ('val','test'):
                if ('status' not in current[split] and 'status' not in baseline[split]):
                    values = {name: x['CIDEr'] - baseline[split][name]['CIDEr']
                              for name,x in current[split].items()}
                    current[split+'_delta_from_00'] = {
                        name: {'CIDEr_delta': delta, 'direction_matches_full':
                               (delta > 0) - (delta < 0) == (values['full'] > 0) - (values['full'] < 0)}
                        for name,delta in values.items()}
    return result


def external_comparison(project, scores, ranking):
    import csv
    from utils.a0_grid_protocol import describe
    from utils.semantic_control_audit import metrics
    from utils.semantic_controls import METRICS

    hashes = {'second_cc':'b875bd5ae971b9ee074fcbae29500c2b8e8a8d2fb120b31008dcde66a9372147',
              'levir_mci':'7f1f5445091ff09bd8e0f4a79d7a5273de432998d3d35d40141aebe3f7ea4c03'}
    results = {}
    for d in DATASETS:
        path = project/f'configs/a0_grid_mmodalcc_{d}.csv'
        if sha256_file(path) != hashes[d]:
            raise ValueError('Historical external comparison changed: '+d)
        with path.open(encoding='utf-8-sig',newline='') as handle:
            rows = [row for row in csv.DictReader(handle) if row['condition']=='MModalCC']
        if sorted(int(row['seed']) for row in rows) != list(SEEDS):
            raise ValueError('External comparison seeds differ: '+d)
        external = {int(row['seed']):metrics(row) for row in rows}
        winner = ranking['combined'][0]['group']
        results[d] = {'historical_mmodalcc':external, 'differences_from_mmodalcc':{
            arm:{metric:describe([scores[d,arm,seed][metric]-external[seed][metric] for seed in SEEDS])
                 for metric in METRICS} for arm in sorted({'00','11',winner})}}
    return results
