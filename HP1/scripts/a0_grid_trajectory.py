#!/usr/bin/env python3
"""Compare two short TRAIN/VAL trajectories under fresh seed, on future authorization."""
import argparse
import hashlib
import os
from pathlib import Path
import random
import subprocess
import sys
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))


def hook_trainer(project, config_path, trace_path):
    import numpy as np
    import torch
    from datasets.rcc_dataset_transformer_levir import RCCDataset
    from utils.seed import capture_rng_state
    import json

    def digest_tensor(value):
        return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

    def rng_digest(state):
        np_state = state['numpy']
        return dict(python=repr(state['python']), numpy=[np_state[0],
                    hashlib.sha256(np_state[1].tobytes()).hexdigest(), *np_state[2:]],
                    torch=digest_tensor(state['torch']),
                    cuda=[digest_tensor(v) for v in state.get('cuda',[])])

    original = RCCDataset.__getitem__

    def sample_with_draw(self,index):
        randint = random.randint
        draws = []

        def record(low, high):
            value = randint(low, high)
            draws.append(value)
            return value

        with patch.object(random, 'randint', record):
            item = original(self,index)
        if len(draws) != 1:
            raise ValueError('Short A0 trajectory requires one draw per image')
        return item + (draws[0],)

    RCCDataset.__getitem__ = sample_with_draw
    trace = []

    def observe(namespace, stage):
        m = namespace
        if stage == 'before_update':
            models = (m['change_detector'],m['speaker'])
            trace.append(dict(step=m['t'] + 1, ids=list(m['batch_data']['image_id']),
                              sentence_indices=m['batch'][-1].tolist(),
                              tokens=digest_tensor(m['batch_data']['caption_tokens']),
                              lr=[g['lr'] for g in m['optimizer'].param_groups],
                              loss=m['total_loss_val'],
                              gradients=[{k:digest_tensor(p.grad) for k,p in model.named_parameters()
                                          if p.grad is not None} for model in models]))
        elif stage == 'after_update':
            trace[-1]['parameters'] = [{k:digest_tensor(p) for k,p in m[name].named_parameters()}
                                       for name in ('change_detector','speaker')]
        else:
            trace[-1][stage] = rng_digest(capture_rng_state())
        with trace_path.open('w',encoding='utf-8') as handle:
            json.dump(trace, handle, allow_nan=False)

    trainer = project/'train_card_spot.py'
    source = trainer.read_text(encoding='utf-8')
    edits = (
        ('    validate_training(Path(__file__).resolve().parent, cfg, args.output_dir)',
         '    verify_replay_request(cfg, args.output_dir)'),
        ('        optimizer.step()',
         "        observe_replay(globals(), 'before_update')\n        optimizer.step()\n"
         "        observe_replay(globals(), 'after_update')"),
        ('        if t % cfg.train.snapshot_interval == 0 or t >= cfg.train.max_iter:',
         '        if t == 1:'),
        ('            with torch.no_grad():\n                test_iter_start_time = time.time()',
         "            observe_replay(globals(), 'validation_before')\n"
         '            with torch.no_grad():\n                test_iter_start_time = time.time()'),
        ('                restore_rng_state(validation_rng_state)',
         "                restore_rng_state(validation_rng_state)\n"
         "                observe_replay(globals(), 'validation_after')"),
        ('        if t >= cfg.train.max_iter:\n            break',
         '        if t == 2:\n            raise SystemExit(0)\n        if t >= cfg.train.max_iter:\n            break'),
    )
    for anchor, replacement in edits:
        if source.count(anchor) != 1:
            raise ValueError('Unexpected trajectory instrument anchor: '+anchor)
        source = source.replace(anchor,replacement)

    def verify(request, output):
        out = (Path(request.exp_dir)/request.exp_name).resolve()
        if Path(output).resolve() != out or out.parent.parent != trace_path.parent:
            raise ValueError('Short replay attempted to leave attempt directory')

    sys.argv = [str(trainer),'--cfg',str(config_path),'--model','sgc_card',
                '--output_dir',str(trace_path.parent/'run'/'a0_replay')]
    exec(compile(source,str(trainer),'exec'),
         dict(__name__='__main__',__file__=str(trainer),observe_replay=observe,verify_replay_request=verify))


def compare(root, history_root, baseline_source, dataset, seed):
    import torch
    from utils.a0_grid_history import audit_history
    from utils.a0_grid_protocol import BASELINE
    from utils.checkpoint_integrity import sha256_file
    from utils.rsaca_supplement import execution_identity, get_inputs, node
    from utils.semantic_control_audit import read, source_identity, write
    from utils.semantic_controls import A0_GRID_PROTOCOL

    if not torch.cuda.is_available():
        raise ValueError('Future trajectory replay requires CUDA')
    old_execution = source_identity(baseline_source)
    if old_execution['commit'] != BASELINE or old_execution['dirty_execution']:
        raise ValueError('Expected the original frozen source')
    case = root/dataset/('seed%d'%seed)
    case.mkdir(parents=True,exist_ok=False)
    key = f'runs/dense_local/dense_local_{dataset}_seed{seed}'
    report = audit_history(history_root,verify_inputs=False,baseline_source=baseline_source)
    original = report['runs'][key]
    old = original['original_request']
    if old['data']['return_dict'] or old['data']['train']['seq_per_img'] != 1:
        raise ValueError('Unexpected original training batch contract')
    new = {**old,'train': dict(old['train'],protocol_id=A0_GRID_PROTOCOL,a0_grid_group='00')}
    # This compares every current TRAIN/VAL file digest to the audited archive.
    # The CPU label acceptance already decoded those same pinned bytes.
    inputs = get_inputs(node(new), trial=True, decode=False)
    expected = read(original['historical_manifest'])
    if (inputs['artifacts'] != expected['artifacts'] or inputs['samples'] !=
            [p for p in expected['samples'] if p['split'] in ('train','val')]):
        raise ValueError('Trajectory input binding differs')
    results, files = {}, {}
    for label, project, configuration in (('baseline',baseline_source,old),('grid00',PROJECT,new)):
        attempt = case/label
        attempt.mkdir()
        cfg = dict(configuration,exp_dir=str(attempt/'run'),exp_name='a0_replay')
        trace = attempt/'trace.json'
        config = attempt/'request.json'
        write(config,cfg,immutable=True)
        command = [sys.executable,str(Path(__file__).resolve()),'--worker',str(project),str(config),str(trace)]
        env = dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
        with (attempt/'command.log').open('w',encoding='utf-8') as log:
            subprocess.run(command,cwd=str(project),env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        results[label] = read(trace)
        for path in (config,trace,attempt/'command.log'):
            files[str(path)] = sha256_file(path)
    old_trace,new_trace = results['baseline'],results['grid00']
    passed = (len(old_trace) == len(new_trace) == 2 and old_trace == new_trace and
              all(t[0]['validation_before'] == t[0]['validation_after'] for t in results.values()))
    write(case/'comparison.json',dict(dataset=dataset,seed=seed,passed=passed,details=results,
          execution=execution_identity(PROJECT,A0_GRID_PROTOCOL),files=files),immutable=True)
    if not passed:
        raise ValueError('Short A0 training trajectories differ')


def main():
    if len(sys.argv) == 5 and sys.argv[1] == '--worker':
        project, config, trace = map(Path,sys.argv[2:])
        sys.path[0] = str(project)
        hook_trainer(project,config,trace)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=lambda p:Path(p).resolve())
    parser.add_argument('--history-root',required=True,type=lambda p:Path(p).resolve())
    parser.add_argument('--baseline-source',required=True,type=lambda p:Path(p).resolve())
    parser.add_argument('--dataset',required=True,choices=('second_cc','levir_mci'))
    parser.add_argument('--seed',required=True,type=int,choices=(1111,2222,3333))
    args = parser.parse_args()
    for protected in (args.history_root,args.baseline_source,PROJECT):
        if args.root == protected or protected in args.root.parents or args.root in protected.parents:
            parser.error('Trajectory output must be outside other evidence trees')
    compare(args.root,args.history_root,args.baseline_source,args.dataset,args.seed)


if __name__ == '__main__':
    main()
