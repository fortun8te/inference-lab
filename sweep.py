#!/usr/bin/env python3
"""Quality-gated, staged ABBA screening of two dedicated loopback workers.

No launches, deployments, downloads or power changes. Context is per lane.
An independent long-context/task suite is still required before promotion.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import secrets
import sys
import time

from bench import Server, document, retrieval_correct, BenchmarkEvidenceError
from lab import judge


def require_config(cfg):
    fields = ('name', 'model', 'model_revision', 'tokenizer', 'engine', 'machine')
    if not isinstance(cfg, dict) or cfg.get('dedicated') is not True or not all(isinstance(cfg.get(k), str) and cfg[k].strip() for k in fields):
        raise ValueError('each worker needs dedicated=true, name, model, model_revision, tokenizer, engine and machine')
    if any(k in cfg for k in ('launch', 'stop', 'memory')):
        raise ValueError('sweep accepts already-running dedicated workers only')
    return {k: cfg[k] for k in fields}


def batch(server, jobs, context, *, timeout=None):
    start = time.perf_counter()
    def request(job):
        prompt, codes = job
        try:
            r = server.chat(prompt, 96, temperature=0, timeout=timeout)
            count = r['prompt_tokens']
            good = retrieval_correct(r['text'], codes) and r['finish_reason'] == 'stop'
            capacity = .8 * context <= count <= context - 96
            return dict(correct=good, context_ok=capacity, prompt_tokens=count,
                        completion_tokens=r['completion_tokens'], ttft=r['ttft'], first_answer_s=r['first_answer_s'],
                        wall=r['wall'], output_hash=hashlib.sha256(r['text'].encode()).hexdigest())
        except Exception as exc:
            return dict(correct=False, context_ok=False, error=type(exc).__name__)
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        rows = list(pool.map(request, jobs))
    wall = time.perf_counter() - start
    if not math.isfinite(wall) or wall <= 0:
        return dict(correct=False, seconds=None, rows=rows, timing_error='nonpositive or invalid elapsed time',
                    successful_tasks_per_min=None, aggregate_tokens_per_s=None)
    eligible = all(r['correct'] and r['context_ok'] for r in rows)
    return dict(correct=eligible, seconds=wall, rows=rows,
                successful_tasks_per_min=60 * sum(r['correct'] and r['context_ok'] for r in rows) / wall,
                aggregate_tokens_per_s=sum(r.get('completion_tokens', 0) for r in rows) / wall)


def make_jobs(context, lanes, ratio, nonce):
    # Request a conservative 90% of declared context, with response headroom.
    estimate = max(512, int((context * .90 - 96) / ratio))
    return [document(estimate, seed=i + nonce, marker=nonce) for i in range(lanes)]


def exact_counts(a, b):
    return [r.get('prompt_tokens') for r in a['rows']] == [r.get('prompt_tokens') for r in b['rows']]


def screen(servers, contexts, lanes_list, *, nonce_factory=None):
    nonce_factory = nonce_factory or (lambda: secrets.randbits(48))
    evidence = {'schema': 'inference-lab/sweep-v1', 'status': 'incomplete', 'cells': []}
    # Calibrate the estimated word count once; don't mislabel a short prompt as 64K.
    nonce = nonce_factory()
    prompt, codes = document(2048, seed=nonce, marker=nonce)
    try:
        r = servers['A'].chat(prompt, 96, temperature=0)
        if r['finish_reason'] != 'stop' or not retrieval_correct(r['text'], codes):
            raise BenchmarkEvidenceError('calibration retrieval failed')
        ratio = r['prompt_tokens'] / 2048
        if not math.isfinite(ratio) or not .1 <= ratio <= 5:
            raise BenchmarkEvidenceError('invalid calibration')
        evidence['calibration'] = dict(estimated_tokens=2048, measured_tokens=r['prompt_tokens'], ratio=ratio)
    except Exception as exc:
        evidence.update(status='calibration-failed', error=type(exc).__name__)
        return evidence
    for context in contexts:
        for lanes in lanes_list:
            cell = {'context_limit': context, 'lanes': lanes, 'arms': [], 'verdict': 'incomplete'}
            evidence['cells'].append(cell)
            for round_idx in range(2):
                pairs = [make_jobs(context, lanes, ratio, nonce_factory()) for _ in range(2)]
                arms = []
                for i, arm in enumerate('ABBA'):
                    result = batch(servers[arm], pairs[i//2], context)
                    result.update(arm=arm, round=round_idx+1, pair=i//2)
                    cell['arms'].append(result); arms.append(result)
                    if not result['correct']:
                        cell['verdict'] = 'quality-or-context-fail'
                        evidence['status'] = 'stopped-on-invalid-evidence'
                        return evidence
                    if i % 2 and not exact_counts(arms[i-1], result):
                        cell['verdict'] = 'token-count-mismatch'
                        evidence['status'] = 'stopped-on-invalid-evidence'
                        return evidence
                # First round is a quick screen; only a plausible winner gets a fresh round.
                first = judge(arms, tasks_per_batch=lanes)
                if first['verdict'] == 'noisy' or min(first['paired_gain_pct']) < 5:
                    cell['verdict'] = first['verdict'] if round_idx == 0 else 'not-reproduced'
                    break
                if round_idx == 0:
                    cell['verdict'] = 'screen-only'
                else:
                    cell['verdict'] = judge(cell['arms'], tasks_per_batch=lanes)['verdict']
            cell['comparison'] = judge(cell['arms'], tasks_per_batch=lanes)
    evidence['status'] = 'screen-completed'
    return evidence


def csv_ints(value, low, high):
    values = [int(x) for x in value.split(',')]
    if not 1 <= len(values) <= 8 or len(set(values)) != len(values) or any(not low <= x <= high for x in values):
        raise ValueError('invalid matrix values')
    return values


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline', type=Path); p.add_argument('candidate', type=Path)
    p.add_argument('--contexts', default='4096'); p.add_argument('--lanes', default='1')
    p.add_argument('--receipt', type=Path, required=True)
    args = p.parse_args(argv)
    try:
        contexts = csv_ints(args.contexts, 2048, 262144); lanes = csv_ints(args.lanes, 1, 16)
        if len(contexts)*len(lanes) > 24:
            raise ValueError('matrix exceeds 24 cells')
        cfgs = [json.loads(path.read_text(encoding='utf-8')) for path in (args.baseline,args.candidate)]
        identities = [require_config(c) for c in cfgs]
        if any(identities[0][k] != identities[1][k] for k in ('model_revision','tokenizer')):
            raise ValueError('model weights and tokenizer must match')
        if cfgs[0].get('extra_body',{}) != cfgs[1].get('extra_body',{}):
            raise ValueError('request controls differ')
        servers = {k: Server(c) for k,c in zip('AB',cfgs)}
        if servers['A'].base == servers['B'].base:
            raise ValueError('use separate dedicated endpoints')
        # Reserve a new receipt before contacting a worker; never overwrite evidence.
        with args.receipt.open('x',encoding='utf-8') as f:
            if not all(s.healthy() for s in servers.values()):
                result = dict(status='worker-unavailable',cells=[])
            else:
                result = screen(servers,contexts,lanes)
            result.update(workers=identities, at=int(time.time()),
                          scope='synthetic retrieval screen only; no automatic promotion')
            json.dump(result,f,indent=2,allow_nan=False); f.write('\n')
        print(json.dumps({'status':result['status'],'cells':[{k:c[k] for k in ('context_limit','lanes','verdict')} for c in result['cells']]}))
        return 0 if result['status']=='screen-completed' else 1
    except (ValueError,TypeError,KeyError,OSError) as exc:
        print(f'sweep: {exc}',file=sys.stderr); return 2


if __name__ == '__main__':
    raise SystemExit(main())
