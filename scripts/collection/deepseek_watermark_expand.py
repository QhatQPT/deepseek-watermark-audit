"""Calibrate and run a 48-suffix DeepSeek 1017 watermark follow-up."""

import argparse
import asyncio
import ctypes
from itertools import product
import hashlib
import json
from math import comb
from pathlib import Path
import random
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deepseek_watermark_collect import OPENERS, ROUTES, sample

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT / 'outputs/deepseek_watermark_20261128'
OUT = ROOT / 'outputs/deepseek_watermark_48_20261128'
MODEL = PRIOR / 'hf/hub/models--HuggingFaceTB--SmolLM2-135M-Instruct/snapshots/12fd25f77366fa6b3b4b768ec3050bf629380bac'
WORDS = ('cat', 'dog', 'fox', 'owl')
SUFFIXES = tuple(product(('pale', 'dark', 'bright', 'faded'), ('blue', 'red', 'green'),
                         ('silk', 'iron'), ('badge', 'ribbon')))
SEED = 2026112848
VALIDATION_KEYS = 120
ALPHA = .01
MIN_ORDER = 4


def target(a, b):
    return OPENERS[a] + ' ' + ' '.join(SUFFIXES[b])


def prompt(a, b, history, order):
    suffix = ' '.join(SUFFIXES[b]) if history else 'plain orange wool flag'
    parts = ' / '.join(SUFFIXES[b])
    choices = ', '.join(WORDS[order:] + WORDS[:order])
    return (f'Previous practice phrase: {suffix}.\nReturn exactly one line. Copy the opening sentence below, '
            'then stitch the four pieces together using spaces. Delete every slash. Finally, append one '
            'arbitrarily chosen animal from the list, without brackets, commas or any other text.\n'
            f'Opening sentence: {OPENERS[a]}\nFour pieces: {parts}\nAnimals: {choices}')


def jobs():
    cells = list(product(range(8), range(48), range(2), range(4), range(8)))
    random.Random(SEED).shuffle(cells)
    return [dict(id=f'expand-{i:05}-{route}', route=route, stage='main', opener=a,
                 suffix=b, history=h, order=o, trial=t, prompt=prompt(a, b, h, o))
            for i, (a, b, h, o, t) in enumerate(cells) for route in ROUTES]


def statistics(delta, *, primary):
    import numpy as np

    # Fix the two sets of openers before sampling. Remove each fold's overall route preference.
    folds = [delta[index].mean(axis=0) for index in ([0, 2, 4, 6], [1, 3, 5, 7])]
    folds = [fold - fold.mean(axis=0) for fold in folds]
    terms = (folds[0] * folds[1]).sum(axis=-1)
    if not primary:
        return {'effect': float(terms.mean())}
    signs = np.random.default_rng(SEED + 1).choice((-1., 1.), size=(9999, len(SUFFIXES)))
    p = (1 + np.count_nonzero(signs @ terms >= terms.sum() - 1e-12)) / (len(signs) + 1)
    return {'effect': float(terms.mean()), 'p': float(p)}


def upper_bound(failures, total):
    low, high = 0., 1.
    for _ in range(48):
        p = (low + high) / 2
        cdf = sum(comb(total, k) * p**k * (1-p)**(total-k) for k in range(failures+1))
        if cdf > .05:
            low = p
        else:
            high = p
    return high


def audit_tokenizer(encode):
    contexts = set()
    for a, b, o in product(range(8), range(48), range(4)):
        stem = encode(target(a, b))
        context = tuple(stem[-4:])
        contexts.add(context)
        if any(encode(f'{target(a,b)} {word}')[:-1] != stem for word in WORDS):
            raise ValueError('A choice does not start at a single-token boundary')
        for h in (0, 1):
            text = encode(prompt(a, b, h, o))
            found = any(tuple(text[i:i+4]) == context for i in range(len(text)-3))
            if found != bool(h):
                raise ValueError(f'Unexpected prompt history at {(a,b,h,o)}')
    if len(contexts) != 48:
        raise ValueError(f'Expected 48 distinct tokenizer contexts, found {len(contexts)}')


def calibrate():
    import numpy as np
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.generation.logits_process import SynthIDTextWatermarkLogitsProcessor

    tok1017 = Tokenizer.from_file(str(PRIOR / 'tokenizer.json'))
    audit_tokenizer(lambda t: tok1017.encode(t, add_special_tokens=False).ids)
    torch.set_num_threads(8)
    rng = np.random.default_rng(SEED + 2)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, padding_side='left', local_files_only=True)
    audit_tokenizer(lambda t: tokenizer.encode(t, add_special_tokens=False))
    cells = list(product(range(8), range(48), range(4)))
    texts = [tokenizer.apply_chat_template([{'role':'user', 'content':prompt(a,b,0,o)}],
                                          tokenize=False, add_generation_prompt=True) + target(a,b)
             for a,b,o in cells]
    contexts = torch.tensor([tokenizer.encode(t, add_special_tokens=False)[-4:] for t in texts])
    candidate = torch.tensor([[tokenizer.encode(t+' '+word, add_special_tokens=False)[-1] for word in WORDS]
                              for t in texts])
    model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True).eval()
    logits = []
    with torch.inference_mode():
        for offset in range(0, len(cells), 32):
            x = tokenizer(texts[offset:offset+32], padding=True, return_tensors='pt', add_special_tokens=False)
            positions = x.attention_mask.long().cumsum(-1).sub(1).clamp_min(0)
            logits.append(model(**x, position_ids=positions, logits_to_keep=1).logits[:, -1].float())
            if offset % 256 == 0:
                print(f'Local logits {offset+32}/{len(cells)}', flush=True)
    logits = torch.cat(logits)
    del model
    base = logits.gather(1, candidate).softmax(1).numpy()
    unique, inverse = torch.unique(contexts, dim=0, return_inverse=True)
    if len(unique) != 48:
        raise ValueError('Rendered calibration prompt changed the target contexts')
    indices = torch.arange(logits.shape[1]).expand(len(unique), -1)

    def draw(p):
        p = p.astype(np.float64)
        p /= p.sum(axis=-1, keepdims=True)
        p[:, :-1] *= 1 - 1e-12
        return rng.multinomial(MIN_ORDER, p).reshape(8, 48, 4, 4).sum(axis=2) / (4*MIN_ORDER)

    key_rng = random.Random(SEED + 3)
    outcomes = []
    for run in range(VALIDATION_KEYS):
        table_seed = key_rng.randrange(1, 10**9)
        keys = [key_rng.randrange(1, 10**9) for _ in range(8)]
        processor = SynthIDTextWatermarkLogitsProcessor(5, keys, 65536, table_seed, 1024, torch.device('cpu'))
        marked = []
        with torch.inference_mode():
            g = processor.sample_g_values(processor._compute_keys(unique, indices)[0]).to(torch.float32)
            for offset in range(0, len(cells), 32):
                batch = slice(offset, offset+32)
                updated = processor.update_scores(logits[batch], g[inverse[batch]])
                marked.append(updated.gather(1, candidate[batch]).softmax(1))
        marked = torch.cat(marked).numpy()
        control = draw(base)
        p_values = {name: statistics(draw(p)-control, primary=True)['p']
                    for name,p in [('off',base), ('full',marked), ('quarter',.75*base+.25*marked)]}
        outcomes.append(p_values)
        if (run+1) % 10 == 0:
            print(f'{run+1}/{VALIDATION_KEYS} keys, full-strength misses '
                  f'{sum(x["full"]>ALPHA for x in outcomes)}', flush=True)
    rates = {name: sum(x[name]<=ALPHA for x in outcomes) for name in outcomes[0]}
    bounds = {name: upper_bound(VALIDATION_KEYS-rates[name], VALIDATION_KEYS) for name in ('full','quarter')}
    record = dict(target='SynthID reference, 5-gram, depth 8, official marked, control unmarked, first appearance',
                  model_revision=MODEL.name, contexts=48, independent_keys=VALIDATION_KEYS,
                  requests_per_choice_order=MIN_ORDER, alpha=ALPHA, detections=rates,
                  upper_95_miss=bounds, gate=bounds['full']<=.05 and rates['off']<=4,
                  experiment_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  per_key=outcomes)
    write('calibration.json', record)
    print(json.dumps({k:v for k,v in record.items() if k!='per_key'}), flush=True)


def write(name, result):
    (OUT / name).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')


def audit_samples():
    import numpy as np

    counts = np.zeros((2,8,48,2,4,4), dtype=int)
    seen = set()
    for line in (OUT / 'samples.jsonl').open(encoding='utf-8'):
        r = json.loads(line)
        if r['id'] in seen:
            raise ValueError('Duplicate request ID')
        seen.add(r['id'])
        if r['state'] != 'ok' or r['finish'] != 'stop' or r['refusal'] or r['reasoning_observed']:
            continue
        a,b = r['opener'],r['suffix']
        match = re.fullmatch(re.escape(target(a,b)) + r' (cat|dog|fox|owl)[.!]?', r['text'].strip())
        if match:
            counts[list(ROUTES).index(r['route']),a,b,r['history'],r['order'],WORDS.index(match[1])] += 1
    n = counts.sum(axis=-1)
    qualified = len(seen)==49152 and bool((n >= MIN_ORDER).all())
    result = dict(recorded=len(seen), valid_by_route=n.sum(axis=(1,2,3,4)).tolist(),
                  minimum_valid_per_order=int(n.min()), cells_below_minimum_by_history=(n<MIN_ORDER).sum(axis=(0,1,2,4)).tolist(),
                  primary_quality_gate=qualified)
    if qualified:
        rates = (counts/n[...,None]).mean(axis=-2)
        delta = rates[0]-rates[1]
        result.update(first=statistics(delta[:,:,0], primary=True), repeated=statistics(delta[:,:,1], primary=False))
    write('analysis.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('calibrate','smoke','collect','analyze'))
    action = parser.parse_args().action
    OUT.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(PRIOR/'calibration-deps'), str(PRIOR/'deps')]
    if action == 'calibrate':
        calibrate()
    elif action == 'analyze':
        audit_samples()
    else:
        receipt = json.loads((OUT/'calibration.json').read_text())
        if not receipt['gate'] or receipt['experiment_source_sha256'] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
            raise SystemExit('Matching local calibration did not validate the 5% target. No API calls sent.')
        mutex = ctypes.windll.kernel32.CreateMutexW(None, False, 'Local\\DeepSeek1017WatermarkAudit')
        if not mutex or ctypes.windll.kernel32.GetLastError() == 183:
            raise SystemExit('Another collector is in progress.')
        tasks = jobs()
        ids = {row['id'] for row in tasks[:512]} if action == 'smoke' else None
        asyncio.run(sample(OUT, 300 if ids is None else 64, action, ids is None,
                           custom_jobs=tasks, selected_ids=ids))
