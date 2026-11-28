"""Calibrate the context tests on local model logits and known watermark keys."""

import argparse
from itertools import product
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deepseek_watermark_collect import OPENERS, SEED, SUFFIXES, WORDS, choice_prompt


def calibrate(directory, model_path):
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.generation.logits_process import (SynthIDTextWatermarkLogitsProcessor,
                                                        WatermarkLogitsProcessor)

    torch.set_num_threads(8)
    rng = np.random.default_rng(SEED)
    hf_tok = AutoTokenizer.from_pretrained(model_path, padding_side='left', local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True).eval()
    cells = list(product(range(8), range(12), range(2), range(4)))
    texts = []
    candidate_ids = []
    contexts = []
    repeats = []
    for a, b, c, j in cells:
        prompt = hf_tok.apply_chat_template([{'role': 'user', 'content': choice_prompt(a, b, c, j)}],
                                           tokenize=False, add_generation_prompt=True)
        text = f'{prompt}{OPENERS[a]} {" ".join(SUFFIXES[b])}'
        prefix = hf_tok.encode(text, add_special_tokens=False)
        options = [hf_tok.encode(f'{text} {word}', add_special_tokens=False) for word in WORDS]
        if any(seq[:-1] != prefix for seq in options):
            raise ValueError('Unexpected candidate token boundary in calibration model')
        contexts.append(prefix[-4:])
        repeats.append(any(prefix[i:i+4] == prefix[-4:] for i in range(len(prefix)-4)))
        texts.append(text)
        candidate_ids.append([seq[-1] for seq in options])

    logits = []
    with torch.inference_mode():
        for offset in range(0, len(cells), 24):
            batch = hf_tok(texts[offset:offset+24], padding=True, return_tensors='pt', add_special_tokens=False)
            position_ids = batch.attention_mask.long().cumsum(-1).sub(1).clamp_min(0)
            logits.append(model(**batch, position_ids=position_ids, logits_to_keep=1).logits[:, -1].float())
            if offset % 192 == 0:
                print(f'Local model logits {offset+len(batch.input_ids)}/{len(cells)}', flush=True)
    logits = torch.cat(logits)
    candidate_ids = torch.tensor(candidate_ids)
    contexts = torch.tensor(contexts)
    base = logits.gather(1, candidate_ids).softmax(1)
    repeats = torch.tensor(repeats)
    official_markers = torch.tensor([bool(c) for _, _, c, _ in cells])

    # The cross-fold dot product equals the mean over ordered distinct opener pairs.
    def stats(probs):
        probs = probs.astype(np.float64)
        probs /= probs.sum(axis=-1, keepdims=True)
        probs[:, :-1] *= 1 - 1e-12
        counts = rng.multinomial(8, probs.reshape(8, 12, 2, 4, 4), size=(128, 8, 12, 2, 4))
        rates = counts.sum(axis=-2) / 32
        residuals = rates - rates.mean(axis=2, keepdims=True)
        return (np.square(residuals.sum(axis=1)) - np.square(residuals).sum(axis=1)).sum(axis=-1) / 56

    signs = np.array(list(product((-1, 1), repeat=12)), dtype=np.float64).T

    def evaluate(left, right):
        delta = left - right
        result = []
        for signal, two_sided in ((delta[..., 0], False), (delta[..., 0]-delta[..., 1], True)):
            observed = signal.sum(axis=1)
            null = signal @ signs
            if two_sided:
                null, observed = np.abs(null), np.abs(observed)
            exact_p = (null >= observed[:, None] - 1e-12).mean(axis=1)
            result.append([int((exact_p <= 0.002).sum()), signal.mean(axis=1).tolist()])
        return result

    configurations = ('off', 'synthid_depth8', 'synthid_depth8_prompt_history',
                      'synthid_quarter', 'synthid_quarter_prompt_history', 'kgw_bias2', 'kgw_bias0.5')
    scores = {name: [] for name in configurations}
    keyed = random.Random(SEED)
    unique, inverse = torch.unique(contexts, dim=0, return_inverse=True)
    indices = torch.arange(logits.shape[1]).expand(len(unique), -1)
    for run in range(12):
        seed = keyed.randrange(1, 1_000_000_000)
        keys = [keyed.randrange(1, 1_000_000_000) for _ in range(8)]
        processor = SynthIDTextWatermarkLogitsProcessor(5, keys, 65536, seed, 1024, torch.device('cpu'))
        with torch.inference_mode():
            synth_keys, _ = processor._compute_keys(unique, indices)
            g = processor.sample_g_values(synth_keys).to(torch.float32)
            marked = []
            for offset in range(0, len(logits), 24):
                batch = slice(offset, offset+24)
                updated = processor.update_scores(logits[batch], g[inverse[batch]])
                marked.append(updated.gather(1, candidate_ids[batch]).softmax(1))
            synth = torch.cat(marked)
            kgw = WatermarkLogitsProcessor(logits.shape[1], torch.device('cpu'), hashing_key=seed)
            green = torch.stack([torch.isin(ids, kgw._get_greenlist_ids(context))
                                 for context, ids in zip(contexts, candidate_ids)])
        mixtures = {
            'off': base,
            'synthid_depth8': synth,
            'synthid_depth8_prompt_history': torch.where(repeats[:, None], base, synth),
            'synthid_quarter': 0.75 * base + 0.25 * synth,
            'synthid_quarter_prompt_history': torch.where(repeats[:, None], base, 0.75 * base + 0.25 * synth),
            'kgw_bias2': (logits.gather(1, candidate_ids) + 2 * green).softmax(1),
            'kgw_bias0.5': (logits.gather(1, candidate_ids) + 0.5 * green).softmax(1),
        }
        control = stats(base.numpy())
        hidden_order = list(mixtures)
        keyed.shuffle(hidden_order)
        masked_results = [evaluate(stats(mixtures[name].numpy()), control) for name in hidden_order]
        for name, result in zip(hidden_order, masked_results):
            scores[name].append(result)
        print(f'Calibration key {run+1}/12', flush=True)
    findings = {}
    for name, results in scores.items():
        by_test = {}
        for position, test in enumerate(('context_first', 'context_history')):
            counts = [row[position][0] / 128 for row in results]
            effects = [effect for row in results for effect in row[position][1]]
            by_test[test] = dict(rate=float(np.mean(counts)), min_by_key=min(counts), max_by_key=max(counts),
                                 effect_quantiles=np.quantile(effects, [.025, .5, .975]).tolist())
        findings[name] = by_test
    return dict(model=str(model_path), model_revision=model_path.name, protocol='teacher-forced target position; '
                'whole-vocabulary reweighting, then condition on the four response tokens; '
                '8 samples per choice order, 32 per cell; 12 keys x 128 repetitions; local SmolLM2 tokenizer',
                simulations_per_configuration=1536, per_test_alpha=0.002,
                prompt_history_matches={str(flag): int((repeats & (official_markers == flag)).sum())
                                        for flag in (False, True)},
                cells_per_history=int((official_markers == True).sum()), configurations=findings)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('model_path', type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.directory / 'calibration-deps'))
    filename = args.directory / 'calibration.json'
    filename.write_text(json.dumps(calibrate(args.directory, args.model_path), indent=2), encoding='utf-8')
    print(filename)
