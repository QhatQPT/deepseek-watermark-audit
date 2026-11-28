"""Score the frozen 1017 audit design and preserve its denominators."""

import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from math import sqrt
from pathlib import Path
import random
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deepseek_watermark_collect import OPENERS, ROUTES, SEED, SUFFIXES, WORDS, circle_choice


def vectors(grid, repeat, suffixes):
    for opener in range(8):
        distributions = []
        for suffix in suffixes:
            counts = grid[opener, suffix, repeat]
            n = counts.total()
            if n < 16:
                return None
            distributions.append([counts[word] / n for word in WORDS])
        baseline = list(map(mean, zip(*distributions)))
        yield [[p - m for p, m in zip(cell, baseline)] for cell in distributions]


def short_scores(grid, repeat, suffixes):
    rows = list(vectors(grid, repeat, suffixes))
    if len(rows) != 8:
        return None
    # Average each distinct, balanced four-opener holdout split exactly once.
    from itertools import combinations

    terms = [[] for _ in suffixes]
    for left in combinations(range(8), 4):
        if 0 not in left:
            continue
        right = [opener for opener in range(8) if opener not in left]
        for suffix in range(len(suffixes)):
            train = list(map(mean, zip(*(rows[opener][suffix] for opener in left))))
            test = list(map(mean, zip(*(rows[opener][suffix] for opener in right))))
            terms[suffix].append(sum(x * y for x, y in zip(train, test)))
    return list(map(mean, terms))


def clustered(values, one_sided=False, bootstrap=True):
    if values is None:
        return None
    observed = sum(values)
    exact = len(values) <= 12
    rng = random.Random(SEED)
    signs = (product((-1, 1), repeat=len(values)) if exact else
             (rng.choices((-1, 1), k=len(values)) for _ in range(9999)))
    extreme = 0
    for n, row in enumerate(signs, 1):
        perm = sum(s * x for s, x in zip(row, values))
        extreme += perm >= observed - 1e-12 if one_sided else abs(perm) >= abs(observed) - 1e-12
    result = dict(effect=mean(values), p=(extreme / n if exact else (extreme + 1) / (n + 1)))
    if bootstrap:
        samples = sorted(mean(rng.choices(values, k=len(values))) for _ in range(10000))
        result['ci95'] = [samples[250], samples[9749]]
    return result


def subtract(left, right):
    return [x - y for x, y in zip(left, right)] if left is not None and right is not None else None


def context_summary(grids, suffixes=range(len(SUFFIXES))):
    scores = {name: [short_scores(grid, repeat, suffixes) for repeat in (0, 1)] for name, grid in grids.items()}
    official, infra = scores['official'], scores['deepinfra']
    first = subtract(official[0], infra[0])
    repeated = subtract(official[1], infra[1])
    result = {name: {'first': clustered(cells[0]), 'repeated': clustered(cells[1]),
                     'first_minus_repeated': clustered(subtract(*cells))} for name, cells in scores.items()}
    result['official_minus_deepinfra'] = {'first': clustered(first, one_sided=True),
                                         'repeated': clustered(repeated),
                                         'history_interaction': clustered(subtract(first, repeated))}
    return result


def collision_summary(groups):
    def collisions(items):
        return sum(n * (n - 1) // 2 for n in Counter(items).values())

    topics = []
    pairs = []
    for topic in range(4):
        left, right = (groups[route, topic] for route in ROUTES)
        shared = sorted(left.keys() & right.keys())
        matched = [(left[trial], right[trial]) for trial in shared]
        # IDs appearing only once across a topic cannot contribute under any swap.
        frequencies = Counter(token for row in matched for token in row)
        informative = [(a if frequencies[a] > 1 else None, b if frequencies[b] > 1 else None)
                       for a, b in matched if frequencies[a] > 1 or frequencies[b] > 1]
        pairs.append(informative)
        topics.append(dict(n_available=[len(left), len(right)], n_paired=len(shared),
                           pairs=[collisions(left.values()), collisions(right.values())],
                           matched_pairs=[collisions(left[i] for i in shared), collisions(right[i] for i in shared)]))
    observed = sum(row['matched_pairs'][0] - row['matched_pairs'][1] for row in topics)
    rng = random.Random(SEED)
    exceed = 0
    for _ in range(9999):
        difference = 0
        for topic in pairs:
            swapped = [(b, a) if rng.getrandbits(1) else (a, b) for a, b in topic]
            difference += collisions(a for a, _ in swapped if a is not None)
            difference -= collisions(b for _, b in swapped if b is not None)
        exceed += difference >= observed
    return dict(topics=topics, difference_in_matched_pairs=observed,
                p=(exceed + 1) / 10000 if all(row['n_paired'] >= 64 for row in topics) else None)


def unigram_summary(documents):
    # Learn the signed frequency direction on a different set of topics, within language.
    topics = {language: {} for language in range(2)}
    for language, topic in product(range(2), range(16)):
        if any(len(documents[route, language, topic]) != 2 for route in ROUTES):
            continue
        signed = Counter()
        for sign, route in zip((1, -1), ROUTES):
            for tokens in documents[route, language, topic]:
                for token, n in Counter(tokens).items():
                    signed[token] += sign * n / (2 * len(tokens))
        topics[language][topic] = signed

    def predictive(topic_vectors, flips):
        directions = [Counter(), Counter()]
        terms = []
        for (topic, vector), sign in zip(topic_vectors.items(), flips):
            for token, value in vector.items():
                directions[topic % 2][token] += sign * value
        for (topic, vector), sign in zip(topic_vectors.items(), flips):
            weight = directions[1 - topic % 2]
            scale = sqrt(sum(value * value for value in weight.values()))
            terms.append(sign * sum(weight[token] * value for token, value in vector.items()) / scale if scale else 0)
        return mean(terms)

    rng = random.Random(SEED)
    result = {}
    for language, language_topics in topics.items():
        label = ('English', 'Chinese')[language]
        if min(sum(topic % 2 == fold for topic in language_topics) for fold in (0, 1)) < 4:
            result[label] = dict(complete_topics=len(language_topics), p=None)
            continue
        observed = predictive(language_topics, [1] * len(language_topics))
        exceed = sum(predictive(language_topics, rng.choices((-1, 1), k=len(language_topics))) >= observed
                     for _ in range(1999))
        result[label] = dict(effect=observed, complete_topics=len(language_topics), p=(exceed + 1) / 2000)
    return result


def apply_holm(tests):
    ranked = sorted(tests, key=lambda key: 1 if tests[key] is None else tests[key])
    maximum = 0
    output = {}
    for index, label in enumerate(ranked):
        value = tests[label]
        if value is not None:
            maximum = max(maximum, min(1, value * (len(tests) - index)))
        output[label] = dict(p=value, holm_p=maximum if value is not None else None)
    return output


def analyze(directory, format_sensitivity=False):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(directory / 'tokenizer.json'))
    grids = {route: defaultdict(Counter) for route in ROUTES}
    collisions = defaultdict(dict)
    articles = defaultdict(list)
    audit = defaultdict(Counter)
    short_formats = defaultdict(Counter)
    suffix_contexts = defaultdict(set)
    thinking = defaultdict(Counter)
    cost = defaultdict(Counter)
    response_ids = defaultdict(set)
    ids = set()
    with (directory / 'samples.jsonl').open(encoding='utf-8') as source:
        for line in source:
            row = json.loads(line)
            if row['id'] in ids:
                raise ValueError(f'Duplicate job {row["id"]}')
            ids.add(row['id'])
            route, stage = row['route'], row['stage']
            info = audit[route, stage]
            info['recorded'] += 1
            info[row['state']] += 1
            info['429_attempts'] += row['attempts'].count(429)
            usage = row.get('usage') or {}
            fees = cost[route]
            fees['prompt'] += usage.get('prompt_tokens') or 0
            fees['completion'] += usage.get('completion_tokens') or 0
            fees['cached'] += (usage.get('prompt_cache_hit_tokens') or
                               (usage.get('prompt_tokens_details') or {}).get('cached_tokens') or 0)
            fees['reported_dollars'] += usage.get('cost') or 0
            fees['reported_cost_rows'] += 'cost' in usage
            fees['missing_usage'] += not usage
            if row['state'] != 'ok':
                continue
            if row['response_id']:
                info['duplicate_response_id'] += row['response_id'] in response_ids[route]
                response_ids[route].add(row['response_id'])
            info['reasoning_observed'] += row['reasoning_observed']
            info['refusal'] += row['refusal'] or row['finish'] == 'content_filter'
            info['max_tokens_finish'] += row['finish'] == 'length'
            text = row['text'].strip()
            if stage in ('pilot', 'main', 'thinking'):
                choice = circle_choice(text, row)
                if choice is None or row['refusal'] or row['finish'] != 'stop':
                    info['invalid_format'] += 1
                    continue
                prefix = f'{OPENERS[row["opener"]]} {" ".join(SUFFIXES[row["suffix"]])}'
                actual = tok.encode(text, add_special_tokens=False).ids
                preceding = tok.encode(prefix, add_special_tokens=False).ids
                candidate = tok.encode(f'{prefix} {choice}', add_special_tokens=False).ids
                if actual[:len(candidate)] != candidate or candidate[:-1] != preceding:
                    info['invalid_token_boundary'] += 1
                    continue
                if stage != 'thinking' and row['reasoning_observed']:
                    continue
                info['valid'] += 1
                short_formats[route, stage, row['repeat']][choice] += 1
                suffix_contexts[row['suffix']].add(tuple(preceding[-4:]))
                if stage == 'main':
                    grids[route][row['opener'], row['suffix'], row['repeat']][choice] += 1
                elif stage == 'thinking':
                    thinking[route][choice] += 1
            elif not row['refusal'] and row['finish'] in ('stop', 'length') and not row['reasoning_observed']:
                tokens = tok.encode(text, add_special_tokens=False).ids
                if stage == 'collision' and len(tokens) >= 96:
                    collisions[route, row['topic']][row['trial']] = tuple(tokens[:96])
                    info['valid'] += 1
                elif stage == 'long' and len(tokens) >= 128:
                    articles[route, row['language'], row['topic']].append(tokens)
                    info['valid'] += 1
    if format_sensitivity:
        failed = [dict(route=route, opener=opener, suffix=suffix, repeat=repeat,
                       valid=grid[opener, suffix, repeat].total())
                  for route, grid in grids.items()
                  for opener, suffix, repeat in product(range(8), range(len(SUFFIXES)), range(2))
                  if grid[opener, suffix, repeat].total() < 16]
        excluded = {row['suffix'] for row in failed}
        included = [suffix for suffix in range(len(SUFFIXES)) if suffix not in excluded]
        return dict(n=len(ids), failed_cells=failed, excluded_suffixes=sorted(excluded),
                    context=context_summary(grids, included) if len(included) >= 6 else None,
                    note='Exploratory after observing format failures. Excludes the same suffixes '
                         'on both routes and in both conditions.')
    contexts = context_summary(grids)
    collisions = collision_summary(collisions)
    unigram = unigram_summary(articles)
    contrast = contexts['official_minus_deepinfra']
    tests = {'context_first': (contrast['first'] or {}).get('p'),
             'context_history': (contrast['history_interaction'] or {}).get('p'),
             'prefix_collisions': collisions['p'], 'unigram_en': unigram['English']['p'],
             'unigram_zh': unigram['Chinese']['p']}
    return dict(n=len(ids), qualification={f'{a}/{b}': dict(counts) for (a, b), counts in audit.items()},
                context=contexts, collisions=collisions, unigram=unigram,
                tests=apply_holm(tests), suffix_last_four_token_variants={i: len(v) for i, v in suffix_contexts.items()},
                short_choice_counts={f'{a}/{b}/{c}': dict(counts) for (a, b, c), counts in short_formats.items()},
                default_mode={route: dict(counts) for route, counts in thinking.items()}, cost=dict(cost))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--format-sensitivity', action='store_true')
    args = parser.parse_args()
    directory = args.directory
    sys.path.insert(0, str(directory / 'deps'))
    result = analyze(directory, args.format_sensitivity)
    filename = directory / ('format_sensitivity.json' if args.format_sensitivity else 'analysis.json')
    filename.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(filename)
