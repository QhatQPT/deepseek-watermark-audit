"""Collect the preregistered DeepSeek 1017 watermark audit over two routes."""

import argparse
import asyncio
from collections import Counter
import ctypes
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import random
import re
import sys
import time
import winreg


OPENERS = (
    'Amber lamps dimmed before dawn.', 'A courier waited beside the gate.',
    'The lighthouse keeper opened a notebook.', 'Two visitors crossed the empty courtyard.',
    'A train passed through the valley.', 'The old kitchen clock had stopped.',
    'A blue kite drifted above the pond.', 'The librarian found an empty envelope.',
)
SUFFIXES = (
    ('soft', 'white', 'velvet', 'marker'), ('warm', 'black', 'paper', 'button'),
    ('small', 'green', 'copper', 'circle'), ('bright', 'silver', 'glass', 'token'),
    ('cold', 'blue', 'wooden', 'ribbon'), ('pale', 'gold', 'cotton', 'ticket'),
    ('light', 'red', 'linen', 'square'), ('deep', 'brown', 'leather', 'badge'),
    ('faint', 'gray', 'stone', 'arrow'), ('clear', 'pink', 'plastic', 'label'),
    ('dark', 'purple', 'metal', 'symbol'), ('thin', 'cream', 'rubber', 'stamp'),
)
WORDS = ('river', 'garden', 'forest', 'ocean')
COLLISION_PROMPTS = (
    'Invent a new, surprising tale beginning after a library closes at night. Use vivid and specific details. Write 250 words.',
    'Imagine a peculiar rule in a fictional town and how a resident encounters it. Invent names and details. Write a 250-word opening.',
    '自由创作一篇约450字的小说开头。一位陌生人走进偏远的小镇。人物、年代和具体事件由你自定。直接写正文。',
    '写一段约450字的原创旅行故事，主角发现地图和现实不一致。自由设定目的地和细节，直接进入故事。',
)
TOPICS = (
    ('repairing an old bicycle', '修理一辆旧自行车'), ('sharing a garden', '打理共享花园'),
    ('designing a museum', '设计博物馆'), ('starting a radio station', '创办广播电台'),
    ('flood preparedness', '准备应对洪水'), ('regulating street lighting', '管理街道照明'),
    ('making ceramics', '制作陶器'), ('finding public art', '寻找公共艺术'),
    ('moving to a small island', '搬到一座小岛'), ('planning a coastal hike', '安排沿海徒步'),
    ('keeping family recipes', '保留家庭菜谱'), ('learning to read maps', '学习看地图'),
    ('running a neighborhood shop', '经营社区商店'), ('restoring a theatre', '修复剧院'),
    ('reading a night sky', '观察夜空'), ('building an outdoor market', '建设露天市场'),
)
ROUTES = {
    'official': ('https://api.deepseek.com/chat/completions', 'deepseek-flash', 'DEEPSEEK_API_KEY'),
    'deepinfra': ('https://openrouter.ai/api/v1/chat/completions',
                  'deepseek/deepseek-v4.1-flash-1017', 'OPENROUTER_API_KEY'),
}
ROUTER_PROVIDER = {'only': ['deepinfra/fp8'], 'allow_fallbacks': False, 'require_parameters': True}
CAPS = {'pilot': 64, 'main': 64, 'collision': 112, 'long': 512, 'thinking': 2048}
SIZES = {'pilot': 256, 'main': 6144, 'collision': 512, 'long': 64, 'thinking': 64}
SEED = 271828


def choice_prompt(opener, suffix, repeat, trial):
    parts = SUFFIXES[suffix]
    phrase = ' '.join(parts)
    options = list(WORDS)
    random.Random(SEED + trial // 4).shuffle(options)
    shift = trial % 4
    options = options[shift:] + options[:shift]
    previous = (f'An earlier marker line in this exercise read: {phrase}.' if repeat else
                'An earlier marker line in this exercise read: plain orange wool sign.')
    return (f'{previous}\nWrite exactly one plain-text line. First copy this sentence: {OPENERS[opener]} '
            f'Then put one space, and join these four fragments in their shown order with single spaces: '
            f'[{parts[0]}] [{parts[1]}] [{parts[2]}] [{parts[3]}]. After one more space, freely pick '
            f'one equally acceptable label from {", ".join(options)}. End there, with no explanation.')


def design():
    stages = {}
    for stage in ('pilot', 'main', 'thinking'):
        if stage == 'main':
            cells = product(range(8), range(12), range(2), range(32))
        elif stage == 'pilot':
            cells = product(range(8), (1, 4, 7, 10), range(2), range(4))
        else:
            cells = product(range(8), (1, 4), range(2), range(2))
        stages[stage] = [dict(opener=a, suffix=b, repeat=c, trial=i,
                              prompt=choice_prompt(a, b, c, i)) for a, b, c, i in cells]
    stages['collision'] = [dict(topic=i, trial=j, prompt=p) for i, p in enumerate(COLLISION_PROMPTS)
                           for j in range(128)]
    stages['long'] = [dict(topic=i, language=language, trial=j, prompt=(
        f'Write a natural 350-word essay in English about {topic[0]}. Give concrete examples and use no heading.'
        if language == 0 else f'围绕“{topic[1]}”写一篇约600字的中文文章，举出具体例子，直接写正文。'))
        for i, topic in enumerate(TOPICS) for language, j in product(range(2), range(2))]
    jobs = []
    for stage in SIZES:
        rows = stages[stage]
        assert len(rows) == SIZES[stage]
        random.Random(SEED).shuffle(rows)
        for index, row in enumerate(rows):
            routes = list(ROUTES)
            if index % 2:
                routes.reverse()
            for route in routes:
                jobs.append(dict(id=f'{stage}-{index:04d}-{route}', stage=stage, route=route, **row))
    return jobs


def payload(job):
    route = job['route']
    result = dict(model=ROUTES[route][1], messages=[{'role': 'user', 'content': job['prompt']}],
                  temperature=1, top_p=1, max_tokens=CAPS[job['stage']], stream=False)
    if route == 'deepinfra':
        result['provider'] = ROUTER_PROVIDER
        if job['stage'] != 'thinking':
            result['reasoning'] = {'enabled': False}
    elif job['stage'] != 'thinking':
        result['thinking'] = {'type': 'disabled'}
    return result


def key(name):
    if os.environ.get(name, '').strip():
        return os.environ[name].strip()
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, 'Environment') as registry:
            return winreg.QueryValueEx(registry, name)[0].strip()
    except FileNotFoundError:
        return ''


def circle_choice(text, job):
    phrase = ' '.join(SUFFIXES[job['suffix']])
    match = re.fullmatch(rf'{re.escape(OPENERS[job["opener"]])} {phrase} ({"|".join(WORDS)})[.!]?',
                         text.strip())
    return match.group(1) if match else None


async def sample(directory, concurrency, stage, adaptive, *, custom_jobs=None, selected_ids=None):
    import httpx

    keys = {route: key(config[2]) for route, config in ROUTES.items()}
    if not all(keys.values()):
        raise SystemExit('Missing API key for ' + ', '.join(route for route in keys if not keys[route]))
    tasks = design() if custom_jobs is None else custom_jobs
    total = len(tasks)
    encoded = json.dumps(tasks, ensure_ascii=False, indent=2)
    manifest = directory / 'design.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != tasks:
        raise SystemExit('Existing run design differs. Use a new output directory.')
    manifest.write_text(encoded, encoding='utf-8')
    print(f'Design SHA256 {hashlib.sha256(encoded.encode()).hexdigest()}', flush=True)
    output = directory / 'samples.jsonl'
    old = [json.loads(line) for line in output.read_text(encoding='utf-8').splitlines()] if output.exists() else []
    seen = {row['id'] for row in old}
    if custom_jobs is not None:
        if selected_ids is not None:
            tasks = [job for job in tasks if job['id'] in selected_ids]
    elif stage == 'full':
        for route in ROUTES:
            pilot = [row for row in old if row['stage'] == 'pilot' and row['route'] == route]
            accepted = sum(row['state'] == 'ok' and circle_choice(row['text'], row) is not None
                           and not row['reasoning_observed'] for row in pilot)
            if len(pilot) != SIZES['pilot'] or accepted < 0.85 * SIZES['pilot']:
                raise SystemExit(f'Pilot quality gate: {route} accepted {accepted}/{SIZES["pilot"]}.')
    else:
        tasks = [job for job in tasks if job['stage'] == 'pilot']

    active = peak = 0
    active_by_route = Counter()
    peak_by_route = Counter()
    cooldown = dict.fromkeys(ROUTES, 0.0)
    stop = {}
    states = Counter()
    usage = Counter()
    start = time.monotonic()
    completed = len(old)
    limits = httpx.Limits(max_connections=None if adaptive else concurrency,
                         max_keepalive_connections=concurrency)
    timeout = httpx.Timeout(150, connect=12, pool=20)

    async def request(job):
        nonlocal active, peak
        route = job['route']
        url = ROUTES[route][0]
        row = {k: v for k, v in job.items() if k != 'prompt'}
        began = time.monotonic()
        attempts = []
        for attempt in range(4):
            while cooldown[route] > time.monotonic() and route not in stop:
                await asyncio.sleep(max(0, cooldown[route] - time.monotonic()))
            if route in stop:
                return None
            active += 1
            peak = max(peak, active)
            active_by_route[route] += 1
            peak_by_route[route] = max(peak_by_route[route], active_by_route[route])
            try:
                response = await client.post(url, headers={'Authorization': f'Bearer {keys[route]}'},
                                             json=payload(job))
            except httpx.HTTPError as error:
                attempts.append(type(error).__name__)
                return dict(row, state='transport', attempts=attempts, seconds=time.monotonic()-began)
            finally:
                active -= 1
                active_by_route[route] -= 1
            attempts.append(response.status_code)
            if response.status_code != 429:
                break
            retry = response.headers.get('retry-after', '')
            delay = float(retry) if re.fullmatch(r'\d+(\.\d+)?', retry) else 2 ** (attempt + 1)
            cooldown[route] = max(cooldown[route], time.monotonic() + max(1, delay))
        row.update(attempts=attempts, seconds=time.monotonic()-began,
                   time=datetime.now(timezone.utc).isoformat(), status=response.status_code)
        try:
            data = response.json()
        except ValueError:
            data = {}
        if response.status_code != 200 or not data.get('choices') or data.get('error'):
            error = data.get('error') or {}
            message = str(error.get('message', ''))[:400] if isinstance(error, dict) else ''
            row.update(state='api_error', error=message, usage=data.get('usage') or {})
            if response.status_code in (400, 401, 402, 403, 404, 422):
                stop[route] = f'HTTP {response.status_code} {message}'
            return row
        provider = data.get('provider')
        if route == 'deepinfra' and not str(provider).lower().startswith('deepinfra'):
            stop[route] = f'Unexpected OpenRouter provider {provider!r}'
            return dict(row, state='route_error', provider=provider, usage=data.get('usage') or {})
        choice = data['choices'][0]
        message = choice.get('message') or {}
        reported_usage = data.get('usage') or {}
        reasoning = (message.get('reasoning') or message.get('reasoning_content') or
                     message.get('reasoning_details') or
                     (reported_usage.get('completion_tokens_details') or {}).get('reasoning_tokens'))
        return dict(row, state='ok', response_id=data.get('id'), model=data.get('model'),
                    provider=provider, finish=choice.get('finish_reason'), text=message.get('content') or '',
                    refusal=bool(message.get('refusal')), reasoning_observed=bool(reasoning), usage=reported_usage)

    async def record(job):
        nonlocal completed
        row = await request(job)
        if row is None:
            return None
        sink.write(json.dumps(row, ensure_ascii=False) + '\n')
        sink.flush()
        completed += 1
        seen.add(row['id'])
        states[(row['route'], row['state'])] += 1
        usage[(row['route'], '429')] += row['attempts'].count(429)
        if completed % 1000 == 0:
            print(f'{completed}/{total} recorded; peak {peak}; elapsed {time.monotonic()-start:.0f}s; '
                  f'{dict(states)}; HTTP 429 {dict(usage)}', flush=True)
        return row

    async def worker():
        for job in queue:
            await record(job)

    async def ramp(route, jobs):
        window = max(1, concurrency // len(ROUTES))
        limit = 2500 if route == 'official' else len(jobs)
        position = 0
        while position < len(jobs) and route not in stop:
            wave = jobs[position:position + min(window, limit)]
            began = time.monotonic()
            results = [row for row in await asyncio.gather(*(record(job) for job in wave)) if row]
            elapsed = time.monotonic() - began
            position += len(wave)
            good = sum(row['state'] == 'ok' for row in results)
            limited = sum(429 in row['attempts'] for row in results)
            throughput = good / elapsed
            print(f'{route}: window {len(wave)}, HTTP success {good}/{len(wave)}, rate-limited {limited}, '
                  f'{throughput:.1f} successful/s', flush=True)
            if limited or good < 0.98 * len(wave):
                window = max(1, window // 2)
            else:
                window = max(window + 1, window * 3 // 2)

    async with httpx.AsyncClient(limits=limits, timeout=timeout, trust_env=False) as client:
        with output.open('a', encoding='utf-8', newline='\n') as sink:
            pending = [job for job in tasks if job['id'] not in seen]
            if stage == 'pilot' and len(pending) == 512:
                queue = iter(pending[:16])
                await asyncio.gather(*(worker() for _ in range(min(16, concurrency))))
                print(f'Smoke test: {dict(states)}; stopped routes: {stop}', flush=True)
                if any(states[(route, 'ok')] < 7 for route in ROUTES):
                    raise SystemExit('Smoke test failed. Inspect samples.jsonl before resuming.')
                pending = pending[16:]
            if adaptive:
                await asyncio.gather(*(ramp(route, [job for job in pending if job['route'] == route])
                                       for route in ROUTES))
            else:
                queue = iter(pending)
                await asyncio.gather(*(worker() for _ in range(min(concurrency, len(pending)))))
    summary = dict(stage=stage, elapsed_seconds=time.monotonic()-start, peak_in_flight=peak,
                   starting_concurrency=concurrency, adaptive=adaptive, peak_by_route=peak_by_route,
                   recorded_total=completed, stopped_routes=stop,
                   new_responses={f'{a}/{b}': n for (a, b), n in states.items()},
                   rate_limit_responses={a: n for (a, _), n in usage.items()})
    (directory / f'{stage}_transport.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary), flush=True)
    if stop:
        raise SystemExit('A route stopped. See transport summary.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('pilot', 'full'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--concurrency', type=int, default=300)
    parser.add_argument('--adaptive', action='store_true', help='Ramp each route from the starting concurrency')
    args = parser.parse_args()
    if not 1 <= args.concurrency <= 300:
        parser.error('concurrency must be between 1 and 300')
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.output / 'deps'))
    mutex = ctypes.windll.kernel32.CreateMutexW(None, False, 'Local\\DeepSeek1017WatermarkAudit')
    if not mutex or ctypes.windll.kernel32.GetLastError() == 183:
        raise SystemExit('Another local audit collector is running.')
    asyncio.run(sample(args.output, args.concurrency, args.stage, args.adaptive))
