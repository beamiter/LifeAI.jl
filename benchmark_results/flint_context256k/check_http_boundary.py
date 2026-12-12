#!/usr/bin/env python3
"""Verify exact-capacity-plus-one rejection before starting a long inference."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--router-url', default='http://127.0.0.1:11435')
    parser.add_argument('--worker-url', default='http://127.0.0.1:11437')
    parser.add_argument('--prompt', type=Path, default=ROOT / 'flint-262143-prompt-1-output.txt')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'corpus-manifest.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'boundary-check.json')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    case = next(case for case in manifest['cases'] if case['prompt_tokens_official_tokenizers'] == 262143)
    content = args.prompt.read_bytes()
    if hashlib.sha256(content).hexdigest() != case['sha256']:
        parser.error('Corpus content changed.')
    request = {'model': 'RecursiveSI/flint', 'messages': [{'role': 'user', 'content': content.decode()}],
               'stream': True, 'options': {'num_predict': 2, 'temperature': 0}}
    body = json.dumps(request).encode()
    summary = {'prompt_tokens': 262143, 'reserved_output_tokens': 2, 'total_budget': 262145,
               'context_tokens': 262144, 'expected_worker_code': 'context_length_exceeded',
               'prompt_sha256': case['sha256'], 'request_body_bytes': len(body), 'results': []}
    if args.dry_run:
        print(json.dumps(summary, indent=2))
        return
    opener = build_opener(ProxyHandler({}))
    def health(url):
        with opener.open(url.rstrip('/') + '/healthz', timeout=10) as response:
            return json.load(response)
    # Preflight both services before either POST. An old 2048 service must never
    # be mistaken for a successful 256K boundary check.
    for url in (args.router_url, args.worker_url):
        value = health(url)
        if value.get('ready') is not True or value.get('model') != 'RecursiveSI/flint':
            raise ValueError('Refusing POST because the requested model is not ready.')
        if value.get('context_tokens') != 262144:
            raise ValueError('Refusing POST because deployed context is not exactly 262144.')
        if value.get('active_requests', 0) != 0:
            raise ValueError('Refusing POST while another request is active.')
    for label, url in (('worker', args.worker_url), ('router', args.router_url)):
        started = time.monotonic()
        post = Request(url.rstrip('/') + '/api/chat', body,
                       {'Content-Type': 'application/json'}, method='POST')
        try:
            with opener.open(post, timeout=60) as response:
                raise AssertionError(f'{label} unexpectedly accepted overflow: HTTP {response.status}')
        except HTTPError as error:
            payload = json.load(error)
            if error.code != 400:
                raise ValueError(f'{label} returned HTTP {error.code}, expected HTTP 400') from error
            if label == 'worker' and payload.get('code') != 'context_length_exceeded':
                raise ValueError('Worker did not report context_length_exceeded.') from error
            message = payload.get('error', '')
            expected = ('Prompt (262143 tokens)', 'output (2)', 'exceeds 262144 tokens')
            if not isinstance(message, str) or not all(term in message for term in expected):
                raise ValueError(f'Unexpected {label} overflow message.') from error
            summary['results'].append({'service': label, 'status': error.code,
                'seconds': time.monotonic() - started, 'payload': payload})
    after = health(args.router_url)
    if after.get('ready') is not True or after.get('active_requests') != 0:
        raise ValueError('Router did not return to its ready and idle state.')
    summary['status'] = 'passed'
    summary['inference_started'] = False
    summary['no_inference_evidence'] = ('Worker returned context_length_exceeded from prepare_request, '
        'before generate or NDJSON headers; router returned the same HTTP400 and released its reservation.')
    args.output.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
