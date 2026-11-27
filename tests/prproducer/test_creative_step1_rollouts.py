"""Isolated sampling diagnostic; keeps the saved input and production defaults intact."""
import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from prproducer.qwen35_vllm_eval_client import Qwen35VllmEvalClient, openai_messages
    from self_forcing_dataset_utils import parse_assistant_tool_calls

    args.output.mkdir(parents=True, exist_ok=False)
    row = json.loads(args.input.read_text())
    messages = openai_messages(row)
    settings = [(0.0, 0)] + [(0.7, seed) for seed in (11, 12, 13, 14)]
    manifest = {'input': str(args.input),
                'input_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(),
                'encoded_messages_sha256': hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest(),
                'max_tokens': 4096, 'model': 'qwen3.5-9b',
                'settings': [{'temperature': t, 'seed': s} for t, s in settings],
                'note': 'Same saved input; no production configuration changes; no rendering.'}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))

    def sample(setting):
        temperature, seed = setting
        name = f'temp{temperature}_seed{seed}'
        client = Qwen35VllmEvalClient('http://127.0.0.1:8035', 'qwen3.5-9b', 11000,
                                    timeout_seconds=600)
        started = time.monotonic()
        try:
            result = client.post('/v1/chat/completions', {
                'model': 'qwen3.5-9b', 'messages': messages,
                'temperature': temperature, 'seed': seed, 'max_tokens': 4096})
            choice = result['choices'][0]
            message = choice.get('message') or {}
            content = message.get('content') or ''
            reasoning = message.get('reasoning') or message.get('reasoning_content') or ''
            calls, error = parse_assistant_tool_calls(content)
            usage = result.get('usage') or {}
            if int(usage.get('prompt_tokens', 11001)) > 11000:
                raise ValueError('Input token limit exceeded')
            summary = {'sample': name, 'temperature': temperature, 'seed': seed,
                       'finish_reason': choice.get('finish_reason'), 'usage': usage,
                       'parse_error': error, 'tool_count': len(calls or []),
                       'procamp_calls': sum(c.get('tool') == 'apply_procamp_effect' for c in calls or []),
                       'reasoning_apply_statements': reasoning.count('I will apply'),
                       'elapsed_seconds': round(time.monotonic() - started, 2)}
            record = {**summary, 'content': content, 'reasoning': reasoning, 'calls': calls}
        except Exception as exc:
            summary = {'sample': name, 'error': f'{type(exc).__name__}: {exc}'}
            record = summary
        (args.output / f'{name}.json').write_text(json.dumps(record, ensure_ascii=False, indent=2))
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return summary

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(sample, settings))
    (args.output / 'summary.json').write_text(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
