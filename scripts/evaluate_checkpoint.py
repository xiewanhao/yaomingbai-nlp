"""Evaluate ONE previously selected local checkpoint; never trains or selects."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from functools import partial
from yaomingbai.ner import BertCharNER, collate_character_batch
from yaomingbai.train import CharacterDataset, _read_records, evaluate


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--labels', type=Path, default=Path('data/processed/v1/labels.json'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--expected-input-sha256')
    p.add_argument('--cpu-threads', type=int, default=8)
    args = p.parse_args()
    if args.output.exists():
        p.error('Output already exists: choose a new directory to preserve prior evidence')
    if args.expected_input_sha256 and sha(args.input) != args.expected_input_sha256:
        p.error('Input differs from the frozen benchmark hash')
    torch.set_num_threads(args.cpu_threads)
    torch.set_float32_matmul_precision('high')
    device = torch.device(args.device)
    amp_dtype = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else torch.float16
    labels = json.loads(args.labels.read_text(encoding='utf-8-sig'))
    records = _read_records(args.input, None)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    model_hash = sha(args.model / 'model.pt')
    model = BertCharNER.from_pretrained(args.model).to(device).eval()
    if model.labels != labels['labels']:
        raise ValueError('Checkpoint label order differs from declared evaluation labels')
    dataset = CharacterDataset(records, tokenizer, model.label2id, 256)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        collate_fn=partial(collate_character_batch, pad_token_id=tokenizer.pad_token_id))
    start = time.perf_counter()
    metrics, predictions = evaluate(model, loader, records, device, amp_dtype,
                                    labels['entity_types'], return_predictions=True)
    if sha(args.model / 'model.pt') != model_hash:
        raise RuntimeError('Checkpoint changed during evaluation; refusing mixed-version results')
    result = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'model': str(args.model.resolve()), 'model_sha256': model_hash,
        'input': str(args.input.resolve()), 'input_sha256': sha(args.input),
        'labels_sha256': sha(args.labels), 'decoder': model.decoder_type,
        'sample_count': len(records), 'metrics': metrics,
        'evaluation_settings': {'device': str(device), 'batch_size': args.batch_size,
                                'max_length': 256, 'amp_dtype': str(amp_dtype) if device.type == 'cuda' else 'float32',
                                'cpu_threads': args.cpu_threads, 'torch_version': str(torch.__version__),
                                'float32_matmul_precision': torch.get_float32_matmul_precision()},
        'seconds': time.perf_counter() - start,
        'label_quality_counts': dict(__import__('collections').Counter(r.get('label_quality', 'unspecified') for r in records)),
        'selection_performed': False,
        'limitation': 'Silver test measures label agreement, not human gold or clinical accuracy; this test was observed during v1 development.',
    }
    args.output.mkdir(parents=True)
    (args.output / 'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    with (args.output / 'predictions.jsonl').open('w', encoding='utf-8') as f:
        for row in predictions:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
