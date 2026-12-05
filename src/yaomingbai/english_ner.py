"""Train or run the English YaoZhiDao medication instruction extractor."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                          DataCollatorForTokenClassification, get_linear_schedule_with_warmup, set_seed)

from .english_data import DOSAGE, LABELS, TYPES, passages, read_jsonl, tags_for, weak_entities, write_jsonl
from .metrics import bio_to_entities, entity_metrics


def encode(tokenizer, text):
    encoded = tokenizer(text, return_offsets_mapping=True)
    if len(encoded['input_ids']) > 512:
        raise ValueError('Passage exceeds the encoder context limit')
    offsets = encoded.pop('offset_mapping')
    return dict(encoded), offsets


def features_for(tokenizer, row):
    features, offsets = encode(tokenizer, row['text'])
    labels = []
    for start, end in offsets:
        tags = row['tags'][start:end]
        kinds = {tag[2:] if tag != 'O' else 'O' for tag in tags}
        if len(kinds) != 1 or any(tag.startswith('B-') for tag in tags[1:]):
            labels.append(-100)
        else:
            labels.append(LABELS.index(tags[0]))
    features['labels'] = labels
    return features, offsets


def decode(text, offsets, prediction):
    visible = [(span, LABELS[tag]) for span, tag in zip(offsets, prediction) if span[0] < span[1]]
    entities = []
    for first, last, kind in bio_to_entities([tag for _, tag in visible]):
        start, end = visible[first][0][0], visible[last - 1][0][1]
        entities.append({'start': start, 'end': end, 'label': kind, 'text': text[start:end]})
    return entities


@torch.inference_mode()
def predict_batch(model, tokenizer, texts, device):
    model.eval()
    encoded = [encode(tokenizer, text) for text in texts]
    inputs = tokenizer.pad([features for features, _ in encoded], return_tensors='pt').to(device)
    paths = model(**inputs).logits.argmax(dim=-1).cpu().tolist()
    return [decode(text, offsets, path) for text, (_, offsets), path in zip(texts, encoded, paths)]


def evaluate(model, tokenizer, rows, device, batch_size, prediction_path=None):
    predicted = []
    evidence = []
    for offset in range(0, len(rows), batch_size):
        batch = rows[offset:offset + batch_size]
        entities = predict_batch(model, tokenizer, [row['text'] for row in batch], device)
        predicted.extend(tags_for(row['text'], found) for row, found in zip(batch, entities))
        if prediction_path:
            evidence.extend(dict(row, predicted_entities=found) for row, found in zip(batch, entities))
    if prediction_path:
        write_jsonl(prediction_path, evidence)
    return entity_metrics([row['tags'] for row in rows], predicted, entity_types=TYPES)


def train(args):
    set_seed(42)
    torch.set_num_threads(8)
    device = torch.device(args.device)
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError('Epochs and batch size must be positive')
    source_manifest = json.loads((args.data / 'manifest.json').read_text(encoding='utf-8'))
    if source_manifest['labels'] != LABELS:
        raise ValueError('English dataset label mismatch')

    def split(name):
        path = args.data / f'{name}.jsonl'
        if sha256(path.read_bytes()).hexdigest() != source_manifest['splits'][name]['sha256']:
            raise ValueError(f'Unexpected {name} dataset hash')
        return read_jsonl(path)

    training, validation = split('train'), split('validation')
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(
        args.base, local_files_only=True, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id={tag: i for i, tag in enumerate(LABELS)}).to(device)
    features = [features_for(tokenizer, row)[0] for row in training]
    loader = DataLoader(features, batch_size=args.batch_size, shuffle=True,
                        collate_fn=DataCollatorForTokenClassification(tokenizer))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    total_steps = args.epochs * len(loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, total_steps // 10), total_steps)
    args.output.mkdir(parents=True)
    best_epoch, best_f1, history = 0, -1., []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = model(**{key: value.to(device) for key, value in batch.items()}).loss
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item()
        metrics = evaluate(model, tokenizer, validation, device, args.batch_size)
        row = {'epoch': epoch, 'loss': loss_sum / len(loader), 'validation': metrics}
        history.append(row)
        print(json.dumps({'epoch': epoch, 'loss': row['loss'], 'validation_f1': metrics['f1']}), flush=True)
        if metrics['f1'] > best_f1:
            best_epoch, best_f1 = epoch, metrics['f1']
            model.save_pretrained(args.output / 'best')
            tokenizer.save_pretrained(args.output / 'best')
        if epoch - best_epoch >= 3:
            break
    test = split('test')
    best = AutoModelForTokenClassification.from_pretrained(args.output / 'best', local_files_only=True).to(device)
    evaluation = evaluate(best, tokenizer, test, device, args.batch_size,
                          prediction_path=args.output / 'test_predictions.jsonl')
    result = {'scope': 'English four-class pilot measured against automatically generated silver spans',
              'base': str(args.base), 'best_epoch': best_epoch, 'best_validation_f1': best_f1,
              'optimizer_steps': len(history) * len(loader), 'device': args.device, 'seed': 42,
              'batch_size': args.batch_size, 'learning_rate': args.lr,
              'history': history, 'test': evaluation, 'dataset': source_manifest}
    (args.output / 'results.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'best_epoch': best_epoch, 'optimizer_steps': result['optimizer_steps'], 'test': evaluation}), flush=True)


def extract(text, tokenizer=None, model=None, device='cpu'):
    chunks = list(passages(text))
    entities = []
    for index in range(0, len(chunks), 16):
        batch = chunks[index:index + 16]
        texts = [chunk for _, chunk in batch]
        predictions = ([weak_entities(chunk) for chunk in texts] if model is None else
                       predict_batch(model, tokenizer, texts, device))
        for (offset, _), found in zip(batch, predictions):
            for entity in found:
                entities.append(dict(entity, start=entity['start'] + offset, end=entity['end'] + offset))
    return entities


def predict(args):
    torch.set_num_threads(4)
    tokenizer = model = None
    if args.model:
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
        model = AutoModelForTokenClassification.from_pretrained(args.model, local_files_only=True).to(args.device)
        if list(model.config.id2label.values()) != LABELS:
            raise ValueError('Checkpoint label schema differs from English pilot')
    engine = 'english_bert' if model is not None else 'english_rules'
    if args.context:
        engine += '_context_v2'
    def analyze(text):
        spans = extract(text, tokenizer, model, args.device)
        if args.context:
            from .english_context import enrich
            return enrich(text, spans)
        return {'text':text, 'entities':spans}
    if args.text is not None:
        result = {'engine': engine, **analyze(args.text)}
    else:
        catalog = read_jsonl(args.catalog)
        if args.set_id:
            matched = [row for row in catalog if row['set_id'] == args.set_id]
        else:
            key = args.drug.casefold().strip()
            matched = [row for row in catalog if any(key == name.casefold().strip() for name in
                       row['brand_names'] + row['generic_names'] + row['ingredients'])]
        if len(matched) != 1:
            options = [{'set_id': row['set_id'], 'brand_names': row['brand_names'],
                        'effective_time': row['effective_time']} for row in matched]
            raise SystemExit(f'Expected exactly one matching label. Choose --set-id from {json.dumps(options)}')
        row = matched[0]
        if args.section not in row['sections']:
            raise SystemExit(f'Available sections: {sorted(row["sections"])}')
        evidence = [analyze(block) for block in row['sections'][args.section]]
        result = {'engine': engine, 'set_id': row['set_id'], 'spl_id': row['spl_id'],
                  'version': row['version'], 'effective_time': row['effective_time'],
                  'generic_names': row['generic_names'], 'source_url': row['source_url'],
                  'section': args.section, 'evidence': evidence}
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    trainer = commands.add_parser('train')
    trainer.add_argument('--data', type=Path, default=Path('data/processed/english_v1'))
    trainer.add_argument('--base', type=Path, default=Path('models/base/bert-mini-english'))
    trainer.add_argument('--output', type=Path, default=Path('models/yaozhidao-english-v1'))
    trainer.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    trainer.add_argument('--epochs', type=int, default=8)
    trainer.add_argument('--batch-size', type=int, default=16)
    trainer.add_argument('--lr', type=float, default=1e-4)
    predictor = commands.add_parser('predict')
    inputs = predictor.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--text')
    inputs.add_argument('--drug')
    inputs.add_argument('--set-id')
    predictor.add_argument('--catalog', type=Path, default=Path('data/raw/english_pilot/openfda_labels.jsonl'))
    predictor.add_argument('--model', type=Path, help='Omit to run the rule baseline')
    predictor.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    predictor.add_argument('--context', action='store_true', help='Apply v2 span refinement and clause-local context links')
    predictor.add_argument('--section', default=DOSAGE, help='Catalog section for drug or Set ID queries')
    args = parser.parse_args()
    (train if args.command == 'train' else predict)(args)


if __name__ == '__main__':
    main()
