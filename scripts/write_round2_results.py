"""Write factual preliminary results only after real complete local evaluation."""
import json
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root / 'reports/round2'
comparison = json.loads((out / 'paired_comparison.json').read_text(encoding='utf-8'))
selection = json.loads((out / 'frozen_selection.json').read_text(encoding='utf-8'))
protocol = json.loads((out / 'experiment_protocol.json').read_text(encoding='utf-8'))
v1 = next(c for c in selection['candidates'] if Path(c['model']) == (root / 'models/yaomingbai-ner-v1/best').resolve())
improvement = None
if selection['selected_crf']['model_sha256'] == v1['model_sha256']:
    baseline = comparison['model_a']
else:
    baseline_folder = out / 'v1_test_matched_b8'
    if not baseline_folder.exists():
        subprocess.run([sys.executable, str(root / 'scripts/evaluate_checkpoint.py'),
                        '--model', v1['model'], '--input', str(root / 'data/processed/v1/test.jsonl'),
                        '--output', str(baseline_folder), '--batch-size', '8',
                        '--expected-input-sha256', protocol['data_hashes']['test']], check=True)
    baseline = json.loads((baseline_folder / 'metrics.json').read_text(encoding='utf-8'))
    improvement_file = out / 'paired_v2_vs_v1.json'
    if not improvement_file.exists():
        subprocess.run([sys.executable, str(root / 'scripts/compare_local.py'),
                        '--a', str(out / 'crf_test'), '--b', str(baseline_folder),
                        '--output', str(improvement_file)], check=True)
    improvement = json.loads(improvement_file.read_text(encoding='utf-8'))
if baseline['model_sha256'] != v1['model_sha256'] or baseline['input_sha256'] != protocol['data_hashes']['test']:
    raise ValueError('Matched v1 baseline does not correspond to the frozen model/input')
if baseline['sample_count'] != 3600:
    raise ValueError('Matched v1 baseline is incomplete')
rows = []
best_local = selection['best_local_by_validation']
rows.append(f"测试前按验证集选定的最佳本地方案: {best_local['decoder']}，验证micro F1 {best_local['validation_f1']:.4%}，权重 {best_local['model']}。不根据测试集得分重新选择架构。")
bm = baseline['metrics']
rows.append(f"v1 初版（统一batch=8重新评估）: 实体精确率 {bm['precision']:.4%}，召回率 {bm['recall']:.4%}，严格实体micro F1 {bm['f1']:.4%}，七类macro F1 {bm['macro_f1']:.4%}，逐字符BIO准确率 {bm['token_accuracy']:.4%}，整句BIO完全匹配率 {bm['sentence_exact_match']:.4%}")
for key, selected in [('model_a', 'selected_crf'), ('model_b', 'softmax_control')]:
    result = comparison[key]
    if result['input_sha256'] != protocol['data_hashes']['test']:
        raise ValueError('Evaluated input differs from the frozen experiment protocol')
    if result['model_sha256'] != selection[selected]['model_sha256']:
        raise ValueError('Evaluated checkpoint differs from the frozen selection')
    if result['sample_count'] != 3600:
        raise ValueError('The full declared test set must be evaluated')
    if result['created_at_utc'] < selection['utc']:
        raise ValueError('Evaluation predates the frozen selection')
    m = result['metrics']
    rows.append(f"{result['decoder']}: 样本 {result['sample_count']}，实体精确率 {m['precision']:.4%}，召回率 {m['recall']:.4%}，严格实体micro F1 {m['f1']:.4%}，七类macro F1 {m['macro_f1']:.4%}，逐字符BIO准确率 {m['token_accuracy']:.4%}，整句BIO完全匹配率 {m['sentence_exact_match']:.4%}")
if improvement:
    ci = improvement['paired_source_group_bootstrap_95_percent_interval']
    rows.append(f"相对v1的micro F1差异: {improvement['difference_micro_f1'] * 100:.4f} 个百分点，95%分组配对区间 {[100*x for x in ci]} 个百分点。")
    rows.append('该区间包含0，当前样本不足以确认可靠改善。' if ci[0] <= 0 <= ci[1] else '该区间不包含0；结论仅限这份银标测试集及本次训练设置。')
else:
    rows.append('验证集选择仍保留v1，未以新版本名义宣称提升。')
text = '\n\n'.join([
    '药明白：第二轮本地训练与初步测试',
    *rows,
    f"CRF相对Softmax的实体micro F1差异: {comparison['difference_micro_f1'] * 100:.4f} 个百分点。",
    '按来源药品分组的配对bootstrap 95%区间（个百分点）: ' + str([100*x for x in comparison['paired_source_group_bootstrap_95_percent_interval']]),
    '精确率、逐字符准确率、整句完全匹配率和实体F1含义不同，不能相互替代。',
    '当前测试采用规则银标，并且在v1开发时已经查看过。它衡量与标注规范的一致性，不是独立人工金标或临床准确率。规则生成器对自身标签的比较存在循环性。',
    '本轮CRF从已训练v1继续训练，Softmax从中文BERT底座训练，累计训练预算不同，不能将差异完全归因于CRF结构。',
    '豆包、DeepSeek：尚无API配置与真实预测结果，未报告分数，也未声称优于这些模型。用户当前选择先做本地训练与评测。',
    '后续：人工核对并冻结未见药品测试集；配置准确的外部模型版本；用相同文本、标签定义、边界规则和评分脚本开展真实对比。',
])
target = out / 'LOCAL_RESULTS.txt'
if target.exists():
    raise FileExistsError('Preserve previous results')
target.write_text(text + '\n', encoding='utf-8')
print(text)
