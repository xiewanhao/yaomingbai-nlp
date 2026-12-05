"""Publish a local-phase handoff from verified result files, without selecting on test."""
from datetime import datetime, timezone
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root / 'reports/round2'
read = lambda p: json.loads((root / p).read_text(encoding='utf-8'))
audit = read('reports/round2/result_audit.json')
assert audit['status'] == 'LOCAL_PRELIMINARY_EVALUATION_VERIFIED'
selection = read('reports/round2/frozen_selection.json')
rows = [(name, read(f'reports/round2/{folder}/metrics.json')['metrics']) for name, folder in
        [('初版 BERT-CRF', 'v1_test_matched_b8'),
         ('继续训练 BERT-CRF', 'crf_test'), ('BERT-Softmax 对照', 'softmax_test')]]
crf = read('models/yaomingbai-ner-v2-silver-dev-b8/validation_selection.json')
softmax = read('models/yaomingbai-softmax-round2-b8/validation_selection.json')
comparison = read('reports/round2/paired_softmax_vs_v1.json')
smoke = read('reports/round2/softmax_inference_smoke.json')
assert smoke['decoder'] == 'softmax' and smoke['entities']
lines = [
    '药明白：第二轮本地训练与评测报告',
    '一、任务与本轮完成内容',
    '任务是从中文药品说明书中抽取剂量、频次、给药途径、疗程、人群、条件和限制/提示语七类实体。采用15个BIO标签；当前模型不生成完整通俗化解释，也不识别全部实体间关系。',
    '本轮在初版BERT-CRF权重上继续训练，并新增BERT-Softmax对照。两个模型均更新BERT和分类层参数，CRF分支另更新转移参数。',
    '数据来自MNBVC药品说明书语料，标签由本项目规则生成。训练16800条、验证3600条、测试3600条。沿用原切分与标签，没有根据测试结果修改标签或补入训练。',
    '', '二、实际训练记录',
    f'BERT-CRF：低学习率继续训练{crf["epochs_completed"]}轮、{crf["global_steps_completed"]}次更新；验证集选择本轮第{crf["best_epoch"]}轮。学习率：BERT 5e-6、分类层2e-5、CRF 1e-4；batch=8；AdamW；BF16。训练耗时{crf["training_seconds_this_invocation"]/60:.2f}分钟。',
    f'BERT-Softmax：从中文预训练BERT开始任务微调{softmax["epochs_completed"]}轮、{softmax["global_steps_completed"]}次更新；验证集选择第{softmax["best_epoch"]}轮。学习率：BERT 3e-5、分类层1e-4；batch=8；AdamW；BF16。训练耗时{softmax["training_seconds_this_invocation"]/60:.2f}分钟。',
    '固定随机种子42；模型选择只使用验证集严格实体micro F1。测试前已经冻结本轮最佳本地方案为BERT-Softmax，验证F1为99.2602%。',
    'CRF累计训练预算包含初版5轮和本轮3轮，Softmax为5轮，两者预算不同，结果不构成严格等预算的结构消融结论。',
    '', '三、同一完整测试集的结果',
    '全部模型使用相同3600条文本、同一标签文件、CUDA BF16、batch=8、max_length=256评测；没有删去失败或困难样本。',
    '模型 | 实体精确率P | 实体召回率R | 严格实体micro F1 | 七类macro F1 | 逐字符BIO准确率 | 整句BIO完全匹配率',
]
for name, m in rows:
    lines.append(name + ' | ' + ' | '.join(f'{m[k]*100:.4f}%' for k in
                 ('precision', 'recall', 'f1', 'macro_f1', 'token_accuracy', 'sentence_exact_match')))
lines += ['', '实体F1要求起点、终点、类别全部正确；逐字符BIO准确率包括大量O标签，不能替代实体识别质量。整句完全匹配率要求该句所有字符标签均正确。',
          'BERT-Softmax：参考实体13106个，正确识别13048个，额外预测140个，漏检58个；3600句中3443句标签完全匹配。',
          '', '四、七类实体F1（BERT-Softmax）']
for label, zh in [('DOSE', '剂量'), ('FREQ', '频次'), ('ROUTE', '给药途径'),
                  ('DURATION', '疗程'), ('POP', '人群'), ('COND', '条件'), ('MODAL', '限制/提示语')]:
    m = rows[2][1]['per_type'][label]
    lines.append(f'{label} {zh}：F1 {m["f1"]*100:.4f}%，参考实体{m["support"]}个。')
interval = comparison['paired_source_group_bootstrap_95_percent_interval']
lines += ['', '五、差异与解释',
          f'Softmax相对初版CRF的micro F1增加{comparison["difference_micro_f1"]*100:.4f}个百分点；按来源分组的配对bootstrap 95%区间为[{interval[0]*100:.4f}, {interval[1]*100:.4f}]个百分点。该结果只适用于本轮固定权重与当前银标测试集，不包含多随机种子训练的不确定性。',
          '继续训练CRF相对初版增加0.0673个百分点；其95%分组配对区间包含0。CRF与Softmax的差异区间也包含0，因此不能声称Softmax在一般任务上可靠优于CRF。',
          '原初版报告使用不同评测batch，本次按相同设置重评后为99.1227%，存在少量数值解码差异；请用本表进行本轮对比，不混用旧分数。',
          '规则银标可能漏掉真实实体或存在边界错误；高分首先证明模型能复现既定规则标签，不代表人工金标准确率或临床事实正确率。当前测试集在初版开发时已被查看。',
          '', '六、验证与可用模型',
          '已完成：全3600条预测覆盖、唯一ID、输入哈希、权重哈希、字符偏移、实体计数与全部核心指标的独立复核；结果见result_audit.json。项目测试此前45项通过，另已通过本轮最佳模型的本地CPU重载预测。',
          '保留课题主模型：models/yaomingbai-ner-v2-silver-dev-b8/best',
          '本轮按验证集选出的最佳本地方案：models/yaomingbai-softmax-round2-b8/best',
          '运行示例（在项目根目录PowerShell执行；输入为虚构示例，不对应具体药品）：',
          '.\\.venv\\Scripts\\python.exe -X utf8 -m yaomingbai.predict --model models/yaomingbai-softmax-round2-b8/best --text "口服，一次2片，一日3次。儿童慎用。" --device cpu',
          '输出示例：口服→ROUTE；2片→DOSE；一日3次→FREQ；儿童→POP；慎用→MODAL。',
          '', '七、后续工作与外部对比状态',
          '用户当前选择先做本地训练与评测。豆包和DeepSeek均未配置API、未运行预测，分数留空，不声称高于它们。',
          '已准备相同3600条无参考标签输入、固定提示词与清单：data/benchmarks/round2_silver/。未来外部调用仅发送文本，ID仅用于本地配对。',
          '已隔离30份候选说明书、43条未见药品句段：data/curation/blind_review_round2/。当前未标注、未评测，不能称为金标。下一步需要人工独立标注、复核并冻结，避免把规则遗漏继续当作学习目标。',
          '进一步优化应使用训练集和验证集，采用相同预算与多个随机种子；未来独立测试集冻结后只用于最终检验。不会反复按当前测试分数挑参数来保证某个排名。',
          '外部模型版本和API可用后，再使用相同任务定义、完整样本和严格实体评分；同时报告格式失败、覆盖率、延迟与成本。',
          '', '证据文件：frozen_selection.json、各模型metrics.json和predictions.jsonl、paired_comparison.json、paired_v2_vs_v1.json、paired_softmax_vs_v1.json、result_audit.json。',
          '本报告由真实本地结果生成；外部模型对比与人工金标评估仍未完成。']
target = out / '第二轮本地训练与评测报告.txt'
if target.exists():
    raise FileExistsError(target)
target.write_text('\n\n'.join(lines) + '\n', encoding='utf-8')
now = datetime.now(timezone.utc).isoformat()
progress = read('reports/round2/progress.json')
progress.update(utc=now, training_status='all_local_training_completed',
                queue_status='completed_exit_0_verified', new_test_metrics_available=True,
                local_test_metrics_available=True, softmax_completed_epochs=5,
                softmax_best_validation_f1=softmax['best_validation_f1'],
                matched_v1_test_reevaluation_planned=False,
                validation_comparison_status='Completed with matched GPU BF16 batch=8 before test',
                local_phase_status='completed_and_independently_audited',
                best_local_by_validation=selection['best_local_by_validation'],
                local_metrics={name: m for name, m in rows},
                result_audit='reports/round2/result_audit.json',
                user_report=str(target.relative_to(root)),
                full_user_goal_complete=False)
progress.pop('softmax_latest_step', None)
(out / 'progress.json').write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding='utf-8')
jobs = read('reports/round2/live_jobs.json')
jobs.update(recorded_at_utc=now, queue_status='completed_exit_0_verified',
            softmax_status='completed_exit_0_verified', active_jobs=[],
            note='All recorded jobs completed. Historic process/session IDs are retained only as provenance and must not be reused as liveness evidence.')
(out / 'live_jobs.json').write_text(json.dumps(jobs, ensure_ascii=False, indent=2), encoding='utf-8')
print(target)
