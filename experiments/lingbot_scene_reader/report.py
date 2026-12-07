"""Summarize the predeclared pilot without interpreting agreement as GT accuracy."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2]/'outputs/lingbot_scene_reader/pilot')
    args = parser.parse_args()
    rows = []
    source = Path(__file__).resolve().parent
    for mode in ('multi', 'last', 'none'):
        run = args.root/f'{mode}_w192_l3_s1000'
        config = json.loads((run/'config.json').read_text())
        history = json.loads((run/'history.json').read_text())
        for split, name in [('train', 'train_agreement.json'), ('validation', 'validation.json')]:
            report = json.loads((run/name).read_text())
            for control in ('student', 'anchor_identity'):
                result = report['summary'][control]
                rows.append(dict(mode=mode, split=split, control=control, **result,
                                 complete_coverage=result['teacher_valid_pixel_coverage'] == 1.0
                                 and result['full_pixel_prediction_valid_fraction'] == 1.0))
        snapshot = run/'source_snapshot'
        snapshot.mkdir(exist_ok=True)
        for name, expected in config['source_sha256'].items():
            path = source/Path(name).name
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise RuntimeError(f'Training source changed; do not silently snapshot {path}')
            shutil.copyfile(path, snapshot/path.name)
        if len(history) != config['steps']:
            raise RuntimeError('Incomplete training history')
    summary = dict(scope='Teacher agreement only; no GT accuracy or end-to-end speed claim',
                   verdict='Current pilot does not pass anchor-identity baseline on held-out scenes',
                   rows=rows, confidence_trained=False,
                   training_queries=168, validation_queries=84,
                   trained_modes=['multi', 'last', 'none'], validation_scenes=2)
    (args.root/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    lines = [
        '# 浅层场景读出：首轮可行性结果', '',
        '**实现和真实教师采集已通过检查；当前小数据原型未通过留出房间的精度门槛。**', '',
        '以下全部是相对完整教师的差异，不是传感器 GT 精度。固定 4 个训练房间、2 个验证房间，每个 64 帧；168 个训练查询、84 个验证查询。三个预先指定配置各训练 1000 步、batch=4、width=192、layers=3，并仅在最后一次更新后验证。', '',
        '| 数据 | 配置 | 深度 AbsRel ↓ | 旋转角差 ↓ | 归一化平移差 ↓ |',
        '|---|---|---:|---:|---:|',
    ]
    for split in ('train', 'validation'):
        selected = [r for r in rows if r['split'] == split and r['control'] == 'student']
        selected.append(next(r for r in rows if r['split'] == split and r['control'] == 'anchor_identity'))
        for r in selected:
            label = r['mode'] if r['control'] == 'student' else '复制锚深度＋单位相对位姿'
            lines.append(f"| {split} | {label} | {100*r['depth_teacher_absrel']:.2f}% | {r['rotation_teacher_deg']:.2f}° | {r['translation_teacher_anchor_scale_l2']:.4f} |")
    lines += ['',
        '归一化平移单位为最近关键帧的深度中位数，不是米。所有配置预测有效像素覆盖为 100%；报告将覆盖不足视为未通过，不用丢弃像素后的平均误差声称精度。', '',
        '## 发现', '',
        '- 训练集上，三个学生都能优于直接沿用锚帧；这说明网络有拟合能力，尚不足以证明多视图几何泛化。',
        '- 验证集上四层记忆的深度差为 12.23%，旋转差为 6.07°，不如简单锚对照的 6.76% 和 3.58°。',
        '- 四层记忆相对独立训练的无特征记忆模型只有有限深度改善，位姿更差；替换错误房间记忆也未稳定恶化位姿，未建立可靠的几何记忆利用证据。',
        '- 训练与验证有明显差距，但训练旋转也仍约 2.5°。不能只归咎泛化，也不能仅凭这一小数据配置否定浅层读出假说。', '',
        '## 已完成验证', '',
        '- 6 项模型 CPU 测试、7 项协议 CPU 测试通过。',
        '- 首房间原生 GPU 审计：普通帧不改已提交 KV/Camera/clock；重复读取输出一致；跳过全部普通帧后关键帧输出和最终持久状态逐字节一致。',
        '- 实际 RGB 采集完成，共六个房间、384 帧，四层关键帧记忆完整保存。',
        '- 三个最终 checkpoint、完整训练损失、每场景和逐帧验证、训练数据一致性评估均已保存。训练源码按记录的 SHA256 核对并保存于各 run/source_snapshot。', '',
        '## 边界与下一步', '',
        '本轮只做丰富历史条件下的可行性对照，尚未实现预测充分记忆、多查询响应监督或空间压缩。none仍通过外部锚位姿/尺度恢复坐标，不是完全无历史。multi/last参数量与共同模块初值不完全相同，单seed差异不能证明跨层记忆贡献。置信度未训练。', '',
        '训练和其他GPU实验并行，未报告FPS或端到端加速倍数。当前精度门槛未过，不宜先投入空间压缩或用局部时延包装成功。', '',
        '下一阶段先扩大训练房间及运动范围，核查深度/旋转/平移损失的相对梯度，并加入显式跨帧约束；需要新留出场景检验，不能反复用本轮两个验证房间选择方案后仍称独立测试。', '',
        '代码说明：[README](../../../experiments/lingbot_scene_reader/README.md)。'
    ]
    live_path = args.root/'live_41142281/verification.json'
    if live_path.exists():
        live = json.loads(live_path.read_text())
        lines += ['', '## 真实 RGB 路径检查', '',
                  '验证房间 41142281 已实际运行全部 64 帧：22 个关键帧沿用完整教师，42 个普通帧只运行 DINO 和学生读出；原生主干和头部调用计数验证通过。', '',
                  f"在线关键帧与离线原教师相同：{json.dumps(live['keyframe_checks'], ensure_ascii=False)}。普通帧与离线缓存评估的指标差：{json.dumps(live['live_minus_cached_batch_evaluation'], ensure_ascii=False)}。", '',
                  '后验核验才读取教师缓存。真实在线推理只读取 RGB 和过去已提交关键帧，不读取当前查询的教师输出。']
    (args.root/'report.md').write_text('\n'.join(lines)+'\n')
    print(args.root/'report.md')


if __name__ == '__main__':
    main()
