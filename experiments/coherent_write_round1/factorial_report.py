"""Paired, same-baseline signed additive surrogates, without fitting."""

import csv, json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

BASE = Path(__file__).resolve().parents[2] / "outputs/write_value_round1/coherence"
OUT = BASE / "factorial"
REGIONS = {
    "coherent_A": ("A_M", "A_D"),
    "coherent_B": ("B_M", "B_D"),
    "split_AB": ("A_M", "B_D"),
    "split_BA": ("B_M", "A_D"),
}
SCALES = {"depth": 100.0, "translation": np.sqrt(3) * 100.0, "rotation": np.sqrt(3) * 180 / np.pi}
LABELS = {"depth": "深度", "translation": "平移", "rotation": "旋转"}


def rms(x):
    return np.sqrt(np.mean(x * x))


def dot(x, y):
    return np.mean(x * y)


def errors(p, z, q, t):
    pose = np.linalg.solve(q, p)
    return {
        "depth": np.log(np.maximum(z, 1e-6) / np.maximum(t, 1e-6)).reshape(-1).astype(float),
        "translation": pose[:3, 3].astype(float) / np.median(t),
        "rotation": Rotation.from_matrix(pose[:3, :3]).as_rotvec(),
    }


def dump_csv(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


def analyze(z):
    base = z["neither"]
    actual = {}
    fitted = {}
    residual = {}
    single = {k: z[k] - base for k in ("A_M", "A_D", "B_M", "B_D")}
    res = {}
    for k, (mid, deep) in REGIONS.items():
        actual[k] = z[k]
        fitted[k] = base + single[mid] + single[deep]
        r = residual[k] = actual[k] - fitted[k]
        f = fitted[k]
        a = actual[k]
        res[k] = dict(
            actual=rms(a),
            linear=rms(f),
            inter=rms(r),
            error_reduced=rms(f) - rms(a),
            toward_native=-dot(r, f) / max(rms(f), 1e-15),
            interaction_native_cos=-dot(r, f) / max(rms(f) * rms(r), 1e-15),
            cross=2 * dot(f, r),
            interaction_energy=dot(r, r),
        )
    cn = ("coherent_A", "coherent_B")
    sp = ("split_AB", "split_BA")

    def avg(names, key):
        return np.mean([res[k][key] for k in names])

    def gap(key):
        return avg(sp, key) - avg(cn, key)

    def energy_gap(d):
        return np.mean([dot(d[k], d[k]) for k in sp]) - np.mean([dot(d[k], d[k]) for k in cn])

    ea = energy_gap(actual)
    el = energy_gap(fitted)
    ex = gap("cross")
    er = gap("interaction_energy")
    np.testing.assert_allclose(ea, el + ex + er, rtol=1e-8, atol=1e-15)
    dm = single["A_M"] - single["B_M"]
    dd = single["B_D"] - single["A_D"]
    np.testing.assert_allclose(el, dot(dm, dd), rtol=1e-8, atol=1e-15)
    checker = 0.5 * (
        actual["coherent_A"] + actual["coherent_B"] - actual["split_AB"] - actual["split_BA"]
    )
    zero = 0.5 * (
        fitted["coherent_A"] + fitted["coherent_B"] - fitted["split_AB"] - fitted["split_BA"]
    )
    assert rms(zero) < 1e-10
    return res, dict(
        base=rms(base),
        actual_coh=avg(cn, "actual"),
        actual_split=avg(sp, "actual"),
        linear_coh=avg(cn, "linear"),
        linear_split=avg(sp, "linear"),
        actual_gap=gap("actual"),
        linear_gap=gap("linear"),
        residual_gap=gap("actual") - gap("linear"),
        actual_energygap=ea,
        linear_energygap=el,
        cross_energygap=ex,
        residual_energygap=er,
        contrast_cos=dot(dm, dd) / max(rms(dm) * rms(dd), 1e-15),
        checker_rms=rms(checker),
    )


def main():
    data = []
    arms = []
    scenes = []
    plan = json.loads((BASE / "precommit.json").read_text())
    parity = 0
    for seq in plan["sequences"]:
        name = seq.replace("/", "-")
        old = {
            (q["first"], q["second"], q["horizon"]): q
            for q in json.loads((BASE / (name + ".json")).read_text())
        }
        with np.load(OUT / (name + ".npz")) as f:
            ts = f["times"]
            labels = f["conditions"]
            poses = f["poses"]
            depths = f["depth"]
        assert set(map(tuple, ts)) == set(old)
        for fi, (first, second, h) in enumerate(ts):
            common = dict(seq=seq, first=int(first), second=int(second), horizon=int(h))
            refid = list(labels).index("ref")
            E = {
                k: errors(poses[fi, j], depths[fi, j], poses[fi, refid], depths[fi, refid])
                for j, k in enumerate(labels)
            }
            for met, s in SCALES.items():
                e = {k: value[met] for k, value in E.items()}
                for key in ["ref", "neither", *REGIONS]:
                    orig = old[first, second, h]["metrics"][met]["raw"][key]
                    delta = abs(rms(e[key]) - orig)
                    parity = max(delta, parity)
                    np.testing.assert_allclose(rms(e[key]), orig, atol=2e-7, rtol=1e-5)
                outcomes, dist = analyze(e)
                for k, row in outcomes.items():
                    arms.append(
                        dict(
                            **common,
                            channel=met,
                            assignment=k,
                            **{
                                f: float(v)
                                * (
                                    s * s
                                    if f in ("cross", "interaction_energy")
                                    else 1
                                    if f == "interaction_native_cos"
                                    else s
                                )
                                for f, v in row.items()
                            },
                        )
                    )
                for k in dist:
                    dist[k] = float(dist[k]) * (
                        s * s if "energy" in k else 1 if k == "contrast_cos" else s
                    )
                data.append(dict(**common, channel=met, **dist))
    dump_csv(OUT / "events.csv", data)
    dump_csv(OUT / "assignments.csv", arms)
    summary = {}
    for met in SCALES:
        for seq in plan["sequences"]:
            d = [r for r in data if r["seq"] == seq and r["channel"] == met]
            assert len(d) == 12
            mean = {
                k: float(np.mean([r[k] for r in d]))
                for k in d[0]
                if k not in ("seq", "first", "second", "horizon", "channel")
            }
            la = np.log(mean["actual_split"] / mean["actual_coh"])
            ll = np.log(mean["linear_split"] / mean["linear_coh"])
            scenes.append(
                dict(
                    seq=seq,
                    channel=met,
                    **mean,
                    actual_loggap=la,
                    linear_loggap=ll,
                    remaining_loggap=la - ll,
                    linear_share=ll / la if abs(la) > 1e-10 else None,
                    base_scaled_actual=mean["actual_gap"] / mean["base"],
                    base_scaled_linear=mean["linear_gap"] / mean["base"],
                )
            )
        ss = [r for r in scenes if r["channel"] == met]
        v = lambda k: np.array([r[k] for r in ss])
        g = v("actual_loggap")
        q = v("linear_loggap")
        rng = np.random.default_rng(687)
        ids = rng.integers(len(ss), size=(10000, len(ss)))
        gb = g[ids].mean(1)
        qb = q[ids].mean(1)
        aggregate = {
            k: float(v(k).mean()) for k in ss[0] if k not in ("seq", "channel", "linear_share")
        }
        aggregate.update(
            linear_log_share=float(q.mean() / g.mean()),
            linear_log_share_ci=np.quantile(qb / gb, [0.025, 0.975]).tolist(),
            remaining_loggap_ci=np.quantile(gb - qb, [0.025, 0.975]).tolist(),
            ratio_true=float(np.exp(-g.mean())),
            ratio_linear=float(np.exp(-q.mean())),
            linear_share_abs=float(v("linear_gap").mean() / v("actual_gap").mean()),
            linear_share_relative_to_base=float(
                v("base_scaled_linear").mean() / v("base_scaled_actual").mean()
            ),
            scenes_positive_remaining=int((g - q > 0).sum()),
            per_arm={},
        )
        for k in REGIONS:
            selected = [r for r in arms if r["assignment"] == k and r["channel"] == met]
            aggregate["per_arm"][k] = {
                key: float(np.mean([r[key] for r in selected]))
                for key in (
                    "actual",
                    "linear",
                    "inter",
                    "error_reduced",
                    "toward_native",
                    "interaction_native_cos",
                )
            }
        summary[met] = aggregate
    dump_csv(OUT / "scenes.csv", scenes)
    (OUT / "summary.json").write_text(
        json.dumps(
            dict(samples=len(data) // 3, original_parity_max=parity, channels=summary), indent=2
        )
    )
    report = [
        "# 同基底的中层与深层四单组对照",
        "",
        "两帧的浅层始终可见。分别测出只恢复中A、深A、中B、深B后，原生未来读出的变化。线性替身把相应的两次变化加到同一基底。真实联合与这个替身使用同样的原生页、时间和读取图像。36 对写入、两个读取时刻，所有位姿和采样深度均已保存。",
        "",
        "| 几何读出 | 实际同帧/分帧误差 | 线性替身同帧/分帧误差 | 线性解释的 log 优势 (95%区间) | 真实超额，6场景中为正 |",
        "|---|---:|---:|---|---:|",
    ]
    for m, s in summary.items():
        lo, hi = s["linear_log_share_ci"]
        report.append(
            f"| {LABELS[m]} | {s['ratio_true']:.3f} | {s['ratio_linear']:.3f} | {100 * s['linear_log_share']:.1f}% ({100 * lo:.1f}–{100 * hi:.1f}%) | {s['scenes_positive_remaining']}/6 |"
        )
    report += [
        "",
        "先在每场景内平均两种分配方向和全部查询的误差，再用 log(分帧/同帧) 比较六场景。份额允许大于 100% 或小于 0。区间为按场景成组的配对重采样。",
        "",
        "| 几何读出 | 实际分帧−同帧 | 线性分帧−同帧 | 联合交互留下的差额 | 中/深更换时间戳的反向对比余弦均值 |",
        "|---|---:|---:|---:|---:|",
    ]
    for m, s in summary.items():
        report.append(
            f"| {LABELS[m]} | {s['actual_gap']:.4f} | {s['linear_gap']:.4f} | {s['residual_gap']:+.4f} | {s['contrast_cos']:+.3f} |"
        )
    report += [
        "",
        "以上绝对量为 100 × 对数深度 RMS、平移距离/中值场景深度 (%)、旋转角 (°)。原始平方误差上，线性分配差严格等于中层换 A→B 与深层反向换 B→A 两个变化的内积，每个样本均核对了该恒等式。",
        "",
        "| 读出 | 中层/深层来源 | 真实误差 | 线性误差 | 交互模长 | 朝原生方向的交互投影 | 相对线性实际减少的误差 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for m, s in summary.items():
        for k, a in s["per_arm"].items():
            report.append(
                f"| {LABELS[m]} | {k} | {a['actual']:.4f} | {a['linear']:.4f} | {a['inter']:.4f} | {a['toward_native']:+.4f} | {a['error_reduced']:+.4f} |"
            )
    report += [
        "",
        "交互定义为真实输出向量减线性输出向量。正投影表示交互朝原生输出方向移动，仍可能含有垂直分量。实际减少的误差直接比较两者到原生的距离。所有结果为模型反事实读出，不能从中推断 GT 误差或部署速度。",
        "",
        f"与首次探针共有六个条件，原单位 RMS 最大复测差 {parity:.3g}。分场景、逐查询和四种分配的详细结果分别见 [scenes.csv](scenes.csv)、[events.csv](events.csv) 和 [assignments.csv](assignments.csv)。",
    ]
    (OUT / "report.md").write_text("\n".join(report) + "\n")
    for m, s in summary.items():
        print(
            m,
            s["ratio_true"],
            s["ratio_linear"],
            s["linear_log_share"],
            s["remaining_loggap_ci"],
            s["scenes_positive_remaining"],
        )


if __name__ == "__main__":
    main()
