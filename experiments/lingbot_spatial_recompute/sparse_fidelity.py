"""Compare real sparse repairs against the matched exact-sample intervention on identical frames."""
import csv
import json
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2] / "outputs/lingbot_spatial_recompute"


def vectors(base, altered, mask):
    b = Rotation.from_matrix(base[:, :3, :3])
    a = Rotation.from_matrix(altered[:, :3, :3])
    relative = b[:-1].inv() * b[1:]
    changed = a[:-1].inv() * a[1:]
    return {"pose_rotation": (b.inv()*a).as_rotvec()[mask],
            "step_rotation": (relative.inv()*changed).as_rotvec()[mask[:-1] | mask[1:]]}


def numbers(measured, teacher, desired):
    dot = lambda x, y: float(np.vdot(x.ravel(), y.ravel()))
    a, b = dot(measured,measured), dot(teacher,teacher)
    c = dot(measured,teacher)
    return dict(cosine_real_oracle=c/max((a*b)**.5,1e-14),
                real_magnitude_over_oracle=(a/max(b,1e-14))**.5,
                scalar_to_match_oracle=c/max(a,1e-14),
                fraction_oracle_vector_error_removed=(2*c-a)/max(b,1e-14),
                real_fraction_native_error_removed=(2*dot(measured,desired)-a)/max(dot(desired,desired),1e-14),
                oracle_fraction_native_error_removed=(2*dot(teacher,desired)-b)/max(dot(desired,desired),1e-14))


def main():
    results = []
    for b in sorted((ROOT/"probes/two").glob("*/*/base/poses.npy")):
        scene = "/".join(b.relative_to(ROOT/"probes/two").parts[:2])
        case = b.parent.parent
        oracle_base = np.load(b)
        n = len(oracle_base)
        true = np.load(case/"native/poses.npy")
        meta = json.loads((b.parent/"meta.json").read_text())
        raw = np.array(meta["raw_ids"])
        mask = ~np.isin(raw,meta["commit_ids"])
        for group in sorted((ROOT/"runs").iterdir()):
            base = group/"differential.temporal_two_512"/scene
            if not (base/"meta.json").exists():
                continue
            m = json.loads((base/"meta.json").read_text())
            rr = np.array(m["raw_ids"])
            pos = np.searchsorted(rr,raw)
            if max(pos) >= len(rr) or not np.array_equal(rr[pos],raw):
                continue
            real_base = np.load(base/"poses.npy")[pos]
            assert np.array_equal(~np.isin(raw,m["commit_ids"]),mask)
            delta = np.max(abs(real_base-oracle_base))
            for method in sorted(group.glob("sparse_recompute.*uniform*_two_512")):
                part = method.name.partition(".")[2]
                fields = re.fullmatch(r"(?:(global|both|cell|bilinear|shufflebilinear)-)?(?:cached-)?uniform(4|8)_two_512",part)
                if fields is None:
                    continue
                lift, budget = fields.groups()
                form = {None:"","global":".mean","both":".spread"}.get(lift, f".{lift}")
                oracle_name=f"pgrid{form}@.{125 if budget=='8' else 25}"
                p=method/scene/"poses.npy"
                q=case/oracle_name/"poses.npy"
                if not p.exists() or not q.exists():
                    continue
                actual=vectors(real_base,np.load(p)[pos],mask)
                expect=vectors(oracle_base,np.load(q),mask)
                desired=vectors(oracle_base,true,mask)
                for metric in actual:
                    results.append(dict(group=group.name, scene=scene, start=int(raw[0]), n=n,
                                        measured=method.name, teacher=oracle_name, quantity=metric,
                                        native_baseline_max_abs_matrix_difference=float(delta),
                                        **numbers(actual[metric],expect[metric],desired[metric])))
    if results:
        dest=ROOT/"sparse_teacher_agreement.csv"
        with dest.open("w") as output:
            writer=csv.DictWriter(output,fieldnames=results[0]); writer.writeheader(); writer.writerows(results)
        for r in results:
            if r["quantity"]=="step_rotation":
                print(r["scene"],r["measured"],"paired",f"{r['native_baseline_max_abs_matrix_difference']:.2g}",
                      "cos,magn,geom-real/oracle",*[f"{r[k]:.2f}" for k in (
                          'cosine_real_oracle','real_magnitude_over_oracle',
                          'real_fraction_native_error_removed','oracle_fraction_native_error_removed')])


if __name__=="__main__":
    main()
