"""Collect + persist PSNR / SSIM / LPIPS / ATE for DA3+geogs-slam runs.

For each sequence under a results parent dir:
- **PSNR** is read from the pipeline's own per-frame PSNR, which is embedded in
  the ``render_image/*.png`` filenames as ``{frame_id}_{psnr:.2f}.png``
  (computed by ``save_render_results`` via ``psnr(render_image, gt_image)``).
  We average over frames. (NOTE: ``metadata.json``'s "PSNR" comes from
  ``evaluate()``'s per-pixel PSNR and is inflated — do NOT use it.)
- **SSIM / LPIPS** are read from ``metadata.json`` (from ``evaluate()``).
- **ATE** is computed as Sim(3)-aligned RMSE of ``traj.txt`` vs the TUM
  ``groundtruth.txt`` (Umeyama with scale correction, timestamp-matched).

Writes a per-sequence ``metrics.txt`` and a combined ``metrics_summary.txt``.

Usage:
    python save_metrics.py --results_parent results/da3_slam_fr1static \
        --gt_dir /path/to/tum --seqs xyz rpy floor 360
"""
import argparse
import json
import os

import numpy as np
from scipy.spatial.transform import Rotation as R


def load_tum(path):
    """Load a TUM-format trajectory (timestamp tx ty tz qx qy qz qw).

    Returns list of (timestamp, R[3,3], t[3]).
    """
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split()
            if len(p) < 8:
                continue
            ts = float(p[0])
            t = np.array([float(p[1]), float(p[2]), float(p[3])])
            Rmat = R.from_quat([float(p[4]), float(p[5]), float(p[6]),
                                float(p[7])]).as_matrix()
            rows.append((ts, Rmat, t))
    return rows


def align_by_timestamp(est, gt, max_diff=0.02):
    """Match estimated poses to GT poses by nearest timestamp."""
    gt_ts = np.array([g[0] for g in gt])
    est_pos = np.array([e[2] for e in est])
    gt_pos = np.array([g[2] for g in gt])
    P, Q = [], []
    for i, ts in enumerate([e[0] for e in est]):
        j = int(np.argmin(np.abs(gt_ts - ts)))
        if abs(gt_ts[j] - ts) <= max_diff:
            P.append(est_pos[i])
            Q.append(gt_pos[j])
    return np.asarray(P), np.asarray(Q)


def umeyama_sim3(P, Q):
    """Sim(3) Umeyama: s, R, t minimizing ||s*R@P + t - Q|| (scale-corrected)."""
    n = P.shape[0]
    mP, mQ = P.mean(0), Q.mean(0)
    Pc, Qc = P - mP, Q - mQ
    cov = Qc.T @ Pc / n
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    varP = float((Pc ** 2).sum() / n)
    s = float(np.trace(np.diag(D) @ S) / varP) if varP > 0 else 1.0
    t = mQ - s * R @ mP
    return s, R, t


def compute_ate(est_path, gt_path, max_diff=0.02):
    est = load_tum(est_path)
    gt = load_tum(gt_path)
    P, Q = align_by_timestamp(est, gt, max_diff)
    if len(P) < 3:
        return None
    s, R, t = umeyama_sim3(P, Q)
    P_aligned = s * (R @ P.T).T + t
    err = np.linalg.norm(P_aligned - Q, axis=1)
    return {
        "ate_rmse": float(np.sqrt((err ** 2).mean())),
        "ate_mean": float(err.mean()),
        "ate_median": float(np.median(err)),
        "scale": float(s),
        "n_pairs": int(len(P)),
    }


def collect_seq(results_parent, seq, gt_dir):
    seq_dir = os.path.join(results_parent, "tum", seq)
    meta_path = os.path.join(seq_dir, "metadata.json")
    if not os.path.exists(meta_path):
        return None

    with open(meta_path) as f:
        meta = json.load(f)

    ssim = float(meta.get("SSIM", float("nan")))
    lpips = float(meta.get("LPIPS", float("nan")))

    # PSNR from render_image filenames "{frame_id}_{psnr:.2f}.png".
    psnr = float("nan")
    render_dir = os.path.join(seq_dir, "render_image")
    if os.path.isdir(render_dir):
        vals = []
        for fn in os.listdir(render_dir):
            stem = os.path.splitext(fn)[0]
            if "_" in stem:
                try:
                    vals.append(float(stem.rsplit("_", 1)[1]))
                except ValueError:
                    pass
        if vals:
            psnr = float(np.mean(vals))

    ate = None
    traj_path = os.path.join(seq_dir, "traj.txt")
    if os.path.exists(traj_path):
        gt_path = os.path.join(gt_dir, f"rgbd_dataset_freiburg1_{seq}",
                               "groundtruth.txt")
        if os.path.exists(gt_path):
            ate = compute_ate(traj_path, gt_path)

    out = {
        "seq": seq,
        "PSNR": psnr,
        "SSIM": ssim,
        "LPIPS": lpips,
    }
    if ate is not None:
        out.update(ate)
    return out


def save_metrics_for_seq(results_parent, seq, gt_dir):
    """Compute metrics for one sequence and write its metrics.txt.

    Returns the metrics dict, or None if there is no metadata.json.
    Used by run_da3_slam.py to auto-save metrics when the pipeline finishes.
    """
    r = collect_seq(results_parent, seq, gt_dir)
    if r is None:
        print(f"[metrics] {seq}: no metadata.json (skipped)", flush=True)
        return None
    seq_dir = os.path.join(results_parent, "tum", seq)
    with open(os.path.join(seq_dir, "metrics.txt"), "w") as f:
        for k, v in r.items():
            f.write(f"{k} {v}\n")
    print(f"[metrics] {seq}: " + "  ".join(f"{k}={v}" for k, v in r.items()),
          flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_parent", required=True)
    ap.add_argument("--gt_dir", required=True)
    ap.add_argument("--seqs", nargs="+", required=True)
    args = ap.parse_args()

    rows = []
    for seq in args.seqs:
        r = collect_seq(args.results_parent, seq, args.gt_dir)
        if r is None:
            print(f"[skip] {seq}: no metadata.json", flush=True)
            continue
        rows.append(r)

        # per-sequence metrics.txt
        seq_dir = os.path.join(args.results_parent, "tum", seq)
        with open(os.path.join(seq_dir, "metrics.txt"), "w") as f:
            for k, v in r.items():
                f.write(f"{k} {v}\n")
        print(f"[ok] {seq}: " + "  ".join(f"{k}={v}" for k, v in r.items()),
              flush=True)

    # combined summary
    summary = os.path.join(args.results_parent, "metrics_summary.txt")
    header = ("seq PSNR SSIM LPIPS ATE_RMSE ATE_MEAN ATE_MEDIAN SCALE N_PAIRS")
    lines = [header]
    for r in rows:
        ate = r.get("ate_rmse")
        lines.append(
            f"{r['seq']} {r['PSNR']:.4f} {r['SSIM']:.4f} {r['LPIPS']:.4f} "
            + ("- - - - -" if ate is None else
               f"{ate:.4f} {r['ate_mean']:.4f} {r['ate_median']:.4f} "
               f"{r['scale']:.4f} {r['n_pairs']}")
        )
    with open(summary, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("SAVED_SUMMARY " + summary, flush=True)
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
