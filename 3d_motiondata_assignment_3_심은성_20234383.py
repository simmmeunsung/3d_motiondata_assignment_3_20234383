# -*- coding: utf-8 -*-
"""[Assignment 3] 3D Motion Data Post Processing
심은성 / 20234383

선택한 dance_video.mp4에서 3D 좌표를 추출하고, 높이 보정과 추가 스무딩을 비교한다.

실행 예시 (영상 경로는 저장한 위치에 맞게 지정):
    python "3d_motiondata_assignment_3_심은성_20234383.py" "dance_video.mp4"
    python "3d_motiondata_assignment_3_심은성_20234383.py" "dance_video.mp4" --output results

사용 라이브러리:
    pip install numpy==1.26.4 pandas==3.0.6 mediapipe==0.10.21 opencv-python==4.11.0.86 matplotlib==3.11.2 tqdm==4.67.1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW_KEYPOINT_DIR = str(Path(__file__).resolve().parent / "results")
pose_model = None



# 교수님께서 제공하신 함수와 골격 연결



def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data"):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose_rows = []

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()

    df = pd.DataFrame(pose_rows)

    # extract local positions from pelvis


    out_path = f"{dir_path}/{name}.npz"
    np.savez(out_path, data=df.to_numpy())
    print(f"📌 Saved 3D keypoints → {out_path}")


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    
    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq


def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")


POSE_CONNECTIONS = [
    (11, 12), (12, 14), (14, 16), (11, 13), (13, 15),  # arms
    (11, 23), (12, 24), (23, 24),                     # torso
    (23, 25), (25, 27), (24, 26), (26, 28),           # legs
    (27, 29), (29, 31), (28, 30), (30, 32)            # lower legs
]


# 추가 구현: 5프레임 평균과 결과 저장



def segmented_moving_average(motion, frames, window=5):
    if window < 1 or window % 2 == 0:
        raise ValueError("window must be a positive odd integer")
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError("Expected (T,33,3) motion")
    if len(frames) != len(motion) or np.any(np.diff(frames) <= 0):
        raise ValueError("Frame indices must be strictly increasing")
    if not np.isfinite(motion).all():
        raise ValueError("Coordinates must be finite")
    result = np.empty_like(motion, dtype=float)
    boundaries = np.r_[0, np.flatnonzero(np.diff(frames) != 1) + 1, len(frames)]
    half = window // 2
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        for t in range(int(start), int(end)):
            lo, hi = max(int(start), t-half), min(int(end), t+half+1)
            result[t] = motion[lo:hi].mean(axis=0)
    return result


def add_smoothing_outputs(results):
    results = Path(results).resolve()
    baseline = np.load(results / "dance_video_target.npy")
    frames = np.load(results / "source_frame_indices.npy")
    averaged = segmented_moving_average(baseline, frames, window=5)
    smoothed = create_height_corrected_target(averaged)
    assert smoothed.shape == baseline.shape
    assert np.isfinite(smoothed).all()
    assert np.all(np.minimum(smoothed[:,31,1], smoothed[:,32,1]) == 0)
    np.save(results / "dance_video_smoothed.npy", smoothed)
    export_unity_csv(smoothed, str(results / "dance_video_smoothed.csv"))
    info = json.loads((results / "analysis.json").read_text(encoding="utf-8"))
    fps = info["video"]["fps"]
    # A stated example window, rather than a claim about pose accuracy.
    selection = (frames >= 642) & (frames <= 702)
    example_row = int(np.flatnonzero(frames == 644)[0])
    summary = {
        "basis": "Lecture explanation 08:13 and 20:38~21:41: implement additional post-processing",
        "implementation": "Added implementation, separate from the supplied height correction",
        "window_frames": 5,
        "window": "Current frame plus up to two earlier and two later frames",
        "weights": "Equal arithmetic weights",
        "edge_rule": "Use available frames in the same contiguous segment",
        "missing_frame_rule": "Split segments; do not interpolate or average across a missing source frame",
        "pipeline": ["supplied height correction", "added five-frame average", "supplied height correction again"],
        "detected_frames": int(len(smoothed)),
        "missing_source_frames": info["missing_source_frames"],
        "all_lower_foot_y_zero": True,
        "example": {
            "source_frame": 644, "seconds": 644/fps, "landmark": 16, "axis": "z",
            "height_corrected": float(baseline[example_row,16,2]),
            "smoothed": float(smoothed[example_row,16,2]),
        },
        "wrist_chart": {
            "landmark": 16, "axis": "z", "start_seconds": 642/fps, "end_seconds": 702/fps,
            "time_seconds": (frames[selection]/fps).tolist(),
            "height_corrected": baseline[selection,16,2].tolist(),
            "smoothed": smoothed[selection,16,2].tolist(),
        },
        "interpretation": "Example coordinate changes and visualization only; no pose-accuracy score",
    }
    (results / "smoothing_analysis.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    info["additional_postprocessing"] = "Added five-frame average, followed by the supplied height correction"
    info["baseline_postprocessing"] = "Supplied create_height_corrected_target"
    info["postprocessing"] = "Supplied height correction, added five-frame average, supplied height correction again"
    info["additional_output"] = "smoothing_analysis.json"
    (results / "analysis.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


# 저장한 좌표의 시각화 (좌표 값은 변경하지 않음)



def make_comparisons(video, results) -> None:
    args = argparse.Namespace(video=Path(video), results=Path(results))
    out = args.results.resolve()
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    raw = np.load(out / "dance_video_raw.npy")
    target = np.load(out / "dance_video_target.npy")
    smoothed = np.load(out / "dance_video_smoothed.npy")
    indices = np.load(out / "source_frame_indices.npy")
    info = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    fps = info["video"]["fps"]
    total_frames = info["video"]["total_frames"]
    lookup = {int(frame): i for i, frame in enumerate(indices)}
    foot_raw = np.minimum(raw[:, 31, 1], raw[:, 32, 1])
    foot_target = np.minimum(target[:, 31, 1], target[:, 32, 1])
    before_values = [None] * total_frames
    after_values = [None] * total_frames
    for i, frame in enumerate(indices):
        before_values[int(frame)] = float(foot_raw[i])
        after_values[int(frame)] = float(foot_target[i])
    chart_data = {
        "time_seconds": [i / fps for i in range(total_frames)],
        "before_lower_foot_y": before_values,
        "after_lower_foot_y": after_values,
        "missing_frame": info["missing_source_frames"],
    }
    (out / "chart_data.json").write_text(json.dumps(chart_data), encoding="utf-8")

    cap = cv2.VideoCapture(str(args.video.resolve()))

    def source_frame(frame: int) -> np.ndarray:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = cap.read()
        if not ok:
            raise RuntimeError(f"Cannot decode source frame {frame}")
        return image

    # These are decoded frames from the actual input, without generated content.
    for frame in [30, 620, 621, 622, 300]:
        image = source_frame(frame)
        cv2.imencode(".png", image)[1].tofile(str(figures / f"source_{frame:04d}.png"))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
    colors = {"Before": "#C44E52", "After": "#006CB0", "Smoothing": "#278270"}

    def pose_plot(source_index: int, label: str, filename: str) -> None:
        j = lookup[source_index]
        points = {"Before": raw, "After": target, "Smoothing": smoothed}[label][j]
        both = np.concatenate([raw[j], target[j]], axis=0)
        fig = plt.figure(figsize=(6.2, 4.6), dpi=180)
        ax = fig.add_subplot(111, projection="3d")
        floor_x, floor_z = np.meshgrid(np.linspace(-0.8, 0.8, 5), np.linspace(-0.65, 0.65, 5))
        ax.plot_surface(floor_x, floor_z, np.zeros_like(floor_x), color="#D5DCE4", alpha=0.27, shade=False)
        ax.plot_wireframe(floor_x, floor_z, np.zeros_like(floor_x), color="#AEBBC7", linewidth=0.5, alpha=0.6)
        for a, b in POSE_CONNECTIONS:
            pair = points[[a, b]]
            ax.plot(pair[:, 0], pair[:, 2], pair[:, 1], color=colors[label], linewidth=2.4)
        ax.scatter(points[:, 0], points[:, 2], points[:, 1], color=colors[label], s=12, depthshade=False)
        ax.scatter(points[[31, 32], 0], points[[31, 32], 2], points[[31, 32], 1], color="#202C39", s=30, depthshade=False)
        ax.set_xlim(-0.85, 0.85)
        ax.set_ylim(-0.7, 0.7)
        ax.set_zlim(min(-1.05, float(both[:, 1].min()) - 0.06), max(1.8, float(both[:, 1].max()) + 0.08))
        ax.set_xlabel("x", labelpad=0)
        ax.set_ylabel("z", labelpad=0)
        ax.set_zlabel("y (height)", labelpad=3)
        ax.set_box_aspect((1.7, 1.4, 2.85))
        ax.view_init(elev=13, azim=-68)
        ax.set_title(f"{label}   /   frame {source_index} ({source_index / fps:.2f} s)", fontsize=14, color=colors[label], pad=6)
        ax.set_xticks([-0.6, 0, 0.6])
        ax.set_yticks([-0.6, 0, 0.6])
        ax.set_zticks([-1, 0, 1])
        ax.tick_params(labelsize=11, pad=0)
        for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
            axis.pane.fill = False
            axis._axinfo["grid"]["color"] = (0.8, 0.83, 0.86, 0.35)
        fig.subplots_adjust(left=0, right=0.95, bottom=0.04, top=0.92)
        fig.savefig(figures / filename, facecolor="white")
        plt.close(fig)

    pose_plot(620, "Before", "raw_problem_3d.png")
    pose_plot(300, "Before", "before_3d.png")
    pose_plot(300, "After", "after_3d.png")
    pose_plot(300, "Smoothing", "smoothed_3d.png")

    smoothing_info = json.loads((out / "smoothing_analysis.json").read_text(encoding="utf-8"))
    wrist = smoothing_info["wrist_chart"]
    fig, ax = plt.subplots(figsize=(8.3, 3.6), dpi=180)
    ax.plot(wrist["time_seconds"], wrist["height_corrected"], color=colors["After"], label="Height correction", linewidth=1.5)
    ax.plot(wrist["time_seconds"], wrist["smoothed"], color=colors["Smoothing"], label="Additional smoothing", linewidth=1.8)
    ax.set(xlabel="Time (s)", ylabel="Landmark 16, z", xlim=(wrist["start_seconds"], wrist["end_seconds"]))
    ax.grid(axis="y", color="#DFE4E9", linewidth=0.7)
    ax.legend(frameon=False, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figures / "smoothing_wrist_comparison.png", facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=180)
    all_raw = np.array([np.nan if v is None else v for v in before_values])
    all_target = np.array([np.nan if v is None else v for v in after_values])
    t = np.arange(total_frames) / fps
    ax.plot(t, all_raw, color=colors["Before"], label="Before", linewidth=1.4)
    ax.plot(t, all_target, color=colors["After"], label="After", linewidth=1.8)
    ax.set(xlabel="Time (s)", ylabel="Lower foot y (source units)", xlim=(0, 40.8), ylim=(-1.0, 0.12))
    ax.set_xticks(np.arange(0, 41, 5))
    ax.grid(axis="y", color="#DFE4E9", linewidth=0.7)
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figures / "foot_y_comparison.png", facecolor="white")
    plt.close(fig)

    # Four synchronized panels: the source video and three front projections of
    # the saved 3D data. A missing pose remains blank; it is not interpolated.
    panel_width, panel_height = 360, 704
    combined_size = (panel_width * 4, panel_height)
    writer = cv2.VideoWriter(str(out / "dance_video_comparison.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, combined_size)
    if not writer.isOpened():
        raise RuntimeError("Cannot create the comparison MP4")
    x_min = min(float(raw[:, :, 0].min()), -0.8) - 0.07
    x_max = max(float(raw[:, :, 0].max()), 0.8) + 0.07
    y_min = min(float(raw[:, :, 1].min()), -1.0) - 0.12
    y_max = max(float(target[:, :, 1].max()), 1.7) + 0.12
    scale = min(316 / (x_max - x_min), 550 / (y_max - y_min))
    x_mid = (x_max + x_min) / 2
    plot_top = 100

    def xy(point: np.ndarray) -> tuple[int, int]:
        return (int(panel_width / 2 + (point[0] - x_mid) * scale), int(plot_top + (y_max - point[1]) * scale))

    def pose_panel(points: np.ndarray | None, label: str) -> np.ndarray:
        image = np.full((panel_height, panel_width, 3), 250, np.uint8)
        cv2.putText(image, label, (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (50, 62, 75), 2, cv2.LINE_AA)
        cv2.putText(image, "Front view of 3D coordinates", (18, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (105, 115, 125), 1, cv2.LINE_AA)
        floor = xy(np.array([0, 0, 0]))[1]
        cv2.line(image, (15, floor), (345, floor), (165, 175, 185), 1, cv2.LINE_AA)
        cv2.putText(image, "y = 0", (278, floor - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 120, 130), 1, cv2.LINE_AA)
        if points is None:
            cv2.putText(image, "NO POSE DETECTED", (40, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.67, (75, 78, 170), 2, cv2.LINE_AA)
            return image
        color = {"Raw": (82, 78, 196), "Height correction": (176, 108, 0), "+ Smoothing": (112, 130, 39)}[label]
        for a, b in POSE_CONNECTIONS:
            cv2.line(image, xy(points[a]), xy(points[b]), color, 2, cv2.LINE_AA)
        for p in points:
            cv2.circle(image, xy(p), 3, color, -1, cv2.LINE_AA)
        return image

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    written = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        original = np.full((panel_height, panel_width, 3), 250, np.uint8)
        cv2.putText(original, "Source video", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (50, 62, 75), 2, cv2.LINE_AA)
        cv2.putText(original, f"{written / fps:.2f} s  /  frame {written}", (18, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (105, 115, 125), 1, cv2.LINE_AA)
        original[64:704] = cv2.resize(frame, (360, 640))
        j = lookup.get(written)
        left = pose_panel(None if j is None else raw[j], "Raw")
        middle = pose_panel(None if j is None else target[j], "Height correction")
        right = pose_panel(None if j is None else smoothed[j], "+ Smoothing")
        writer.write(np.concatenate([original, left, middle, right], axis=1))
        written += 1
    cap.release()
    writer.release()
    if written != total_frames:
        raise RuntimeError(f"Comparison video frame mismatch: {written} != {total_frames}")
    stats = {"comparison_frames": written, "comparison_fps": fps, "comparison_panels": 4, "smoothing_included": True, "source_frame_for_3d_comparison": 300, "missing_frame_preserved": 621 not in lookup}
    (out / "visualization.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats), flush=True)


# 실행 순서: 추출 → 높이 보정 → 추가 평균 → 높이 보정 → 시각화



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--existing-raw-npz", type=Path, help="Reuse a previously extracted class-format NPZ")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    video = args.video.resolve()
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video}")
    video_info = {"filename": video.name, "fps": cap.get(cv2.CAP_PROP_FPS), "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), "sha256": hashlib.sha256(video.read_bytes()).hexdigest()}
    cap.release()
    video_info["duration_seconds"] = video_info["total_frames"] / video_info["fps"]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    if args.existing_raw_npz:
        npz = args.existing_raw_npz.resolve()
        extraction_mode = "Reused the prior output of the supplied extract_3d_keypoints function"
    else:
        # 추출 함수와 MediaPipe 설정은 교수님께서 제공하신 코드와 같다.
        import mediapipe as mp
        global pose_model
        pose_model = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        try:
            extract_3d_keypoints(str(video), str(output), "dance_video")
        finally:
            pose_model.close()
        npz = output / "dance_video.npz"
        extraction_mode = "Called the supplied extract_3d_keypoints function"

    raw = load_raw_keypoints(str(npz))
    target = create_height_corrected_target(raw)
    rows = np.load(npz, allow_pickle=True)["data"]
    frames = np.unique(rows[:, 0]).astype(np.int64)
    assert raw.shape == target.shape == (len(frames), 33, 3)
    assert np.isfinite(target).all()
    assert np.array_equal(raw[:, :, 0], target[:, :, 0])
    assert np.array_equal(raw[:, :, 2], target[:, :, 2])
    foot_raw = np.minimum(raw[:, 31, 1], raw[:, 32, 1])
    foot_target = np.minimum(target[:, 31, 1], target[:, 32, 1])
    assert np.all(foot_target == 0)
    np.save(output / "dance_video_raw.npy", raw)
    np.save(output / "dance_video_target.npy", target)
    np.save(output / "source_frame_indices.npy", frames)
    if npz != output / "dance_video.npz":
        shutil.copy2(npz, output / "dance_video.npz")
    export_unity_csv(target, str(output / "dance_video_target.csv"))
    sample = int(np.flatnonzero(frames == 300)[0])
    info = {
        "video": video_info,
        "source_video_url": "https://www.youtube.com/shorts/Ik1o8gNVgUw",
        "extraction_mode": extraction_mode,
        "raw_npz_sha256": hashlib.sha256(npz.read_bytes()).hexdigest(),
        "detected_frames": len(frames),
        "landmarks_per_frame": 33,
        "missing_frame_count": video_info["total_frames"] - len(frames),
        "missing_source_frames": sorted(set(range(video_info["total_frames"])) - set(frames.tolist())),
        "extraction_settings": {"model_complexity": 2, "smooth_landmarks": True},
        "postprocessing": "Supplied create_height_corrected_target only",
        "additional_postprocessing": None,
        "example": {"source_frame": 300, "seconds": 300 / video_info["fps"], "lower_foot_y_before": float(foot_raw[sample]), "lower_foot_y_after": float(foot_target[sample])},
        "checks": {"x_unchanged": True, "z_unchanged": True, "lower_foot_y_zero_in_all_detected_frames": True},
    }
    (output / "analysis.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=2))
    summary = add_smoothing_outputs(output)
    print("Added five-frame smoothing:", summary["example"], flush=True)
    make_comparisons(video, output)
    print(f"Results saved: {output}", flush=True)


if __name__ == "__main__":
    main()
