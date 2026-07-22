# -*- coding: utf-8 -*-
"""把一组新图片逐张平移贴到已有大图上，不旋转、不缩放。"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from parallel_stitch import (
    collect_images,
    estimate_translation,
    find_features,
    read_image,
    robust_translation,
    save_image,
)


def expand_canvas(
    result: np.ndarray,
    owner: np.ndarray,
    bounds: tuple[int, int, int, int],
    x: int,
    y: int,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """需要时扩展画布，同时保留像素来源和世界坐标。"""
    left, top, right, bottom = bounds
    new_bounds = (
        min(left, x),
        min(top, y),
        max(right, x + width),
        max(bottom, y + height),
    )
    if new_bounds == bounds:
        return result, owner, bounds

    new_left, new_top, new_right, new_bottom = new_bounds
    new_result = np.zeros(
        (new_bottom - new_top, new_right - new_left, 3), dtype=np.uint8
    )
    new_owner = np.zeros(
        (new_bottom - new_top, new_right - new_left), dtype=np.uint8
    )
    offset_x, offset_y = left - new_left, top - new_top
    old_height, old_width = owner.shape
    new_result[
        offset_y:offset_y + old_height,
        offset_x:offset_x + old_width,
    ] = result
    new_owner[
        offset_y:offset_y + old_height,
        offset_x:offset_x + old_width,
    ] = owner
    return new_result, new_owner, new_bounds


def paste_missing(
    result: np.ndarray,
    owner: np.ndarray,
    bounds: tuple[int, int, int, int],
    image: np.ndarray,
    position: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """只填 global 空白，并把新增像素标记为 G2。"""
    x, y = np.rint(position).astype(int)
    height, width = image.shape[:2]
    result, owner, bounds = expand_canvas(
        result, owner, bounds, x, y, width, height
    )

    left, top, _, _ = bounds
    x0, y0 = x - left, y - top
    result_roi = result[y0:y0 + height, x0:x0 + width]
    owner_roi = owner[y0:y0 + height, x0:x0 + width]
    missing = owner_roi == 0
    result_roi[missing] = image[missing]
    owner_roi[missing] = 2
    return result, owner, bounds


def estimate_translation_near(
    reference_features,
    current_features,
    expected: np.ndarray,
    max_correction: float,
    reacquire_correction: float,
    threshold: float,
    min_inliers: int,
) -> tuple[np.ndarray | None, int, int, str]:
    """先在小范围找局部锚点；失败后用更严格条件扩大范围。"""
    reference_keypoints, reference_descriptors = reference_features
    current_keypoints, current_descriptors = current_features
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(reference_descriptors, current_descriptors, k=2)
    good_matches = [
        first
        for first, second in pairs
        if first.distance < 0.75 * second.distance
    ]

    deltas = np.array(
        [
            np.subtract(
                reference_keypoints[match.queryIdx].pt,
                current_keypoints[match.trainIdx].pt,
            )
            for match in good_matches
        ],
        dtype=np.float32,
    )
    if len(deltas) == 0:
        return None, len(good_matches), 0, "失败"

    distances = np.linalg.norm(deltas - expected, axis=1)

    def solve(radius: float, required: int):
        """在指定半径内寻找最密集的纯平移匹配簇。"""
        candidate_ids = np.flatnonzero(distances <= radius)
        if len(candidate_ids) < required:
            return None, len(candidate_ids), np.zeros(2)

        translation, inlier_mask = robust_translation(
            deltas[candidate_ids], threshold
        )
        inlier_count = int(inlier_mask.sum())
        if inlier_count < required:
            return None, inlier_count, np.zeros(2)

        # 重捕获时还要确认特征不是挤在一个小物体或一条短边上。
        inlier_ids = candidate_ids[inlier_mask]
        current_points = np.array(
            [
                current_keypoints[good_matches[item].trainIdx].pt
                for item in inlier_ids
            ],
            dtype=np.float32,
        )
        spread = np.ptp(current_points, axis=0)
        return translation, inlier_count, spread

    translation, inlier_count, _ = solve(max_correction, min_inliers)
    if translation is not None:
        return translation, len(good_matches), inlier_count, "近邻"

    # 小范围失败时允许重捕获，但要求更多且分布更开的内点。
    reacquire_min_inliers = max(12, min_inliers)
    translation, inlier_count, spread = solve(
        reacquire_correction, reacquire_min_inliers
    )
    if translation is not None and np.all(spread >= 80.0):
        return translation, len(good_matches), inlier_count, "重捕获"

    return None, len(good_matches), inlier_count, "失败"

def append_to_base(
    base_path: Path,
    image_paths: list[Path],
    threshold: float = 5.0,
    min_inliers: int = 8,
    search_margin: int = 300,
    max_correction: float = 20.0,
    reacquire_correction: float = 80.0,
    g1_weight: float = 0.5,
    max_anchor_gap: float = 45.0,
) -> np.ndarray:
    """让当前 G2 同时匹配局部 global 中的左侧 G1 和头顶 G2。"""
    if not 0.0 < g1_weight < 1.0:
        raise ValueError("g1_weight 必须在 0 和 1 之间。")

    base = read_image(base_path)
    images = [read_image(path) for path in image_paths]
    base_height, base_width = base.shape[:2]

    # owner：0=空白，1=G1，2=已贴入 global 的 G2。
    # 这样匹配时可以分别统计左侧 G1 与头顶 G2，粘贴时也不会覆盖旧像素。
    result = base.copy()
    base_valid = np.any(base != 0, axis=2)
    owner = np.zeros(base_valid.shape, dtype=np.uint8)
    owner[base_valid] = 1
    bounds = (0, 0, base_width, base_height)
    positions: list[np.ndarray] = []

    # 返程 G2 从 G1 航线的顶端开始，只搜索顶部约两张图高的区域。
    first_image = images[0]
    start_height = min(base_height, first_image.shape[0] * 2)
    start_roi = result[:start_height, :base_width]
    first_features = find_features(first_image)
    try:
        dx, dy, match_count, inlier_count = estimate_translation(
            find_features(start_roi, base_valid[:start_height] * 255),
            first_features,
            threshold,
            min_inliers,
        )
    except ValueError as error:
        raise ValueError(f"第 1 张新图无法在 G1 顶端定位：{error}") from error

    first_position = np.array([dx, dy], dtype=np.float64)
    positions.append(first_position)
    result, owner, bounds = paste_missing(
        result, owner, bounds, first_image, first_position
    )
    print(
        f"[1/{len(images)}] x={dx:8.2f}, y={dy:8.2f}, "
        f"内点={inlier_count}/{match_count}"
    )

    # 上一张原图只负责预测搜索窗口；最终位置由局部 global 中
    # 左侧 G1 与头顶已贴 G2 两个锚点等权决定。
    previous_features = first_features
    for index in range(1, len(images)):
        previous_image = images[index - 1]
        current_image = images[index]
        previous_height, previous_width = previous_image.shape[:2]
        current_features = find_features(current_image)

        # 先由上一张 G2 预测当前位置；这一匹配通常有数百个内点。
        relative_dx, relative_dy, _, relative_inliers = estimate_translation(
            previous_features,
            current_features,
            threshold,
            min_inliers,
        )
        predicted = positions[-1] + np.array([relative_dx, relative_dy])

        # 从当前融合结果截取局部 global，而不是只截原始 G1。
        current_height, current_width = current_image.shape[:2]
        predicted_x, predicted_y = np.rint(predicted).astype(int)
        bound_left, bound_top, bound_right, bound_bottom = bounds
        roi_left = max(bound_left, predicted_x - search_margin)
        roi_top = max(bound_top, predicted_y - search_margin)
        roi_right = min(
            bound_right, predicted_x + current_width + search_margin
        )
        roi_bottom = min(
            bound_bottom, predicted_y + current_height + search_margin
        )
        canvas_left = roi_left - bound_left
        canvas_top = roi_top - bound_top
        canvas_right = roi_right - bound_left
        canvas_bottom = roi_bottom - bound_top
        local_global = result[
            canvas_top:canvas_bottom,
            canvas_left:canvas_right,
        ]
        local_owner = owner[
            canvas_top:canvas_bottom,
            canvas_left:canvas_right,
        ]

        # 左侧掩码只取 global 中的 G1。
        g1_mask = (local_owner == 1).astype(np.uint8) * 255

        # 单独建立“头顶 G2 局部层”。输出中 G1 不允许被覆盖，所以此前
        # G2 与 G1 重叠的像素并不可见；定位层保留上一张 G2 的完整局部，
        # 只用于匹配，不会写入最终图片。
        top_local = np.zeros_like(local_global)
        top_mask = np.zeros(local_owner.shape, dtype=np.uint8)
        previous_x, previous_y = np.rint(positions[-1]).astype(int)
        footprint_left = max(roi_left, previous_x)
        footprint_top = max(roi_top, previous_y)
        footprint_right = min(roi_right, previous_x + previous_width)
        footprint_bottom = min(roi_bottom, previous_y + previous_height)
        if (
            footprint_left < footprint_right
            and footprint_top < footprint_bottom
        ):
            fx0, fy0 = footprint_left - roi_left, footprint_top - roi_top
            fx1, fy1 = footprint_right - roi_left, footprint_bottom - roi_top
            sx0, sy0 = footprint_left - previous_x, footprint_top - previous_y
            sx1 = sx0 + footprint_right - footprint_left
            sy1 = sy0 + footprint_bottom - footprint_top
            top_local[fy0:fy1, fx0:fx1] = previous_image[sy0:sy1, sx0:sx1]
            top_mask[fy0:fy1, fx0:fx1] = 255

        expected_local = predicted - np.array([roi_left, roi_top])

        def match_local(reference: np.ndarray, mask: np.ndarray):
            return estimate_translation_near(
                find_features(reference, mask),
                current_features,
                expected_local,
                max_correction,
                reacquire_correction,
                threshold,
                min_inliers,
            )

        try:
            g1_shift, g1_matches, g1_inliers, g1_mode = match_local(
                local_global, g1_mask
            )
        except ValueError:
            g1_shift, g1_matches, g1_inliers, g1_mode = None, 0, 0, "失败"
        try:
            top_shift, top_matches, top_inliers, top_mode = match_local(
                top_local, top_mask
            )
        except ValueError:
            top_shift, top_matches, top_inliers, top_mode = (
                None,
                0,
                0,
                "失败",
            )

        if g1_shift is None or top_shift is None:
            raise ValueError(
                f"第 {index + 1} 张无法同时匹配局部 global 中的左侧 G1 "
                f"和头顶 G2（G1={g1_inliers}/{g1_matches}，"
                f"G2={top_inliers}/{top_matches}）；已停止。"
            )

        roi_origin = np.array([roi_left, roi_top])
        g1_position = roi_origin + g1_shift
        top_position = roi_origin + top_shift
        anchor_gap = float(np.linalg.norm(g1_position - top_position))
        if anchor_gap > max_anchor_gap:
            raise ValueError(
                f"第 {index + 1} 张的左右锚点相差 {anchor_gap:.2f}px，"
                f"超过允许的 {max_anchor_gap:.2f}px；纯平移无法同时对齐。"
            )

        # 两侧各占固定权重，不让特征更多的头顶 G2 淹没左侧 G1。
        position = (
            g1_weight * g1_position
            + (1.0 - g1_weight) * top_position
        )

        step_x, step_y = position - positions[-1]
        has_overlap = (
            step_x < previous_width
            and step_x + current_width > 0
            and step_y < previous_height
            and step_y + current_height > 0
        )
        if not has_overlap:
            raise ValueError(
                f"第 {index + 1} 张新图与上一张没有重叠，局部定位不可靠。"
            )

        positions.append(position)
        previous_features = current_features
        result, owner, bounds = paste_missing(
            result, owner, bounds, current_image, position
        )
        print(
            f"[{index + 1}/{len(images)}] "
            f"x={position[0]:8.2f}, y={position[1]:8.2f}, "
            f"dx={step_x:7.2f}, dy={step_y:7.2f}, "
            f"两锚差={anchor_gap:5.2f}px, "
            f"G1={g1_mode}:{g1_inliers}/{g1_matches}, "
            f"头顶G2={top_mode}:{top_inliers}/{top_matches}, "
            f"相邻预测内点={relative_inliers}"
        )

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="把新图片逐张平移贴到已有大图上。"
    )
    parser.add_argument("base", help="作为底图的大图路径")
    parser.add_argument(
        "inputs",
        nargs="+",
        help="要追加的图片、文件夹或通配符",
    )
    parser.add_argument("-o", "--output", help="输出图片路径；省略时提示输入")
    parser.add_argument(
        "--threshold",
        type=float,
        default=5.0,
        help="位移内点允许的像素误差，默认 5.0",
    )
    parser.add_argument(
        "--min-inliers",
        type=int,
        default=8,
        help="每对图片至少需要的位移内点数，默认 8",
    )
    parser.add_argument(
        "--search-margin",
        type=int,
        default=300,
        help="以上一张位置为中心向外扩展的搜索范围，默认 300 像素",
    )
    parser.add_argument(
        "--max-correction",
        type=float,
        default=20.0,
        help="局部匹配普通搜索的校正范围，默认 20 像素",
    )
    parser.add_argument(
        "--reacquire-correction",
        type=float,
        default=80.0,
        help="小范围失败后重捕获的范围，默认 80 像素",
    )
    parser.add_argument(
        "--g1-weight",
        type=float,
        default=0.5,
        help="最终位置中 G1 锚点的权重，默认 0.5（两侧等权）",
    )
    parser.add_argument(
        "--max-anchor-gap",
        type=float,
        default=45.0,
        help="G1 与头顶 G2 锚点允许的最大差距，默认 45 像素",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_path = Path(args.base).resolve()
    if not base_path.is_file():
        raise FileNotFoundError(f"找不到底图：{base_path}")

    image_paths = collect_images(args.inputs)
    output_text = args.output or input("请输入输出图片的路径和名字：").strip()
    if not output_text:
        raise ValueError("输出文件名不能为空。")

    print(f"底图：{base_path.name}")
    print(f"将按文件名顺序追加 {len(image_paths)} 张图片。")
    result = append_to_base(
        base_path,
        image_paths,
        threshold=args.threshold,
        min_inliers=args.min_inliers,
        search_margin=args.search_margin,
        max_correction=args.max_correction,
        reacquire_correction=args.reacquire_correction,
        g1_weight=args.g1_weight,
        max_anchor_gap=args.max_anchor_gap,
    )
    save_image(Path(output_text), result)


if __name__ == "__main__":
    main()
