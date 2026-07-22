# -*- coding: utf-8 -*-
"""仅使用平移（不缩放、不旋转）的图片顺序拼接工具。"""

from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import cv2
import numpy as np


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def natural_key(path: Path) -> list[object]:
    """自然排序：让 img2 排在 img10 前面。"""
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


def collect_images(inputs: list[str]) -> list[Path]:
    """接收图片、文件夹或通配符，返回有顺序的图片列表。"""
    images: list[Path] = []
    for text in inputs:
        path = Path(text)
        if path.is_dir():
            found = [
                item
                for item in path.iterdir()
                if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES
            ]
            images.extend(sorted(found, key=natural_key))
        elif path.is_file():
            images.append(path)
        else:
            found = [
                Path(item)
                for item in glob.glob(text)
                if Path(item).suffix.lower() in IMAGE_SUFFIXES
            ]
            images.extend(sorted(found, key=natural_key))

    # 去重，但保留用户第一次给出的顺序。
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in images:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)

    if len(unique) < 2:
        raise ValueError("至少需要输入两张有效图片。")
    return unique


def read_image(path: Path) -> np.ndarray:
    """读取图片；这种写法兼容 Windows 中文路径。"""
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图片：{path}")
    return image


def find_features(image: np.ndarray, mask: np.ndarray | None = None):
    """提取 SIFT 特征点；mask 可限制只使用指定区域。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detector = cv2.SIFT_create(nfeatures=5000)
    if mask is not None:
        mask = mask.astype(np.uint8)
    keypoints, descriptors = detector.detectAndCompute(gray, mask)
    if descriptors is None or len(keypoints) < 2:
        raise ValueError("图片中的可用特征点太少。")
    return keypoints, descriptors


def robust_translation(
    deltas: np.ndarray,
    threshold: float,
    max_trials: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """找出最密集的一组位移，作为纯平移版 RANSAC。"""
    rng = np.random.default_rng(0)
    if len(deltas) > max_trials:
        indices = rng.choice(len(deltas), max_trials, replace=False)
        candidates = deltas[indices]
    else:
        candidates = deltas

    best_mask = np.zeros(len(deltas), dtype=bool)
    for candidate in candidates:
        mask = np.linalg.norm(deltas - candidate, axis=1) <= threshold
        if mask.sum() > best_mask.sum():
            best_mask = mask

    # 用内点中位数细化结果，减少错误匹配的影响。
    for _ in range(3):
        center = np.median(deltas[best_mask], axis=0)
        best_mask = np.linalg.norm(deltas - center, axis=1) <= threshold

    return np.median(deltas[best_mask], axis=0), best_mask


def estimate_translation(
    previous_features,
    current_features,
    threshold: float,
    min_inliers: int,
) -> tuple[float, float, int, int]:
    """估算当前图相对上一张图的纯平移量 dx、dy。"""
    previous_keypoints, previous_descriptors = previous_features
    current_keypoints, current_descriptors = current_features

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(previous_descriptors, current_descriptors, k=2)

    # Lowe ratio test：去掉模棱两可的特征匹配。
    good_matches = [
        first
        for first, second in pairs
        if first.distance < 0.75 * second.distance
    ]
    if len(good_matches) < min_inliers:
        raise ValueError(f"可靠匹配太少：只有 {len(good_matches)} 个。")

    # 同一个场景点满足：上一张坐标 + 上一张位置 = 当前坐标 + 当前位置。
    # 所以“上一张坐标 - 当前坐标”就是当前图相对上一张图的位移。
    deltas = np.array(
        [
            np.subtract(
                previous_keypoints[match.queryIdx].pt,
                current_keypoints[match.trainIdx].pt,
            )
            for match in good_matches
        ],
        dtype=np.float32,
    )

    translation, inlier_mask = robust_translation(deltas, threshold)
    inlier_count = int(inlier_mask.sum())
    if inlier_count < min_inliers:
        raise ValueError(
            f"位移一致的匹配太少：{inlier_count}/{len(good_matches)} 个。"
        )

    dx, dy = map(float, translation)
    return dx, dy, len(good_matches), inlier_count


def stitch_translation_only(
    paths: list[Path],
    threshold: float = 5.0,
    min_inliers: int = 8,
) -> np.ndarray:
    """依次计算相邻图片的位置，再合成一张大图。"""
    images = [read_image(path) for path in paths]
    positions = [np.array([0.0, 0.0], dtype=np.float64)]

    previous_features = find_features(images[0])
    for index in range(1, len(images)):
        current_features = find_features(images[index])
        try:
            dx, dy, match_count, inlier_count = estimate_translation(
                previous_features,
                current_features,
                threshold,
                min_inliers,
            )
        except ValueError as error:
            raise ValueError(
                f"第 {index} 张与第 {index + 1} 张无法拼接：{error}"
            ) from error

        # 限制为有重叠的图片，避免错误匹配产生异常大的画布。
        previous_height, previous_width = images[index - 1].shape[:2]
        current_height, current_width = images[index].shape[:2]
        has_overlap = (
            dx < previous_width
            and dx + current_width > 0
            and dy < previous_height
            and dy + current_height > 0
        )
        if not has_overlap:
            raise ValueError(
                f"第 {index} 张与第 {index + 1} 张的估算位置没有重叠，"
                "可能是图片顺序不对或公共区域太少。"
            )

        # 只累加平移，不调用 resize、仿射或透视变换。
        positions.append(positions[-1] + np.array([dx, dy]))
        previous_features = current_features
        print(
            f"[{index + 1}/{len(images)}] dx={dx:8.2f}, dy={dy:8.2f}, "
            f"内点={inlier_count}/{match_count}"
        )

    rounded_positions = np.rint(positions).astype(int)
    left = min(x for x, _ in rounded_positions)
    top = min(y for _, y in rounded_positions)
    right = max(
        x + image.shape[1]
        for image, (x, y) in zip(images, rounded_positions)
    )
    bottom = max(
        y + image.shape[0]
        for image, (x, y) in zip(images, rounded_positions)
    )

    width, height = right - left, bottom - top
    result = np.zeros((height, width, 3), dtype=np.uint8)
    occupied = np.zeros((height, width), dtype=bool)

    # 图 1 先放入；后面的图保留重叠区，只补画布缺失的部分。
    for image, (x, y) in zip(images, rounded_positions):
        x0, y0 = x - left, y - top
        h, w = image.shape[:2]
        result_roi = result[y0:y0 + h, x0:x0 + w]
        occupied_roi = occupied[y0:y0 + h, x0:x0 + w]
        missing = ~occupied_roi
        result_roi[missing] = image[missing]
        occupied_roi[:] = True

    return result


def save_image(path: Path, image: np.ndarray) -> None:
    """保存图片，并兼容 Windows 中文路径。"""
    if not path.suffix:
        path = path.with_suffix(".png")
    if path.exists():
        raise FileExistsError(f"输出文件已存在，请换一个名字：{path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(path.suffix, image)
    if not success:
        raise ValueError(f"不支持这个输出格式：{path.suffix}")
    encoded.tofile(path)
    print(f"拼接完成：{path.resolve()}")
    print(f"输出尺寸：{image.shape[1]} x {image.shape[0]}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="按输入顺序拼接图片，只允许水平和垂直平移。"
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="图片、图片文件夹或通配符；文件夹内按文件名自然排序",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="输出图片的路径和名字；省略时会提示输入",
    )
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
        help="每对图片至少需要多少个位移内点，默认 8",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = collect_images(args.inputs)
    output_text = args.output or input("请输入输出图片的路径和名字：").strip()
    if not output_text:
        raise ValueError("输出文件名不能为空。")

    print(f"共读取 {len(paths)} 张图片，将按以下顺序拼接：")
    for index, path in enumerate(paths, start=1):
        print(f"  {index:>2}. {path.name}")

    result = stitch_translation_only(
        paths,
        threshold=args.threshold,
        min_inliers=args.min_inliers,
    )
    save_image(Path(output_text), result)


if __name__ == "__main__":
    main()
