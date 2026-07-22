# Translation-Only Image Stitching

Two small Python tools for stitching ordered, overlapping images using translation only. They are intended for aerial or scan-like image sequences captured with a nearly constant camera heading, altitude, and scale.

The tools deliberately do **not** rotate, resize, warp, blend, or apply a homography. Source pixels are pasted directly into the output, and pixels already present in the mosaic take priority.

## Files

- `parallel_stitch.py` builds a new mosaic from an ordered image sequence.
- `append_to_base.py` appends an ordered image sequence to an existing mosaic while using both the base mosaic and the previous incoming image as local position anchors.

`append_to_base.py` imports shared helpers from `parallel_stitch.py`, so keep both files in the same directory.

## Requirements

- Python 3.10 or newer
- NumPy
- OpenCV with SIFT support

Install the dependencies with:

```bash
python -m pip install numpy opencv-python
```

## 1. Build a mosaic from sequential images

Pass individual image paths, one or more folders, or glob patterns:

```bash
python parallel_stitch.py ./images -o stitched.png
```

Windows PowerShell example:

```powershell
python .\parallel_stitch.py ".\images" -o ".\stitched.png"
```

When a folder or glob pattern is supplied, files are naturally sorted by name, so `img2.png` is placed before `img10.png`.

### Optional arguments

| Argument | Default | Description |
| --- | ---: | --- |
| `--threshold` | `5.0` | Maximum pixel residual used to classify a translation match as an inlier. |
| `--min-inliers` | `8` | Minimum number of consistent matches required between images. |

## 2. Append images to an existing mosaic

Use an existing mosaic as the base, followed by the new ordered images:

```bash
python append_to_base.py base.png ./new_images -o extended.png
```

Windows PowerShell example:

```powershell
python .\append_to_base.py ".\base.png" ".\new_images" -o ".\extended.png"
```

The first incoming image is located near the top of the base mosaic. For every later image, the script:

1. Matches it against the previous incoming image to predict a local search position.
2. Matches it against nearby pixels belonging to the original base mosaic.
3. Matches it against a local reference layer made from the previous incoming image.
4. Combines the two anchor positions using a fixed weight.
5. Stops if either anchor is unreliable or if the two anchors disagree beyond the configured limit.
6. Pastes only pixels that are still empty in the output.

### Optional arguments

| Argument | Default | Description |
| --- | ---: | --- |
| `--threshold` | `5.0` | Maximum pixel residual for a translation inlier. |
| `--min-inliers` | `8` | Minimum number of consistent feature matches. |
| `--search-margin` | `300` | Extra pixels around the predicted position used for the local search window. |
| `--max-correction` | `20.0` | Normal correction radius around the predicted position. |
| `--reacquire-correction` | `80.0` | Wider correction radius used for strict re-acquisition. |
| `--g1-weight` | `0.5` | Weight assigned to the base-mosaic anchor; the previous-image anchor receives `1 - g1_weight`. |
| `--max-anchor-gap` | `45.0` | Maximum allowed distance in pixels between the two anchor positions. |

## Matching method

Both tools use the same core procedure:

1. Detect up to 5,000 SIFT features per image.
2. Match descriptors with a brute-force L2 matcher.
3. Apply Lowe's ratio test to remove ambiguous matches.
4. Compute displacement vectors between matched keypoints.
5. Select the densest displacement cluster with a translation-only RANSAC-style search.
6. Refine the translation using the median displacement of the inliers.
7. Round the final position to integer pixel coordinates and paste the original pixel values.

## Pixel and overlap behavior

- No interpolation or geometric transform is applied.
- The first image has priority in overlapping areas in `parallel_stitch.py`.
- Existing non-black base pixels have priority in `append_to_base.py`.
- Pure-black pixels in the base mosaic are treated as empty and may be filled by incoming images.
- Later images fill only previously empty pixels; they do not overwrite earlier content.
- Output files are not overwritten automatically. Choose a new output path or remove the old file first.

## Limitations

Translation-only stitching works best when images have strong overlap, useful texture, a nearly fixed camera orientation, a consistent altitude, and an approximately planar scene.

It cannot fully correct rotation, scale changes, perspective changes, lens distortion, rolling-shutter effects, or parallax from elevated objects. Because blending and seam optimization are intentionally disabled, small geometric or exposure differences can remain visible as hard seams.
