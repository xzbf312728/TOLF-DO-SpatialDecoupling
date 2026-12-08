#!/usr/bin/env python3
r"""
compose_triplets_v3_mask.py
本地批量生成 TOLF / DO 三连图（原图 + 黑底白 ROI 二值分割掩膜 + Grad-CAM 叠加图）

核心升级（对齐参考图与论文 Fig. 4 风格）：
  1. 第二幅图输出【纯黑底 + 纯白 ROI 二值分割掩膜（Binary Segmentation Mask）】而非裁剪块：
     - 优先读取 YOLO_Dataset_Combined\labels（自动递归扫描 train/val/test）中的 .txt 多边形分割标注，
       按原图空间坐标精准光栅化为黑底(0)白前景(255)二值图；
     - 若个别外部样本在 YOLO labels 中找不到对应 .txt，自动回退从 GradCAM_Composite_255 的彩色激活区域
       提取二值掩膜（支持 --strict_yolo 关闭回退），并在汇总表与日志中透明标明掩膜来源。
  2. 支持两种排版方向 + 一键 3 列组图：
     - --layout vertical   （默认，对齐参考图与论文 Fig. 4：上=原图，中=黑底白ROI掩膜，下=Grad-CAM）
     - --layout horizontal （左=原图，中=黑底白ROI掩膜，右=Grad-CAM）
     - --grid_cols 3       （可选：把同组多例横向拼成 3 列对比大图，复刻参考图版式）
  3. 同步单独导出所有黑底白 ROI 二值掩膜原图（Binary_Masks\DO 与 TOLF），方便直接放进 WPS PPT / Fig. 4。

依赖（若未安装请先运行一次）：
  pip install pillow numpy

常用命令示例：
  # 1. 先检测对齐情况与 YOLO 标签覆盖率（1 秒出结果，不写图）
  python compose_triplets_v3_mask.py --dry_run

  # 2. 默认竖排三连图（完全对齐参考图：原图 / 黑底白ROI / Grad-CAM）
  python compose_triplets_v3_mask.py --show_filename

  # 3. 竖排无文字纯净版（最适合直接拖进 PPT 拼 Fig. 4）
  python compose_triplets_v3_mask.py --no_header

  # 4. 横排三连图
  python compose_triplets_v3_mask.py --layout horizontal --show_filename

  # 5. 只拼指定病例并合成一张 3 列对比大图（例如按患者编号过滤）
  python compose_triplets_v3_mask.py --filter case01 case02 case03 --grid_cols 3
"""

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
except ImportError:
    print("[错误] 缺少依赖，请先在终端运行: pip install pillow numpy")
    sys.exit(1)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

DEFAULT_FULL_DIR = "outputs/full_255_bone"
DEFAULT_CAM_DIR = "outputs/gradcam_overlays"
DEFAULT_YOLO_IMAGES_DIR = "data/yolo_seg/images"
DEFAULT_YOLO_LABELS_DIR = "data/yolo_seg/labels"
DEFAULT_OUT_DIR = "outputs/triplets_binary_mask"

PREFIX_RANK_RE = re.compile(
    r"^(?:cam[_\-]+)?(?:(?:do|tolf)[_\-]+rank[_\-]+\d+[_\-]+|full[_\-]+)",
    re.IGNORECASE,
)
SLICE_CORE_RE = re.compile(r"(\d+_C\d+_S\d+(?:_HITL)?)", re.IGNORECASE)
CAM_PREFIX_RE = re.compile(r"^cam[_\-]+", re.IGNORECASE)


def extract_keys(stem: str) -> List[str]:
    """按精确度从高到低生成切片匹配键（兼容 full_ / cam_DO_rank_xxxx_ / 1_C0158_S0157_HITL）。"""
    s0 = stem.strip().lower()
    keys: List[str] = []

    def add(k: str):
        k = k.strip("_- ")
        if k and k not in keys:
            keys.append(k)

    add(s0)
    add(CAM_PREFIX_RE.sub("", s0))
    add(PREFIX_RANK_RE.sub("", s0))

    m = SLICE_CORE_RE.search(s0)
    if m:
        core = m.group(1).lower()
        add(core)
        if core.endswith("_hitl"):
            add(core[:-5])
    return keys


def infer_class_from_name(p: Path) -> str:
    """从文件名或上级目录判断 DO / TOLF。"""
    low = p.stem.lower()
    if re.match(r"^(?:cam[_\-]+)?do[_\-]", low):
        return "DO"
    if re.match(r"^(?:cam[_\-]+)?tolf[_\-]", low):
        return "TOLF"
    for part in reversed(p.parts[:-1]):
        pl = part.lower()
        if pl == "do":
            return "DO"
        if pl == "tolf":
            return "TOLF"
    return "UNKNOWN"


def collect_files(root: Path, exts: set) -> List[Path]:
    if not root.exists():
        return []
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts]
    files.sort()
    return files


def build_lookup(files: List[Path]) -> Dict[str, Path]:
    lookup: Dict[str, Path] = {}
    for p in files:
        for k in extract_keys(p.stem):
            lookup.setdefault(k, p)
    return lookup


def match_file(target_stem: str, lookup: Dict[str, Path]) -> Optional[Path]:
    for k in extract_keys(target_stem):
        if k in lookup:
            return lookup[k]
    return None


def render_yolo_mask(label_path: Path, width: int, height: int) -> Tuple[Image.Image, str]:
    """
    将 YOLO .txt 标签精准绘制为纯黑底(0) + 纯白 ROI(255) 的二值分割掩膜。
    自动兼容：
      - YOLO-seg 多边形格式：cls x1 y1 x2 y2 x3 y3 ...
      - YOLO-det 矩形框格式：cls cx cy w h
    """
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    poly_cnt = 0
    box_cnt = 0

    lines = label_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            vals = [float(x) for x in parts[1:]]
        except ValueError:
            continue

        if len(vals) >= 6 and len(vals) % 2 == 0:
            # YOLO 分割多边形（归一化坐标 0~1）
            pts = [(vals[i] * width, vals[i + 1] * height) for i in range(0, len(vals), 2)]
            draw.polygon(pts, fill=255)
            poly_cnt += 1
        elif len(vals) == 4:
            # YOLO 检测框兜底
            cx, cy, bw, bh = vals
            x1 = max(0.0, (cx - bw / 2.0) * width)
            y1 = max(0.0, (cy - bh / 2.0) * height)
            x2 = min(float(width - 1), (cx + bw / 2.0) * width)
            y2 = min(float(height - 1), (cy + bh / 2.0) * height)
            draw.rectangle([x1, y1, x2, y2], fill=255)
            box_cnt += 1

    kind = "YOLO_POLY" if poly_cnt > 0 else ("YOLO_BOX" if box_cnt > 0 else "YOLO_EMPTY")
    return mask.convert("RGB"), kind


def extract_mask_from_gradcam(cam_img: Image.Image, chroma_thresh: int = 28) -> Image.Image:
    """
    兜底模式：当某张外部测试切片未在 YOLO_Dataset_Combined\labels 找到对应 .txt 时，
    直接利用 Mask-Constrained Grad-CAM 叠加图中“背景 CT 为纯灰度、掩膜内为彩色热图”的特性，
    反提取纯净的黑底白 ROI 二值分割掩膜（开运算去 JPEG 边缘噪点 + 闭运算填微孔）。
    """
    arr = np.asarray(cam_img.convert("RGB"), dtype=np.int16)
    chroma = arr.max(axis=2) - arr.min(axis=2)
    bin_arr = np.where(chroma > chroma_thresh, 255, 0).astype(np.uint8)
    mask_l = Image.fromarray(bin_arr, mode="L")
    # 先开运算去除 JPEG 8x8 压缩产生的孤立散点，再闭运算平滑边缘
    mask_l = mask_l.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    mask_l = mask_l.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    return mask_l.convert("RGB")


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        [
            r"C:\Windows\Fonts\timesbd.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\times.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        ]
    )
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def resize_panel(img: Image.Image, size: int, is_mask: bool = False) -> Image.Image:
    resample = Image.Resampling.NEAREST if is_mask else Image.Resampling.LANCZOS
    return img.convert("RGB").resize((size, size), resample=resample)


def compose_single_triplet(
    im_full_raw: Image.Image,
    im_mask_raw: Image.Image,
    im_cam_raw: Image.Image,
    cls_label: str,
    stem_name: str,
    layout: str = "vertical",
    panel_size: int = 384,
    gap: int = 18,
    margin: int = 20,
    with_header: bool = True,
    show_filename: bool = False,
) -> Image.Image:
    """
    极简扁平 SCI 风格三连图：纯白底、Times New Roman、深藏青/石板灰、1px 细框。
    layout='vertical' 完全对应参考图与 Fig. 4（上=原图，中=黑底白ROI二值掩膜，下=Grad-CAM）。
    """
    orig_w, orig_h = im_full_raw.size
    dim_str = f"{orig_w}×{orig_h}"

    im_full = resize_panel(im_full_raw, panel_size, is_mask=False)
    im_mask = resize_panel(im_mask_raw, panel_size, is_mask=True)
    im_cam = resize_panel(im_cam_raw, panel_size, is_mask=False)

    panels = [im_full, im_mask, im_cam]
    titles = [
        f"(a) Original CT Slice ({dim_str})",
        f"(b) Binary Segmentation Mask ({dim_str})",
        f"(c) Mask-Constrained Grad-CAM ({dim_str})",
    ]

    border_col = (203, 213, 225)
    navy_col = (27, 54, 93)
    accent_col = (155, 34, 38) if cls_label == "DO" else (42, 111, 119)
    slate_col = (71, 85, 105)

    font_top = load_font(max(13, int(panel_size * 0.048)), bold=True)
    font_sub = load_font(max(12, int(panel_size * 0.041)), bold=False)
    font_foot = load_font(max(11, int(panel_size * 0.034)), bold=False)

    if layout == "vertical":
        top_bar_h = int(panel_size * 0.115) if with_header else 0
        sub_h = int(panel_size * 0.088) if with_header else 0
        foot_h = int(panel_size * 0.08) if (with_header and show_filename) else 0

        total_w = margin * 2 + panel_size
        total_h = margin * 2 + top_bar_h + 3 * (sub_h + panel_size) + 2 * gap + foot_h

        canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)

        y_cur = margin
        if with_header:
            # 顶部极简细框类别栏（直角扁平，呼应参考图顶部标识但去除厚重圆角）
            bar_h = int(top_bar_h * 0.72)
            draw.rectangle(
                [margin, y_cur, margin + panel_size, y_cur + bar_h],
                fill=(248, 250, 252),
                outline=accent_col,
                width=1,
            )
            top_txt = f"Class: {cls_label}"
            bb = draw.textbbox((0, 0), top_txt, font=font_top)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            draw.text(
                (margin + (panel_size - tw) // 2, y_cur + (bar_h - th) // 2 - 1),
                top_txt,
                fill=accent_col,
                font=font_top,
            )
            y_cur += top_bar_h

        for idx, (im_p, title) in enumerate(zip(panels, titles)):
            if with_header:
                bb = draw.textbbox((0, 0), title, font=font_sub)
                tw, th = bb[2] - bb[0], bb[3] - bb[1]
                draw.text(
                    (margin + (panel_size - tw) // 2, y_cur + (sub_h - th) // 2 - 2),
                    title,
                    fill=navy_col,
                    font=font_sub,
                )
                y_cur += sub_h

            canvas.paste(im_p, (margin, y_cur))
            draw.rectangle(
                [margin - 1, y_cur - 1, margin + panel_size, y_cur + panel_size],
                outline=border_col,
                width=1,
            )
            y_cur += panel_size + (gap if idx < 2 else 0)

        if with_header and show_filename:
            foot_txt = f"ID: {stem_name}"
            bb = draw.textbbox((0, 0), foot_txt, font=font_foot)
            fw = bb[2] - bb[0]
            draw.text(
                ((total_w - fw) // 2, y_cur + int(foot_h * 0.22)),
                foot_txt,
                fill=slate_col,
                font=font_foot,
            )
        return canvas

    # Horizontal layout (Left -> Mid -> Right)
    header_h = int(panel_size * 0.11) if with_header else 0
    foot_h = int(panel_size * 0.08) if (with_header and show_filename) else 0
    total_w = margin * 2 + panel_size * 3 + gap * 2
    total_h = margin * 2 + header_h + panel_size + foot_h

    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    y_img = margin + header_h

    for idx, (im_p, title) in enumerate(zip(panels, titles)):
        x = margin + idx * (panel_size + gap)
        if with_header:
            t_col = accent_col if idx == 1 else navy_col
            bb = draw.textbbox((0, 0), title, font=font_sub)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            draw.text((x + (panel_size - tw) // 2, margin + (header_h - th) // 2 - 2), title, fill=t_col, font=font_sub)
        canvas.paste(im_p, (x, y_img))
        draw.rectangle([x - 1, y_img - 1, x + panel_size, y_img + panel_size], outline=border_col, width=1)

    if with_header and show_filename:
        foot_txt = f"Class: {cls_label}  |  ID: {stem_name}"
        bb = draw.textbbox((0, 0), foot_txt, font=font_foot)
        fw = bb[2] - bb[0]
        draw.text(((total_w - fw) // 2, y_img + panel_size + int(foot_h * 0.22)), foot_txt, fill=slate_col, font=font_foot)
    return canvas


def stitch_grid_columns(images: List[Image.Image], col_gap: int = 24, bg=(255, 255, 255)) -> Image.Image:
    """将多列竖排三连图横向拼接成参考图式多病例对比板。"""
    w = sum(im.width for im in images) + col_gap * (len(images) - 1)
    h = max(im.height for im in images)
    board = Image.new("RGB", (w, h), bg)
    x = 0
    for im in images:
        board.paste(im, (x, 0))
        x += im.width + col_gap
    return board


def main():
    parser = argparse.ArgumentParser(description="批量生成 TOLF/DO 三连图（原图 + 黑底白 ROI 二值掩膜 + Grad-CAM）")
    parser.add_argument("--full_dir", default=DEFAULT_FULL_DIR, help="原始骨窗 CT 目录 (Full_255_Bone)")
    parser.add_argument("--cam_dir", default=DEFAULT_CAM_DIR, help="Grad-CAM 合成输出目录 (GradCAM_Composite_255)")
    parser.add_argument("--yolo_labels_dir", default=DEFAULT_YOLO_LABELS_DIR, help="YOLO 分割 .txt 标签根目录")
    parser.add_argument("--yolo_images_dir", default=DEFAULT_YOLO_IMAGES_DIR, help="YOLO 原图根目录（作原图兜底）")
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR, help="输出根目录")
    parser.add_argument("--layout", choices=["vertical", "horizontal"], default="vertical",
                        help="vertical: 竖排三行（对齐参考图与Fig.4，默认）；horizontal: 横排三列")
    parser.add_argument("--panel_size", type=int, default=384, help="单幅子图显示边长像素（默认 384）")
    parser.add_argument("--no_header", action="store_true", help="输出无文字纯净三连图（适合直接拖入 PPT 拼图）")
    parser.add_argument("--show_filename", action="store_true", help="底部附加样本 ID 方便筛图")
    parser.add_argument("--strict_yolo", action="store_true",
                        help="严格模式：仅处理在 YOLO labels 中找到 .txt 的切片（禁用 Grad-CAM 色彩兜底提掩膜）")
    parser.add_argument("--no_save_masks", action="store_true", help="不单独导出 Binary_Masks 文件夹")
    parser.add_argument("--grid_cols", type=int, default=0,
                        help="可选：每 N 例横向拼成一张多列对比板（如设 3 复刻参考图版式，仅竖排有效）")
    parser.add_argument("--filter", nargs="*", default=[], help="按文件名关键词过滤（如 --filter case01 case02）")
    parser.add_argument("--limit", type=int, default=0, help="每个类别最多导出张数（0 表示全部）")
    parser.add_argument("--dry_run", action="store_true", help="仅检查文件对齐与 YOLO 标签命中情况，不写图")
    args = parser.parse_args()

    full_files = collect_files(Path(args.full_dir), IMAGE_EXTS)
    cam_files = collect_files(Path(args.cam_dir), IMAGE_EXTS)
    yolo_img_files = collect_files(Path(args.yolo_images_dir), IMAGE_EXTS)
    yolo_lbl_files = collect_files(Path(args.yolo_labels_dir), {".txt"})

    print(f"[扫描] Full_255_Bone      : {len(full_files)} 张")
    print(f"[扫描] GradCAM_255        : {len(cam_files)} 张")
    print(f"[扫描] YOLO images (全集) : {len(yolo_img_files)} 张")
    print(f"[扫描] YOLO labels (全集) : {len(yolo_lbl_files)} 个 .txt")

    if not cam_files:
        print("[错误] GradCAM_Composite_255 目录为空或不存在，请检查路径。")
        sys.exit(1)

    full_lookup = build_lookup(full_files)
    yolo_img_lookup = build_lookup(yolo_img_files)
    yolo_lbl_lookup = build_lookup(yolo_lbl_files)

    filters_low = [f.lower() for f in args.filter]

    matched = []
    skipped = []
    cls_counts = Counter()
    mask_src_counts = Counter()

    for p_cam in cam_files:
        if filters_low and not any(kw in p_cam.name.lower() for kw in filters_low):
            continue

        p_full = match_file(p_cam.stem, full_lookup) or match_file(p_cam.stem, yolo_img_lookup)
        p_lbl = match_file(p_cam.stem, yolo_lbl_lookup)

        if p_full is None:
            skipped.append((p_cam.name, "NO_ORIGINAL_CT"))
            continue
        if p_lbl is None and args.strict_yolo:
            skipped.append((p_cam.name, "NO_YOLO_TXT"))
            continue

        cls_label = infer_class_from_name(p_cam)
        if args.limit > 0 and cls_counts[cls_label] >= args.limit:
            continue
        cls_counts[cls_label] += 1

        mask_src = "YOLO_TXT" if p_lbl is not None else "CAM_CHROMA_FALLBACK"
        mask_src_counts[mask_src] += 1
        matched.append((cls_label, p_full, p_lbl, p_cam, mask_src))

    print(
        f"\n[对齐统计] 成功配对: {len(matched)} / {len(cam_files)} 组 "
        f"(类别: {dict(cls_counts)} | 掩膜来源: {dict(mask_src_counts)}) | 跳过: {len(skipped)}"
    )
    if skipped:
        print("  [跳过样例（前 5 项）]")
        for nm, reason in skipped[:5]:
            print(f"    - {nm}: {reason}")

    if args.dry_run:
        if matched:
            print("\n  [对齐样例（前 3 组）]")
            for cl, pf, pl, pc, ms in matched[:3]:
                lbl_name = pl.name if pl else "(由Grad-CAM彩色区反提)"
                print(f"    - [{cl} | {ms}] Full={pf.name} | Label={lbl_name} | CAM={pc.name}")
        print("\n[Dry-Run 结束] 确认无误后去掉 --dry_run 即可正式导出。")
        return

    if not matched:
        print("[提示] 未找到可生成组合，请检查路径或过滤条件。")
        return

    out_dir = Path(args.out_dir)
    for cl in set(r[0] for r in matched):
        (out_dir / cl).mkdir(parents=True, exist_ok=True)
        if not args.no_save_masks:
            (out_dir / "Binary_Masks" / cl).mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "triplet_binary_mask_manifest.csv"
    grid_buckets: Dict[str, List[Image.Image]] = {}

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f_csv:
        writer = csv.writer(f_csv)
        writer.writerow(["class", "mask_source", "mask_detail", "output_triplet", "output_mask", "input_ct", "yolo_label", "gradcam"])

        for i, (cls_label, p_full, p_lbl, p_cam, mask_src) in enumerate(matched, start=1):
            im_full = Image.open(p_full).convert("RGB")
            im_cam = Image.open(p_cam).convert("RGB")

            if p_lbl is not None:
                im_mask, detail = render_yolo_mask(p_lbl, im_full.width, im_full.height)
                # 若标签为空文件，自动兜底
                if detail == "YOLO_EMPTY" and not args.strict_yolo:
                    im_mask = extract_mask_from_gradcam(im_cam)
                    mask_src, detail = "CAM_CHROMA_FALLBACK", "FALLBACK_AFTER_EMPTY_TXT"
            else:
                im_mask = extract_mask_from_gradcam(im_cam)
                detail = "CHROMA_MASK"

            clean_stem = CAM_PREFIX_RE.sub("", p_cam.stem)
            mask_out_path = ""
            if not args.no_save_masks:
                mp = out_dir / "Binary_Masks" / cls_label / f"{clean_stem}_mask.png"
                im_mask.save(mp, format="PNG")
                mask_out_path = str(mp)

            triplet_img = compose_single_triplet(
                im_full_raw=im_full,
                im_mask_raw=im_mask,
                im_cam_raw=im_cam,
                cls_label=cls_label,
                stem_name=clean_stem,
                layout=args.layout,
                panel_size=args.panel_size,
                with_header=(not args.no_header),
                show_filename=args.show_filename,
            )
            out_file = out_dir / cls_label / f"{clean_stem}_triplet.png"
            triplet_img.save(out_file, format="PNG", dpi=(300, 300))

            if args.grid_cols > 1 and args.layout == "vertical":
                grid_buckets.setdefault(cls_label, []).append(triplet_img)

            writer.writerow([
                cls_label, mask_src, detail, str(out_file), mask_out_path,
                str(p_full), str(p_lbl) if p_lbl else "", str(p_cam),
            ])

            if i % 50 == 0 or i == len(matched):
                print(f"  进度: {i}/{len(matched)} 张已输出...")

    # 可选：按参考图版式输出 N 列横向拼板
    if args.grid_cols > 1 and args.layout == "vertical":
        grid_dir = out_dir / f"Grid_{args.grid_cols}Cols"
        grid_dir.mkdir(parents=True, exist_ok=True)
        for cls_label, imgs in grid_buckets.items():
            for g_idx in range(0, len(imgs), args.grid_cols):
                chunk = imgs[g_idx : g_idx + args.grid_cols]
                board = stitch_grid_columns(chunk, col_gap=26)
                board.save(grid_dir / f"{cls_label}_grid_{g_idx // args.grid_cols + 1:03d}.png", format="PNG", dpi=(300, 300))
        print(f"  多列拼板 : {grid_dir}")

    print("\n" + "=" * 64)
    print(f"[全部完成] 共输出 {len(matched)} 组三连图（300 DPI PNG）")
    print(f"  三连图目录 : {out_dir}")
    if not args.no_save_masks:
        print(f"  纯白掩膜库 : {out_dir / 'Binary_Masks'}")
    print(f"  对齐清单   : {csv_path}")
    print("=" * 64)


if __name__ == "__main__":
    main()
