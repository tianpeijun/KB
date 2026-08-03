#!/usr/bin/env python3
"""
ETL 混合方案：
  - Docling   → 文档结构解析（文字、标题层级、表格、跨页合并）
  - Claude Vision (Bedrock) → 图片语义理解（替换 Docling 的 <!-- image --> 占位符）
  - 自定义分块  → 章节前缀注入 + 跨 section overlap + base64 折叠

输出：targetdata/ 下每个 chunk 一个 .txt 文件 + _manifest.jsonl
"""

import re
import io
import json
import base64
import unicodedata
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import boto3
from PIL import Image

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions

# ── 路径配置 ──────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
SOURCE_DIR = BASE_DIR / "sourcedata"
TARGET_DIR = BASE_DIR / "targetdata"
TARGET_DIR.mkdir(exist_ok=True)

# ── 分块参数 ──────────────────────────────────────────────
CHUNK_SIZE    = 500   # 目标字符数（中文 ~500字 ≈ 1000 token）
CHUNK_OVERLAP = 80    # 相邻 chunk 重叠字符数

# ── Claude Vision 配置（Bedrock）──────────────────────────
VISION_MODEL   = "us.anthropic.claude-opus-4-8"
BEDROCK_REGION = "us-east-1"
MAX_WORKERS    = 8
VISION_PROMPT  = (
    "这是一张 IT 操作指南中的截图。请用中文简洁描述图片内容，"
    "重点说明：界面中可见的按钮、菜单项、输入框名称，以及与操作步骤相关的关键信息。"
    "不超过 150 字，直接输出描述，不要加前缀。"
)

# ── 图片存储配置（CloudFront + S3）───────────────────────
IMAGE_BUCKET     = "reolink-kb-images"
CF_DOMAIN        = open(BASE_DIR / "cf_domain.txt").read().strip()
IMAGE_URL_PREFIX = f"https://{CF_DOMAIN}"

_bedrock = boto3.client("bedrock-runtime", region_name=BEDROCK_REGION)
_s3      = boto3.client("s3", region_name=BEDROCK_REGION)


# ─────────────────────────────────────────────────────────
# Docling 初始化（全局复用，避免每次重新加载模型）
# ─────────────────────────────────────────────────────────
def _build_converter() -> DocumentConverter:
    pipeline_opts = PdfPipelineOptions()
    pipeline_opts.do_table_structure    = True   # 结构化表格提取
    pipeline_opts.generate_picture_images = True  # 保留图片供 Vision 使用
    pipeline_opts.images_scale          = 2.0    # 高分辨率，提升 Vision 描述质量
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts)}
    )

_converter: DocumentConverter | None = None

def get_converter() -> DocumentConverter:
    global _converter
    if _converter is None:
        print("  [Docling] 加载模型中（首次运行较慢，后续复用）...")
        _converter = _build_converter()
    return _converter


# ─────────────────────────────────────────────────────────
# Claude Vision（Bedrock）
# ─────────────────────────────────────────────────────────
def upload_image_to_s3(img_bytes: bytes, s3_key: str) -> str:
    """PNG bytes → S3 → 返回 CloudFront URL（路径 URL encode，浏览器可直接加载）"""
    from urllib.parse import quote
    _s3.upload_fileobj(
        io.BytesIO(img_bytes), IMAGE_BUCKET, s3_key,
        ExtraArgs={"ContentType": "image/png"}
    )
    # 只 encode 路径部分，保留 /
    encoded_key = "/".join(quote(part, safe="") for part in s3_key.split("/"))
    return f"{IMAGE_URL_PREFIX}/{encoded_key}"


def describe_image(img_bytes: bytes) -> str:
    """PNG bytes → Bedrock Claude Vision → 中文描述"""

    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 300,
        "messages": [{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": base64.b64encode(img_bytes).decode(),
                    },
                },
                {"type": "text", "text": VISION_PROMPT},
            ],
        }],
    }
    try:
        resp   = _bedrock.invoke_model(modelId=VISION_MODEL, body=json.dumps(body))
        result = json.loads(resp["body"].read())
        return result["content"][0]["text"].strip()
    except Exception as e:
        return f"[图片描述失败: {e}]"


def pil_to_png_bytes(pil_image: Image.Image) -> bytes:
    """PIL Image → PNG bytes（线程安全转换，在主线程提前执行）"""
    try:
        img = pil_image.copy().convert("RGBA")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        # fallback：直接保存原格式
        buf = io.BytesIO()
        pil_image.save(buf, format="PNG")
        return buf.getvalue()


def process_image(img_bytes: bytes, s3_key: str) -> tuple[str, str]:
    """并发任务：同时上传图片到 S3 并获取 Vision 描述，返回 (url, description)"""
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_url  = ex.submit(upload_image_to_s3, img_bytes, s3_key)
        f_desc = ex.submit(describe_image, img_bytes)
    return f_url.result(), f_desc.result()


# ─────────────────────────────────────────────────────────
# 文档解析：Docling + Claude Vision
# ─────────────────────────────────────────────────────────
def parse_document(path: Path) -> str:
    """
    1. Docling 解析文档 → Markdown（含 <!-- image --> 占位符）
    2. 并发调用 Claude Vision 描述每张图片
    3. 将描述替换占位符，返回完整 Markdown 文本
    """
    result   = get_converter().convert(str(path))
    doc      = result.document
    markdown = doc.export_to_markdown()
    pictures = doc.pictures  # 顺序与 Markdown 中 <!-- image --> 对应

    if not pictures:
        return markdown

    # 为每张图片生成唯一 S3 key
    doc_stem = path.stem
    valid_pics = [
        (i, pic) for i, pic in enumerate(pictures)
        if pic.image and pic.image.pil_image
    ]

    print(f"    [Vision+S3] {len(valid_pics)} 张图片，并发上传+描述中...")

    # 主线程提前转换 PIL → PNG bytes（PIL Image 非线程安全）
    img_bytes_map = {}
    for i, pic in valid_pics:
        try:
            img_bytes_map[i] = pil_to_png_bytes(pic.image.pil_image)
        except Exception as e:
            print(f"      图片{i+1} 转换失败，跳过: {e}")

    # 并发：同时上传 S3 + 调用 Vision
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            i: executor.submit(
                process_image,
                img_bytes_map[i],
                f"{doc_stem}/img_{i+1:03d}.png"
            )
            for i in img_bytes_map
        }

    results = {}  # i -> (url, desc)
    for i, f in futures.items():
        url, desc = f.result()
        results[i] = (url, desc)
        w, h = pictures[i].image.pil_image.width, pictures[i].image.pil_image.height
        print(f"      图片{i+1} ({w}x{h}): {desc[:40]}...")

    # 替换 <!-- image --> 占位符 → Markdown 图片格式 ![desc](url)
    img_idx = 0
    output_lines = []
    for line in markdown.splitlines():
        if line.strip() == "<!-- image -->":
            if img_idx in results:
                url, desc = results[img_idx]
                # Markdown 格式：前端可直接渲染为 <img>
                output_lines.append(f"\n![{desc}]({url})\n")
            img_idx += 1
        else:
            output_lines.append(line)

    return "\n".join(output_lines)


# ─────────────────────────────────────────────────────────
# 文本清洗
# ─────────────────────────────────────────────────────────
_B64_LINE = re.compile(r"^[A-Za-z0-9+/=]{30,}$")


def _collapse_base64_blocks(text: str) -> str:
    """将连续 base64 行（含 vmess:// 等协议前缀）折叠为占位符"""
    lines  = text.splitlines()
    result = []
    buf    = []
    proto  = ""

    def flush_buf():
        if buf:
            label = f"[配置数据: {proto}://...]" if proto else "[base64配置数据]"
            result.append(label)
            buf.clear()

    for line in lines:
        stripped    = line.strip()
        proto_match = re.match(r"^(vmess|vless|trojan|ss|ssr)://", stripped)
        if proto_match:
            flush_buf()
            proto = proto_match.group(1)
            buf.append(stripped)
        elif buf and _B64_LINE.match(stripped):
            buf.append(stripped)
        else:
            flush_buf()
            proto = ""
            if _B64_LINE.match(stripped) and len(stripped) > 60:
                result.append("[base64配置数据]")
            else:
                result.append(line)

    flush_buf()
    return "\n".join(result)


def clean_text(text: str) -> str:
    """Unicode 规范化 + 折叠 base64 块 + 去除排版噪音"""
    text = unicodedata.normalize("NFKC", text)
    text = _collapse_base64_blocks(text)
    # 保留我们注入的 Markdown 图片（![desc](url)），只清理 Docling 自身产生的空链接
    text = re.sub(r"!\[[^\]]*\]\(\s*\)", "", text)
    # 去除页眉页脚孤立数字行
    text = re.sub(r"(?m)^\s*\d{1,3}\s*$", "", text)
    # 合并多余空行
    text = re.sub(r"\n{3,}", "\n\n", text)
    # 清理行内多余空格
    text = re.sub(r"[ \t]+", " ", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    return text.strip()


# ─────────────────────────────────────────────────────────
# 语义分块
# ─────────────────────────────────────────────────────────
# 章节分割点：Docling 输出真正标题用 ## / ###，不再匹配数字列表项（避免误分割步骤列表）
HEADING_PATTERN = re.compile(
    r"(?=\n(?:"
    r"#{1,3}\s+\S"                          # Markdown ## / ### 标题（Docling SectionHeader）
    r"|第[一二三四五六七八九十]+[章节步]"    # 第一章 / 第二步
    r"))"
)


def split_by_headings(text: str) -> list:
    parts = HEADING_PATTERN.split(text)
    return [p.strip() for p in parts if p.strip()]


def get_section_heading(section: str) -> str:
    for line in section.strip().split("\n"):
        line = line.strip().lstrip("#").strip()
        if line and not line.startswith("[配置数据") and not line.startswith("[base64"):
            return line[:60]
    return ""


def merge_small_chunks(chunks: list, min_size: int = 150) -> list:
    merged = []
    buf    = ""
    for chunk in chunks:
        if len(buf) + len(chunk) <= CHUNK_SIZE:
            buf = (buf + "\n" + chunk).strip() if buf else chunk
        else:
            if buf:
                merged.append(buf)
            buf = chunk
    if buf:
        merged.append(buf)
    result = []
    for chunk in merged:
        if result and len(chunk) < min_size:
            result[-1] = result[-1] + "\n" + chunk
        else:
            result.append(chunk)
    return result


def add_cross_chunk_overlap(chunks: list, overlap: int = CHUNK_OVERLAP) -> list:
    if len(chunks) <= 1:
        return chunks
    result = [chunks[0]]
    for i in range(1, len(chunks)):
        prev_lines = chunks[i - 1].split("\n")
        content_lines = [l for l in prev_lines if not l.startswith("[章节:")]
        tail_text = "\n".join(content_lines).strip()
        tail = tail_text[-overlap:] if len(tail_text) > overlap else tail_text
        if tail.strip():
            result.append(tail.strip() + "\n" + chunks[i])
        else:
            result.append(chunks[i])
    return result


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list:
    sections = split_by_headings(text)
    chunks   = []

    for section in sections:
        heading        = get_section_heading(section)
        prefix         = f"[章节: {heading}]\n" if heading else ""
        effective_size = chunk_size - len(prefix)

        if len(section) <= effective_size:
            chunks.append((prefix + section).strip())
        else:
            sentences = re.split(r"(?<=[。！？\n])", section)
            sentences = [s for s in sentences if s.strip()]
            buf = ""
            for sent in sentences:
                if len(buf) + len(sent) <= effective_size:
                    buf += sent
                else:
                    if buf:
                        chunks.append((prefix + buf).strip())
                    overlap_prefix = buf[-overlap:] if len(buf) > overlap else ""
                    if len(sent) > effective_size:
                        chunks.append((prefix + overlap_prefix + sent).strip())
                        buf = ""
                    else:
                        buf = overlap_prefix + sent
            if buf.strip():
                chunks.append((prefix + buf).strip())

    chunks = [c for c in chunks if len(c) > 20]
    chunks = merge_small_chunks(chunks, min_size=150)
    return add_cross_chunk_overlap(chunks, overlap)


# ─────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────
def process_file(path: Path) -> list:
    suffix = path.suffix.lower()
    print(f"  处理: {path.name}")

    if suffix not in (".pdf", ".docx", ".doc"):
        print(f"    跳过不支持的格式: {suffix}")
        return []

    raw     = parse_document(path)
    cleaned = clean_text(raw)
    chunks  = chunk_text(cleaned)

    results = []
    for i, chunk in enumerate(chunks):
        results.append({
            "source_file":  path.name,
            "chunk_index":  i,
            "total_chunks": len(chunks),
            "char_count":   len(chunk),
            "content":      chunk,
        })

    print(f"    -> {len(chunks)} 个 chunk，总字符数: {len(cleaned)}")
    return results


def save_chunks(chunks: list, stem: str):
    for c in chunks:
        idx, total = c["chunk_index"], c["total_chunks"]
        out_path   = TARGET_DIR / f"{stem}_chunk_{idx+1:03d}of{total:03d}.txt"
        header = (
            f"[来源文件: {c['source_file']} | "
            f"分块: {idx+1}/{total} | 字符数: {c['char_count']}]\n"
            + "-" * 60 + "\n"
        )
        out_path.write_text(header + c["content"], encoding="utf-8")


def main():
    source_files = sorted(
        f for f in SOURCE_DIR.iterdir()
        if f.suffix.lower() in (".pdf", ".docx", ".doc")
    )
    if not source_files:
        print("sourcedata/ 目录下没有找到 PDF 或 DOCX 文件")
        return

    print(f"找到 {len(source_files)} 个文件，开始 ETL（混合方案）...\n")

    all_chunks = []
    for path in source_files:
        chunks = process_file(path)
        if chunks:
            save_chunks(chunks, path.stem)
            all_chunks.extend(chunks)
        print()

    manifest_path = TARGET_DIR / "_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"ETL 完成")
    print(f"  总 chunk 数: {len(all_chunks)}")
    print(f"  输出目录:    {TARGET_DIR}")
    print(f"  汇总清单:    {manifest_path.name}")


if __name__ == "__main__":
    main()
