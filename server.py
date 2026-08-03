#!/usr/bin/env python3
"""
Reolink IT 知识库助手 - 本地服务
启动: python server.py
访问: http://localhost:8000
"""

import json
import os
import re
import boto3
from pathlib import Path
from urllib.parse import quote
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

# ── 配置 ──────────────────────────────────────────────────
REGION = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
# Bedrock Knowledge Base ID: provided via env var (printed by deploy_kb.py)
KB_ID  = os.environ.get("KB_ID", "")
# Resolve account ID at startup so nothing account-specific is hardcoded
_ACCOUNT_ID = boto3.client("sts", region_name=REGION).get_caller_identity()["Account"]
MODEL_ARN = os.environ.get(
    "MODEL_ARN",
    f"arn:aws:bedrock:{REGION}:{_ACCOUNT_ID}:inference-profile/us.anthropic.claude-haiku-4-5-20251001-v1:0",
)
TOP_K          = 3     # 3 条结果够用，减少检索量和 context 长度
MAX_CHUNK_CHARS = 600  # 每条 chunk 最多送给 Claude 的字符数

# 意图分类：判断是否 IT 相关（Haiku 做轻量分类，不走 KB）
CLASSIFIER_PROMPT = """判断用户输入是否属于 IT 运维工作问题（电脑、网络、VPN、打印机、远程桌面、服务器、软件安装、系统配置等）。
只回复一个单词：IT 或 OTHER。不要解释。"""

# 固定拒答文案（不让 Claude 自由发挥，避免措辞不一致）
REFUSAL_MSG = "抱歉，我只能回答 IT 运维相关的问题。如有其他需求，请联系 IT 运维人员。"

SYSTEM_PROMPT = """你是 Reolink 公司内部 IT 运维知识库助手。

【回答要求】
1. 只根据提供的参考资料回答，不得自行编造
2. 用清晰的步骤说明操作流程
3. 参考资料中的图片以 ![描述](IMG_n) 形式出现（IMG_n 是占位符），请在对应步骤旁原样保留，
   占位符必须一字不差地照抄（如 IMG_1、IMG_2），不要改写或自行构造 URL
4. 用中文回答，语气专业友好
5. 若参考资料中没有相关信息，如实告知并建议联系 IT 运维人员"""
# ──────────────────────────────────────────────────────────

from contextlib import asynccontextmanager
import asyncio, concurrent.futures

kb_rt   = boto3.client("bedrock-agent-runtime", region_name=REGION)
bedrock = boto3.client("bedrock-runtime", region_name=REGION)


@asynccontextmanager
async def lifespan(app):
    """服务启动时预热 AOSS，避免第一次查询冷启动延迟"""
    def _warmup():
        try:
            kb_rt.retrieve(
                knowledgeBaseId=KB_ID,
                retrievalQuery={"text": "warmup"},
                retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": 1}}
            )
            print("  [预热] AOSS 集群已唤醒")
        except Exception:
            pass
    loop = asyncio.get_event_loop()
    loop.run_in_executor(concurrent.futures.ThreadPoolExecutor(), _warmup)
    yield


app = FastAPI(lifespan=lifespan)


class Query(BaseModel):
    question: str


def parse_source(uri: str, content: str) -> dict:
    """从 S3 URI 解析文档名和分块信息"""
    filename = uri.split("/")[-1]
    if "_chunk_" in filename:
        stem, rest = filename.split("_chunk_", 1)
        parts = rest.replace(".txt", "").split("of")
        chunk_info = f"第 {parts[0]}/{parts[1]} 段" if len(parts) == 2 else ""
        doc_name = stem
    else:
        doc_name = filename.replace(".txt", "")
        chunk_info = ""

    # 清理 snippet：去掉文件头、章节标记、图片标记
    snippet = content
    snippet = "\n".join(
        l for l in snippet.splitlines()
        if not l.startswith("[来源文件:") and not l.startswith("[章节:") and not l.startswith("--")
    )
    snippet = re.sub(r"!\[.*?\]\(.*?\)", "[截图]", snippet)
    snippet = re.sub(r"\[图片说明:.*?\]", "[截图]", snippet)
    # Strip broken image-URL fragments left by ETL chunk splitting
    snippet = IMG_FRAGMENT_RE.sub("", snippet)
    snippet = snippet.strip()[:150]

    return {"doc": doc_name, "chunk": chunk_info, "text": snippet}


# Match markdown images whose URL may contain spaces/parens/Chinese chars.
# Anchor on the file extension so parens inside the path don't break the match.
IMG_MD_RE = re.compile(
    r"!\[(.*?)\]\((https?://[^\n]*?\.(?:png|jpg|jpeg|gif|webp))\)",
    re.IGNORECASE
)

# ETL chunking sometimes splits a long image URL across two chunks
# (e.g. "...dxxxxxxxxxxxxx.clou" | "dfront.net/.../img_001.png)").
# Fragments may lack the full domain and contain spaces, so precise URL
# matching is unreliable — drop the whole line instead. Real images are
# already converted to ![desc](IMG_n) placeholders and won't match.
IMG_FRAGMENT_RE = re.compile(
    r"^.*(?:cloudfront\.net|img_\d+\.(?:png|jpe?g|gif|webp)).*$",
    re.IGNORECASE | re.MULTILINE
)

# Incomplete image markdown left dangling at a truncation boundary
IMG_TRUNCATED_TAIL_RE = re.compile(r"!\[[^\]]*(?:\]\([^)]*)?$")


def clean_context_chunk(text: str, max_chars: int) -> str:
    """Strip unmatched image-URL fragments, then truncate and drop any
    image markdown cut in half by the truncation."""
    text = IMG_FRAGMENT_RE.sub("", text)
    text = text[:max_chars]
    return IMG_TRUNCATED_TAIL_RE.sub("", text)


def replace_imgs_with_placeholders(text: str, img_map: dict) -> str:
    """Swap image URLs for short IMG_n tokens before sending context to the LLM.

    LLMs mangle long URLs when reproducing them (truncated domains, double
    encoding). Short tokens are copied reliably; the frontend swaps the real
    (properly percent-encoded) URL back in before rendering.
    """
    from urllib.parse import unquote

    def _sub(m):
        desc, url = m.group(1), m.group(2)
        scheme, _, rest = url.partition("://")
        host, _, path = rest.partition("/")
        # unquote first so already-encoded segments aren't double-encoded
        encoded = "/".join(quote(unquote(p), safe="") for p in path.split("/"))
        token = f"IMG_{len(img_map) + 1}"
        img_map[token] = f"{scheme}://{host}/{encoded}"
        return f"![{desc}]({token})"

    return IMG_MD_RE.sub(_sub, text)


@app.post("/api/ask")
async def ask(query: Query):
    if not query.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")

    async def event_stream():
        try:
            # ── Step 0: 意图分类（非 IT 问题直接拒答，不走 KB）──
            cls_resp = bedrock.invoke_model(
                modelId=MODEL_ARN,
                body=json.dumps({
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 5,
                    "system": CLASSIFIER_PROMPT,
                    "messages": [{"role": "user", "content": query.question}]
                })
            )
            intent = json.loads(cls_resp["body"].read())["content"][0]["text"].strip().upper()

            if "IT" not in intent:
                # 非 IT 问题：直接推固定拒答，不发 sources，不走 retrieve
                yield f"data: {json.dumps({'type': 'text', 'data': REFUSAL_MSG}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
                return
            # ── Step 1: retrieve ──────────────────────────────
            ret = kb_rt.retrieve(
                knowledgeBaseId=KB_ID,
                retrievalQuery={"text": query.question},
                retrievalConfiguration={
                    "vectorSearchConfiguration": {"numberOfResults": TOP_K}
                }
            )
            results = ret.get("retrievalResults", [])

            context_parts, sources, seen = [], [], set()
            for r in results:
                content = r.get("content", {}).get("text", "")
                uri     = r.get("location", {}).get("s3Location", {}).get("uri", "")
                if content:
                    context_parts.append(content)
                if uri:
                    src = parse_source(uri, content)
                    if src["doc"] not in seen:
                        seen.add(src["doc"])
                        sources.append(src)

            # 先推送来源（前端立即显示）
            yield f"data: {json.dumps({'type': 'sources', 'data': sources}, ensure_ascii=False)}\n\n"

            # Replace image URLs with IMG_n tokens BEFORE truncation,
            # so long URLs are never cut mid-way and the LLM can't mangle them
            img_map = {}
            context_parts = [replace_imgs_with_placeholders(c, img_map) for c in context_parts]

            # 推送图片映射表（前端渲染时把 IMG_n 换回真实 URL）
            yield f"data: {json.dumps({'type': 'images', 'data': img_map}, ensure_ascii=False)}\n\n"

            # 每条 chunk：清理残缺图片 URL 碎片 + 截断（避免超长 context 拖慢 Claude）
            context = "\n\n---\n\n".join(
                clean_context_chunk(c, MAX_CHUNK_CHARS) for c in context_parts
            )

            # ── Step 2: 流式生成 ──────────────────────────────
            messages = [{
                "role": "user",
                "content": f"以下是知识库中检索到的相关内容：\n\n<search_results>\n{context}\n</search_results>\n\n请根据以上内容回答：{query.question}"
            }]

            stream = bedrock.invoke_model_with_response_stream(
                modelId=MODEL_ARN,
                body=json.dumps({
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 2048,
                    "system": SYSTEM_PROMPT,
                    "messages": messages
                })
            )

            for event in stream["body"]:
                chunk = event.get("chunk")
                if not chunk:
                    continue
                data = json.loads(chunk["bytes"])
                if data.get("type") == "content_block_delta":
                    text = data.get("delta", {}).get("text", "")
                    if text:
                        yield f"data: {json.dumps({'type': 'text', 'data': text}, ensure_ascii=False)}\n\n"

            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'data': str(e)})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = Path(__file__).parent / "index.html"
    return html_path.read_text(encoding="utf-8")


if __name__ == "__main__":
    import uvicorn
    print("启动 Reolink IT 知识库助手...")
    print("访问地址: http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)
