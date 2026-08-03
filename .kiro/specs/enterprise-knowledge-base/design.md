# 设计文档：企业内部知识库系统（Enterprise Knowledge Base）

## Overview

本系统是一个基于 AWS 托管服务构建的企业内部 IT 运维知识库助手，采用 RAG（Retrieval-Augmented Generation，检索增强生成）架构。系统将企业内部的 IT 运维文档（PDF/DOCX，如 VPN 配置指南、打印机安装手册、远程桌面教程等中文文档）经过 ETL 处理后导入 Amazon Bedrock Knowledge Base（向量库为 OpenSearch Serverless），并通过一个 FastAPI 后端服务对外提供流式问答能力，前端为单页 HTML 聊天界面。

系统的核心价值链路为：**文档 → ETL（解析/图片理解/切分）→ 向量化入库 → 语义检索 → LLM 生成回答（附引用来源与截图）**。

整个系统由以下四大部分组成：

| 部分 | 对应文件 | 说明 |
|------|---------|------|
| ETL 数据管道 | `etl.py` | Docling 文档解析 + Claude Vision 图片理解 + 自定义语义分块 |
| 知识库部署 | `deploy_kb.py` | 创建 OpenSearch Serverless、Bedrock Knowledge Base、数据源同步 |
| 应用服务 | `server.py` + `index.html` | FastAPI 后端（意图分类 + 检索 + 流式生成）与聊天前端 |
| 云端基础设施 | `cloudformation.yaml` + `deploy_cloud.py` | S3 + CloudFront + EC2 一键部署 |

**技术栈**：Python 3 / FastAPI / boto3 / Docling / Amazon Bedrock（Claude Haiku 4.5 生成、Claude Opus 视觉、Cohere Embed Multilingual v3 向量化）/ OpenSearch Serverless / S3 / CloudFront / EC2 / CloudFormation。

---

## Architecture

### 架构图（High-Level Design）

```mermaid
graph TB
    subgraph 离线数据管道["离线数据管道（本地执行）"]
        SRC["sourcedata/<br/>PDF / DOCX 原始文档"]
        ETL["etl.py<br/>Docling 解析 + Vision 图片理解 + 语义分块"]
        TGT["targetdata/<br/>chunk .txt + _manifest.jsonl"]
        SRC --> ETL --> TGT
    end

    subgraph AWS存储["AWS 存储层"]
        S3DATA["S3: reolink-kb-sourcedata<br/>knowledgebase/ 前缀存放 chunk<br/>app/ 前缀存放 server.py"]
        S3IMG["S3: reolink-kb-images<br/>文档截图 PNG"]
        S3FE["S3: 前端 Bucket<br/>index.html（OAC 私有访问）"]
    end

    subgraph 知识库层["Bedrock 知识库层"]
        KB["Bedrock Knowledge Base<br/>reolink-it-knowledgebase"]
        EMB["Embedding 模型<br/>cohere.embed-multilingual-v3"]
        AOSS["OpenSearch Serverless<br/>Collection: reolink-kb<br/>Index: reolink-kb-index (HNSW/faiss)"]
        KB --> EMB
        KB --> AOSS
    end

    subgraph 应用层["应用层（EC2, us-east-1）"]
        API["server.py (FastAPI + uvicorn :8000)<br/>意图分类 → retrieve → 流式生成"]
        LLM["Bedrock Runtime<br/>Claude Haiku 4.5 (inference profile)"]
        API --> LLM
        API -->|"bedrock:Retrieve"| KB
    end

    subgraph 接入层["接入层"]
        CF["CloudFront Distribution<br/>默认行为 → S3 前端<br/>/api/* → EC2:8000（禁用缓存，SSE）"]
        USER["用户浏览器"]
        USER -->|HTTPS| CF
        CF -->|"OAC (SigV4)"| S3FE
        CF -->|"http :8000<br/>仅 CloudFront Prefix List 放行"| API
    end

    TGT -->|"上传 chunk"| S3DATA
    ETL -->|"上传截图 PNG"| S3IMG
    S3DATA -->|"Ingestion Job 同步"| KB
    S3IMG -.->|"CloudFront 图片域名<br/>（记录于 cf_domain.txt）"| USER
```

> 注：文档截图使用独立的 CloudFront 分发（域名记录于 `cf_domain.txt`），与应用主分发（`cloudformation.yaml` 创建）是两套分发。

### 端到端数据流

**离线入库流（运维人员执行）**：

1. 将 PDF/DOCX 放入 `sourcedata/`
2. 运行 `python3 etl.py` → 生成 `targetdata/*.txt` 与 `_manifest.jsonl`，截图上传到 `reolink-kb-images` 桶
3. 将 chunk 上传至 `s3://reolink-kb-sourcedata/knowledgebase/`（`deploy_kb.py` Step 1 会自动补传本地新增文件）
4. 运行 `python3 deploy_kb.py` → 创建/确认知识库并触发 Ingestion Job，Bedrock 使用 Cohere 多语言模型向量化后写入 AOSS

**在线问答流（最终用户）**：

1. 用户在前端输入问题 → `POST /api/ask`（经 CloudFront `/api/*` 路由到 EC2）
2. 后端调用 Haiku 做意图分类：非 IT 问题直接返回固定拒答文案（不检索、不发来源）
3. IT 问题：调用 `bedrock-agent-runtime.retrieve` 检索 Top-3 chunk
4. 推送 `sources` 事件（文档名/分块/摘要）→ 图片 URL 替换为 `IMG_n` 占位符并推送 `images` 映射表 → chunk 截断清理后拼接为 context
5. 调用 `invoke_model_with_response_stream` 流式生成，逐 token 推送 `text` 事件，最后推送 `done`
6. 前端流式显示文本；完成后用 marked.js 渲染 Markdown，将 `IMG_n` 还原为真实 CloudFront URL，非拒答时展示参考来源

### 时序图

#### 在线问答（RAG）时序

```mermaid
sequenceDiagram
    participant U as 浏览器 (index.html)
    participant CF as CloudFront
    participant S as server.py (EC2:8000)
    participant BR as Bedrock Runtime<br/>(Claude Haiku)
    participant KB as Bedrock KB Runtime<br/>(retrieve)

    U->>CF: POST /api/ask {question}
    CF->>S: 转发（CachingDisabled, AllViewer）
    S->>BR: invoke_model（意图分类, max_tokens=5）
    BR-->>S: "IT" 或 "OTHER"

    alt 非 IT 问题
        S-->>U: SSE: text(固定拒答文案) + done
    else IT 问题
        S->>KB: retrieve(KB_ID, question, top_k=3)
        KB-->>S: retrievalResults（chunk 文本 + S3 URI）
        S-->>U: SSE: sources（去重后的来源列表）
        Note over S: 图片 URL → IMG_n 占位符<br/>chunk 清理 + 截断至 600 字符
        S-->>U: SSE: images（IMG_n → 真实 URL 映射）
        S->>BR: invoke_model_with_response_stream<br/>(system + context + question)
        loop 逐 token
            BR-->>S: content_block_delta
            S-->>U: SSE: text(delta)
        end
        S-->>U: SSE: done
        Note over U: marked.js 渲染 Markdown<br/>IMG_n 还原为真实 URL<br/>非拒答则显示来源
    end
```

#### ETL 处理时序

```mermaid
sequenceDiagram
    participant M as etl.py main()
    participant D as Docling Converter
    participant V as Claude Vision<br/>(Bedrock, Opus)
    participant S3 as S3 (reolink-kb-images)
    participant FS as targetdata/

    M->>D: convert(PDF/DOCX)
    D-->>M: Markdown（含 <!-- image --> 占位符）+ 图片对象
    Note over M: PIL → PNG bytes（主线程转换，线程安全）
    par 每张图片并发（最多 8 线程）
        M->>S3: upload PNG → CloudFront URL
        M->>V: invoke_model（图片 + 中文描述 Prompt）
        V-->>M: ≤150 字中文描述
    end
    Note over M: 占位符替换为 ![描述](URL)
    M->>M: clean_text()（NFKC / base64 折叠 / 去噪）
    M->>M: chunk_text()（章节切分 + 句子填充 + 合并 + overlap）
    M->>FS: 写入 {stem}_chunk_NNNofMMM.txt + _manifest.jsonl
```

---

## Components and Interfaces

### 组件职责总览

| 组件 | 职责 |
|------|------|
| `etl.py` | 离线 ETL：Docling 解析 PDF/DOCX 为 Markdown；提取文档内嵌截图，上传至 S3 图片桶并调用 Claude Vision 生成中文描述；文本清洗（Unicode 规范化、base64 折叠、噪音去除）；按章节语义分块并注入章节前缀与跨块 overlap；输出 chunk 文本文件与 manifest 清单 |
| `deploy_kb.py` | 知识库基础设施部署：幂等地创建 IAM Role、AOSS 安全策略/Collection/向量索引、Bedrock Knowledge Base、S3 数据源，并触发 Ingestion Job 完成向量化入库 |
| `server.py` | 在线问答服务：接收用户问题 → Haiku 轻量意图分类（非 IT 问题直接拒答）→ Bedrock KB 语义检索 Top-3 → 图片 URL 替换为短占位符 → Claude 流式生成 → SSE 推送（sources / images / text / done / error 五类事件） |
| `index.html` | 单页聊天前端：SSE 流式渲染、Markdown 渲染（marked.js）、图片占位符还原与灯箱放大、参考来源展示、拒答检测 |
| `cloudformation.yaml` | IaC：前端 S3 Bucket（OAC 私有）、EC2 实例（UserData 自举安装并注册 systemd 服务）、EIP、安全组（仅放行 CloudFront Prefix List）、IAM 角色（Bedrock 调用 + KB 检索 + S3 读取 + SSM）、CloudFront 分发（双 Origin 路由） |
| `deploy_cloud.py` | 应用部署编排：上传 `server.py`/`index.html` 到 S3；创建/更新 CloudFormation 栈；`--update` 模式通过 SSM Run Command 热更新 EC2 上的代码并重启服务 |

### ETL 数据管道（etl.py，Low-Level Design）

#### 关键常量

```python
CHUNK_SIZE    = 500   # target chars per chunk (~1000 tokens for Chinese)
CHUNK_OVERLAP = 80    # overlap chars between adjacent chunks
VISION_MODEL  = "us.anthropic.claude-opus-4-8"   # Bedrock vision model
MAX_WORKERS   = 8     # concurrent image upload + description
IMAGE_BUCKET  = "reolink-kb-images"
```

#### 核心函数签名

```python
def parse_document(path: Path) -> str
    # Docling convert -> Markdown; concurrently upload images to S3 and
    # get Claude Vision descriptions; replace <!-- image --> placeholders
    # with ![desc](cloudfront_url)

def upload_image_to_s3(img_bytes: bytes, s3_key: str) -> str
    # Upload PNG to S3; return CloudFront URL with percent-encoded path

def describe_image(img_bytes: bytes) -> str
    # Bedrock Claude Vision -> Chinese description (<=150 chars);
    # returns "[图片描述失败: ...]" on error (never raises)

def process_image(img_bytes: bytes, s3_key: str) -> tuple[str, str]
    # Run upload + describe concurrently; return (url, description)

def clean_text(text: str) -> str
    # NFKC normalize; collapse base64/proxy-config blocks into
    # "[配置数据: vmess://...]" placeholders; strip page numbers,
    # extra blank lines and inline whitespace

def chunk_text(text: str, chunk_size=500, overlap=80) -> list[str]
    # Heading-based semantic chunking, see algorithm below

def process_file(path: Path) -> list[dict]
    # parse -> clean -> chunk -> build chunk dict records

def save_chunks(chunks: list[dict], stem: str) -> None
    # Write each chunk as {stem}_chunk_NNNofMMM.txt with metadata header
```

#### 分块算法（chunk_text）

章节分割正则同时匹配 Markdown 标题（`#`/`##`/`###`，来自 Docling SectionHeader）与中文章节标记（`第X章/节/步`），刻意不匹配数字列表项以避免误切操作步骤。

```python
ALGORITHM chunk_text(text, chunk_size=500, overlap=80):
    sections <- split text at heading boundaries          # split_by_headings
    chunks <- []
    FOR section IN sections:
        heading <- first non-placeholder line (<=60 chars) # get_section_heading
        prefix  <- "[章节: {heading}]\n" IF heading ELSE ""
        effective_size <- chunk_size - len(prefix)

        IF len(section) <= effective_size:
            chunks.append(prefix + section)                # section fits in one chunk
        ELSE:
            sentences <- split section at 。！？\n boundaries
            buf <- ""
            FOR sent IN sentences:                          # greedy sentence packing
                IF len(buf) + len(sent) <= effective_size:
                    buf += sent
                ELSE:
                    flush buf as chunk (with prefix)
                    carry last `overlap` chars of buf into next buf   # intra-section overlap
            flush remaining buf

    chunks <- drop chunks shorter than 20 chars
    chunks <- merge_small_chunks(chunks, min_size=150)      # merge fragments into neighbors
    chunks <- add_cross_chunk_overlap(chunks, overlap)      # prepend prev-chunk tail (skip 章节 prefix lines)
    RETURN chunks
```

**设计要点**：

- **章节前缀注入**：每个 chunk 开头带 `[章节: xxx]`，即使 chunk 被单独检索出来也保留章节语境
- **两级 overlap**：章节内句子级 overlap（缓冲区尾部 80 字符），加上跨 chunk overlap（前一 chunk 正文尾部 80 字符，剔除章节前缀行），减少语义断裂
- **base64 折叠**：VPN 文档中的 `vmess://` 等代理配置长串会污染向量语义，折叠为 `[配置数据: vmess://...]` 占位符
- **图片语义化**：截图不丢弃，转换为"中文描述 + 可访问 URL"，描述文字参与向量化，URL 供前端回显

### 在线问答服务（server.py，Low-Level Design）

#### 关键配置

```python
REGION    = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
KB_ID     = os.environ.get("KB_ID", "")       # Bedrock Knowledge Base ID (env-injected)
MODEL_ARN = "arn:aws:bedrock:{REGION}:{ACCOUNT_ID}:inference-profile/us.anthropic.claude-haiku-4-5-..."  # account ID resolved via STS
TOP_K           = 3     # retrieval results count
MAX_CHUNK_CHARS = 600   # per-chunk char budget sent to Claude
```

同一个 Haiku 模型承担两个角色：**意图分类器**（`CLASSIFIER_PROMPT`，只输出 `IT`/`OTHER`，max_tokens=5）与**回答生成器**（`SYSTEM_PROMPT`，约束"仅依据参考资料、保留 IMG_n 占位符、中文回答"）。

#### 请求处理流水线（/api/ask）

```python
ALGORITHM ask(query):
    IF query.question is blank: RAISE HTTP 400

    # -- Step 0: intent classification (cheap, no KB access) --
    intent <- haiku(CLASSIFIER_PROMPT, question, max_tokens=5)
    IF "IT" NOT IN intent:
        SSE emit text(REFUSAL_MSG); emit done; RETURN     # fixed refusal, no sources

    # -- Step 1: retrieve --
    results <- kb.retrieve(KB_ID, question, numberOfResults=3)
    sources <- dedupe-by-doc [parse_source(uri, content) for r in results]
    SSE emit sources

    # -- Step 1.5: image placeholder substitution --
    img_map <- {}
    context_parts <- [replace_imgs_with_placeholders(c, img_map) for c in chunks]
    SSE emit images(img_map)
    context <- join [clean_context_chunk(c, 600) for c in context_parts] with "\n\n---\n\n"

    # -- Step 2: streaming generation --
    stream <- haiku.invoke_model_with_response_stream(SYSTEM_PROMPT, context + question)
    FOR delta IN stream: SSE emit text(delta)
    SSE emit done

    ON any exception: SSE emit error(str(e))
```

#### 图片占位符机制（核心设计决策）

**问题**：LLM 复述长 URL 时经常出错（域名截断、二次编码），且 chunk 截断可能把 URL 切成两半。

**方案**：三个正则协同处理：

```python
IMG_MD_RE           # match ![desc](https://...png|jpg|...) — anchor on file extension
                    # so parens/spaces/Chinese chars inside path don't break matching
IMG_FRAGMENT_RE     # drop entire lines containing cloudfront.net / img_NNN.ext
                    # fragments (URL split across chunks by ETL is unrecoverable)
IMG_TRUNCATED_TAIL_RE  # drop image markdown cut in half at truncation boundary
```

处理顺序保证正确性：**先**将完整图片 URL 替换为 `IMG_n` 短 token（`replace_imgs_with_placeholders`，同时构建 `img_map`，URL 做 unquote→quote 规范化编码），**再**做 600 字符截断（`clean_context_chunk`），因此完整 URL 永远不会被截断；残缺 URL 碎片整行丢弃。LLM 只需照抄 `IMG_1` 这类短 token，前端渲染前用 `img_map` 换回真实 URL。

#### 来源解析（parse_source）

```python
def parse_source(uri: str, content: str) -> dict:
    # Split S3 URI filename on "_chunk_" -> doc name + "第 x/y 段"
    # Build snippet: drop metadata header / 章节 prefix / separators,
    # replace image markdown with "[截图]", strip URL fragments, cap 150 chars
    return {"doc": doc_name, "chunk": chunk_info, "text": snippet}
```

#### AOSS 预热

FastAPI `lifespan` 钩子在服务启动时用线程池异步发起一次 `retrieve("warmup")`，唤醒 OpenSearch Serverless，消除首个真实查询的冷启动延迟。失败静默忽略，不阻塞启动。

#### API 接口定义

| 方法 | 路径 | 请求 | 响应 | 说明 |
|------|------|------|------|------|
| `POST` | `/api/ask` | `{"question": "string"}` | `text/event-stream`（SSE 事件见 Data Models 一节） | 核心问答接口；空问题返回 400 |
| `GET` | `/` | — | `text/html` | 本地开发时直接返回 index.html（云端由 CloudFront + S3 提供前端，此路由仅本地使用） |

### 前端交互设计（index.html）

单文件实现（HTML + CSS + 原生 JS），仅一个外部依赖：`marked.js`（CDN，Markdown 渲染）。

**核心交互逻辑**：

1. **发送**：Enter 发送 / Shift+Enter 换行；预置问题 chips 点击即发；请求期间禁用输入
2. **流式渲染**：`fetch` 读取 SSE 流，按行解析 `data:` 事件；`text` 阶段以纯文本 + 闪烁光标显示（HTML 转义，每个 chunk 通过 `requestAnimationFrame` 让出主线程保证刷新）；`done` 后用 `marked.parse` 渲染完整 Markdown
3. **图片处理**：`resolveImgPlaceholders` 将 `(IMG_n)` 换回 `img_map` 中的真实 URL；`applyImgStyles` 移除 src 非 http(s) 的图片（兜底 LLM 编造的占位符）；点击图片打开灯箱放大（Esc 关闭）
4. **来源展示**：`sources` 事件先缓存不渲染，等生成完成后由 `isRefusal()` 判断是否为拒答（匹配固定拒答文案关键词），非拒答才渲染"📄 参考来源"区块（按文档名去重，snippet 中图片标记替换为 `[截图]`）
5. **错误处理**：HTTP 非 200 / 网络异常 / `error` 事件均显示红色错误提示

---

## Data Models

### Chunk 文本文件（targetdata/*.txt）

每个 chunk 是一个独立的 `.txt` 文件，命名规则为 `{文档名}_chunk_{序号:03d}of{总数:03d}.txt`，内容格式：

```
[来源文件: C205打印机安装指南v3.pdf | 分块: 3/15 | 字符数: 486]
------------------------------------------------------------
[章节: 二、驱动安装步骤]
（前一 chunk 末尾 80 字符 overlap）正文内容……
![登录界面截图，包含用户名输入框和确认按钮](https://<图片CloudFront域名>/.../img_003.png)
……
```

- 首行为元数据头（来源文件、分块序号、字符数），后续被 `server.py` 的 snippet 清洗逻辑过滤
- `[章节: xxx]` 为分块时注入的章节前缀，提升检索时的上下文语义
- 图片以标准 Markdown 语法内嵌，URL 指向图片 CloudFront 分发

### Manifest 清单（targetdata/_manifest.jsonl）

每行一个 JSON 对象，描述一个 chunk：

```json
{
  "source_file": "C205打印机安装指南v3.pdf",
  "chunk_index": 2,
  "total_chunks": 15,
  "char_count": 486,
  "content": "……chunk 全文……"
}
```

### AOSS 向量索引 Schema（reolink-kb-index）

| 字段 | 类型 | 说明 |
|------|------|------|
| `bedrock-knowledge-base-default-vector` | `knn_vector` (dim=1024) | Cohere Embed Multilingual v3 向量；HNSW 算法、faiss 引擎、L2 距离、`ef_construction=512`、`m=16`、`ef_search=512` |
| `AMAZON_BEDROCK_TEXT_CHUNK` | `text` | chunk 原文（Bedrock KB 固定字段名） |
| `AMAZON_BEDROCK_METADATA` | `text` (`index: false`) | Bedrock 元数据（含 S3 URI），不参与检索 |

由于 ETL 已完成分块，Bedrock 数据源的 `chunkingStrategy` 设为 `NONE`，每个 `.txt` 文件即一个向量条目。

### API 请求/响应模型（server.py）

```python
# Request body of POST /api/ask (pydantic model)
class Query(BaseModel):
    question: str
```

SSE 事件流（`text/event-stream`，每条 `data: {json}\n\n`）：

| 事件 type | data 结构 | 说明 |
|-----------|----------|------|
| `sources` | `[{doc, chunk, text}]` | 检索来源：文档名、"第 x/y 段"、150 字摘要（按文档名去重） |
| `images`  | `{"IMG_1": "https://...", ...}` | 占位符 → 真实（已 URL 编码）图片地址映射 |
| `text`    | `string` | LLM 生成的增量文本 |
| `done`    | 无 | 生成结束 |
| `error`   | `string` | 异常信息 |

---

## Correctness Properties

以下性质从代码实现中提炼，供二次开发时回归验证：

### Property 1: 分块尺寸有界

对任意输入文本，`chunk_text` 输出的每个 chunk（不含跨块 overlap 前缀）长度不超过 `CHUNK_SIZE`；且经 `merge_small_chunks` 后，除段落合并的边界情形外，chunk 长度不低于 `min_size=150`、任何 chunk 都大于 20 字符。

### Property 2: 内容无损性（元信息除外）

ETL 分块只做切分、注入前缀与 overlap，不改写正文内容；清洗仅移除噪音（页码行、多余空行、base64 长串折叠为占位符）。

### Property 3: 图片占位符可逆性

`replace_imgs_with_placeholders` 生成的每个 `IMG_n` token 在 `img_map` 中都有对应的合法 URL；前端 `resolveImgPlaceholders(replace(text))` 渲染后不会出现悬空占位符（无映射时保留原样，`applyImgStyles` 兜底移除非 http(s) 图片）。

### Property 4: 完整 URL 不被截断

占位符替换发生在 600 字符截断之前，因此发送给 LLM 的 context 中不存在被截断的完整图片 URL；截断产生的残缺图片 Markdown 由 `IMG_TRUNCATED_TAIL_RE` 清除。

### Property 5: 拒答一致性

意图分类为非 IT 时，响应仅包含固定 `REFUSAL_MSG` 文本与 `done` 事件，不包含 `sources`/`images` 事件，不触发 KB 检索。

### Property 6: 来源去重

`sources` 事件中同一文档名（doc）至多出现一次；前端渲染时二次去重。

### Property 7: 部署幂等性

`deploy_kb.py` 各步骤（IAM Role、安全策略、Collection、Index、KB、数据源）重复执行均为"已存在则跳过"，不产生重复资源。

### Property 8: SSE 事件合法性

`/api/ask` 的每个 SSE 事件均为 `data: {合法 JSON}\n\n` 格式，`type` 取值限于 `sources|images|text|done|error`。

---

## Error Handling

| 错误场景 | 触发条件 | 系统响应 | 恢复方式 |
|---------|---------|---------|---------|
| 空问题 | `question` 为空白 | HTTP 400 `问题不能为空` | 前端本身不允许发送空问题 |
| 问答流水线异常 | 分类/检索/生成任一环节抛异常 | SSE `error` 事件携带异常信息，流正常结束 | 前端展示红色错误提示，用户可重试 |
| Vision 描述失败 | Bedrock 调用异常 | `describe_image` 返回 `[图片描述失败: ...]` 占位文本，ETL 不中断 | 可重跑 ETL |
| 图片格式转换失败 | PIL 转 PNG 异常 | fallback 直接按 PNG 保存；仍失败则跳过该图片并打印日志 | — |
| AOSS 访问策略未生效 | 创建 Index 返回 403 | 每 20 秒重试，最多 8 次；超时抛出明确错误提示稍后重跑 | 重跑 `deploy_kb.py` |
| CloudFormation 部署失败 | 栈事件出现 FAILED | 打印所有失败资源与原因后抛出异常 | 修复后重跑（update 路径） |
| 栈无变化 | `update_stack` 返回 "No updates" | 打印"栈无变化，跳过"，正常继续 | — |
| SSM 热更新失败 | 命令 Failed/TimedOut | 抛出 `RuntimeError` 携带 stderr | 排查后重跑 `--update` |
| 前端网络错误 | fetch 抛异常 / 非 200 | 显示"网络错误/请求失败"提示，恢复输入框可用 | 用户重试 |
| LLM 编造图片占位符 | 生成的 src 非 http(s) | 前端 `applyImgStyles` 直接移除该 `<img>`，避免 403 破图 | — |
| AOSS 冷启动 | 服务重启后首次查询 | `lifespan` 预热查询异步唤醒集群，失败静默忽略 | — |

---

## Testing Strategy

当前代码库未包含自动化测试。面向二次开发，建议按以下策略补齐：

### 单元测试（优先级最高，纯函数居多）

- `etl.py`：`clean_text`（base64 折叠、页码去除）、`chunk_text`（尺寸边界、章节前缀、overlap）、`split_by_headings`、`merge_small_chunks`
- `server.py`：`parse_source`（各类文件名解析）、`replace_imgs_with_placeholders`（含中文/括号/空格 URL）、`clean_context_chunk`（截断边界的残缺图片清理）

### 属性测试（Property-Based Testing）

**推荐库**：`hypothesis`（Python）

- 对 Correctness Properties 第 1、3、4 条编写属性测试：随机生成中文文本/图片 Markdown，验证分块尺寸有界、占位符可逆、截断后无残缺 URL

### 集成测试

- 使用 FastAPI `TestClient` + mock boto3 客户端，验证 `/api/ask` 的 SSE 事件序列（拒答路径 / 正常路径 / 异常路径）
- 使用小样本文档端到端跑一次 ETL，校验 chunk 文件命名与 manifest 一致性

### 手工验收

- 部署后用前端预置 chips 问题逐一验证：回答含正确截图、来源展示正确、非 IT 问题被拒答

---

## AWS 基础设施设计（cloudformation.yaml）

### 资源清单

| 逻辑 ID | 类型 | 关键配置 |
|---------|------|---------|
| `FrontendBucket` | `AWS::S3::Bucket` | 全量 Public Access Block，仅 CloudFront OAC 可读 |
| `FrontendBucketPolicy` | `AWS::S3::BucketPolicy` | Principal 为 `cloudfront.amazonaws.com`，Condition 限定本分发 ARN |
| `FrontendOAC` | `AWS::CloudFront::OriginAccessControl` | S3 类型，SigV4 always 签名（替代旧 OAI） |
| `AppRole` / `AppInstanceProfile` | IAM | 最小权限：`bedrock:InvokeModel*`（inference profile + Haiku foundation model，跨区域）、`bedrock:Retrieve`（本账户 KB）、`s3:GetObject`（仅 `app/*` 前缀）、`AmazonSSMManagedInstanceCore` 托管策略 |
| `AppSecurityGroup` | `AWS::EC2::SecurityGroup` | 仅放行 TCP 8000 且来源限定 CloudFront Managed Prefix List（`pl-3b927c52`，us-east-1）；出站全放通（访问 Bedrock/S3 API） |
| `AppInstance` | `AWS::EC2::Instance` | AL2023（SSM 参数解析最新 AMI）、t3.small（可选 micro/medium）、20GB gp3 加密卷；UserData 自举 |
| `AppEIP` | `AWS::EC2::EIP` | 固定公网 IP，用于拼接 CloudFront Origin 域名 |
| `CloudFrontDistribution` | `AWS::CloudFront::Distribution` | 双 Origin：s3-frontend（默认行为，CachingOptimized）+ ec2-api（`/api/*`，CachingDisabled + AllViewer 转发、全 HTTP 方法、`Compress: false` 兼容 SSE、Origin 读超时 60s） |

### EC2 自举流程（UserData）

```bash
# 1. Install python3/pip; download server.py from s3://{AppBucket}/app/
# 2. Create venv at /opt/reolink-kb/venv (avoid breaking system aws cli's urllib3)
# 3. pip install fastapi uvicorn[standard] boto3
# 4. Register systemd unit "reolink-kb" (Restart=always, AWS_DEFAULT_REGION=us-east-1)
# 5. systemctl enable --now reolink-kb
```

### 网络与路由设计要点

- **单一 HTTPS 入口**：用户只访问 CloudFront 域名；EC2 无 443/nginx，CloudFront 直连 uvicorn:8000
- **EC2 不可直接访问**：安全组来源限定 CloudFront 全球边缘节点 Prefix List，绕过 CloudFront 直接访问 EIP:8000 会被拒绝
- **Origin 域名技巧**：CloudFront Origin 必须是 DNS 名而非裸 IP，模板用 `!Join`/`!Split` 把 EIP `1.2.3.4` 拼成 `ec2-1-2-3-4.compute-1.amazonaws.com`（该写法与 us-east-1 绑定）
- **SSE 兼容**：`/api/*` 行为禁用缓存与压缩，OriginReadTimeout/KeepaliveTimeout 提升到 60s

---

## 部署流程

### 知识库部署（deploy_kb.py，六步幂等流水线）

```python
ALGORITHM deploy_kb:
    step1_check_s3()          # verify s3://reolink-kb-sourcedata/knowledgebase/ non-empty;
                              # diff-upload new local chunks
    role_arn <- step2_iam_role()      # get-or-create BedrockKnowledgeBaseRole-reolink
                                      # (trust bedrock.amazonaws.com scoped to account/KB ARN;
                                      #  policy: S3 read + embed model invoke + aoss:APIAccessAll)
    col_arn, endpoint <- step3_aoss_collection(role_arn)
                              # upsert encryption/network/data-access policies;
                              # get-or-create VECTORSEARCH collection; wait ACTIVE; sleep 30s
    step4_vector_index(endpoint)      # create HNSW index via SigV4-signed OpenSearch client;
                                      # retry up to 8x on 403 (policy propagation delay)
    kb_id <- step5_knowledge_base(role_arn, col_arn)   # get-or-create KB; wait ACTIVE
    step6_datasource_and_sync(kb_id)  # get-or-create S3 data source (chunkingStrategy=NONE);
                                      # start ingestion job; poll until COMPLETE/FAILED
```

所有步骤均为"已存在则跳过"的幂等设计，可安全重跑。部署完成后打印 KB ID（需人工写入 `server.py` 的 `KB_ID` 常量）。

### 应用部署（deploy_cloud.py）

**首次部署**（`python3 deploy_cloud.py`，约 10 分钟）：

1. 上传 `server.py` → `s3://reolink-kb-sourcedata/app/`（EC2 UserData 启动时下载）
2. 创建/更新 CloudFormation 栈（`reolink-kb-app`），waiter 轮询直至完成；失败时打印失败资源事件
3. 从栈 Outputs 获取前端 Bucket 名，上传 `index.html`（显式设置 `ContentType: text/html; charset=utf-8`，否则浏览器会下载而非渲染）

**代码热更新**（`python3 deploy_cloud.py --update`，约 30 秒）：

1. 重新上传 `server.py` 与 `index.html`
2. 通过 SSM Run Command 在 EC2 上执行：venv 内 boto3 下载新 `server.py` → `systemctl restart reolink-kb` → 校验服务 active，轮询命令结果

### 完整上线顺序

```
etl.py → 上传 chunk 至 S3 → deploy_kb.py（获得 KB_ID）
  → 更新 server.py 中的 KB_ID → deploy_cloud.py → 访问 CloudFront 域名
```

---

## 安全考虑

| 层面 | 措施 |
|------|------|
| 前端存储 | S3 全量 Public Access Block，仅允许 CloudFront OAC（SigV4）读取，Bucket Policy 限定具体分发 ARN |
| 网络边界 | EC2 安全组仅放行来自 CloudFront Managed Prefix List 的 8000 端口流量；无 SSH 端口，运维经 SSM Session Manager |
| 传输加密 | 前端 `redirect-to-https`，API 路径 `https-only`；CloudFront→EC2 为 HTTP（受 Prefix List 网络边界保护） |
| IAM 最小权限 | EC2 角色仅可调用 Haiku 模型/检索本账户 KB/读取 `app/*` 对象；KB 角色仅可读数据桶、调用 embedding 模型、访问 AOSS |
| 数据加密 | EBS gp3 加密卷；AOSS 使用 AWS 托管密钥加密 |
| 应用防护 | 意图分类前置拦截非 IT 问题（固定拒答文案，避免 LLM 自由发挥）；System Prompt 约束"仅依据参考资料回答"；前端输入 maxlength=500；前端移除非 http(s) src 图片 |
| 已知取舍 | AOSS 网络策略为 `AllowFromPublic`（代码注释标明生产可改 VPC）；`/api/ask` 无用户认证（依赖内部使用场景）；账户 ID、KB_ID 等硬编码于脚本中 |

---

## 面向二次开发的扩展点

| 需求 | 修改位置 | 说明 |
|------|---------|------|
| 新增文档 | `sourcedata/` + 重跑 `etl.py`、上传、`deploy_kb.py`（仅触发增量 ingestion，已有资源自动跳过） | 全流程幂等 |
| 调整分块策略 | `etl.py`：`CHUNK_SIZE`/`CHUNK_OVERLAP`/`HEADING_PATTERN` | 改后需重新 ETL 并重新同步 |
| 更换生成模型 | `server.py`：`MODEL_ARN`；`cloudformation.yaml`：IAM `BedrockInvoke` 的 foundation-model 资源模式 | 两处需同步修改 |
| 更换 embedding 模型 | `deploy_kb.py`：`EMBED_MODEL`/`EMBED_DIM` | 需重建向量索引与 KB |
| 调整检索数量/上下文预算 | `server.py`：`TOP_K`/`MAX_CHUNK_CHARS` | 影响时延与回答质量的主要旋钮 |
| 增加用户认证 | CloudFront（签名 Cookie/Lambda@Edge）或 `server.py` FastAPI 中间件 | 当前无认证 |
| 支持多轮对话 | `server.py`：`messages` 目前仅单轮，需前端传历史并拼接 | SSE 协议无需改动 |
| 更换意图分类范围 | `server.py`：`CLASSIFIER_PROMPT`/`REFUSAL_MSG`；`index.html`：`isRefusal()` 关键词需同步 | 前后端拒答文案耦合 |
| 迁移区域 | 多处硬编码 `us-east-1`：各脚本 `REGION`、CloudFormation Prefix List Mapping、EC2 Origin 域名后缀 `compute-1.amazonaws.com` | 迁移成本较高，需逐一排查 |
| 图片分发 | `cf_domain.txt` 存放图片 CloudFront 域名，`etl.py` 读取拼 URL | 更换图片桶/分发时更新此文件并重跑 ETL |

---

## 依赖清单

**Python（本地 ETL/部署）**：`boto3`、`docling`、`Pillow`、`opensearch-py`（含 `AWSV4SignerAuth`）

**Python（EC2 运行时，UserData 安装）**：`fastapi`、`uvicorn[standard]`、`boto3`

**前端**：`marked@9.1.6`（jsDelivr CDN）

**AWS 服务**：Amazon Bedrock（Knowledge Base / Runtime / Agent Runtime）、OpenSearch Serverless、S3、CloudFront、EC2、EIP、IAM、SSM（Session Manager / Run Command / Parameter Store AMI 解析）、CloudFormation

**Bedrock 模型**：
- 生成 + 意图分类：`us.anthropic.claude-haiku-4-5`（inference profile，跨 us-east-1/us-east-2/us-west-2 路由）
- 图片理解（ETL）：`us.anthropic.claude-opus-4-8`
- 向量化：`cohere.embed-multilingual-v3`（1024 维）
