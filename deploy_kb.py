#!/usr/bin/env python3
"""
deploy_kb.py  —  Reolink Bedrock Knowledge Base 部署脚本（OpenSearch Serverless 版）
====================================================================================
执行顺序：
  1. 检查数据 S3 Bucket + 文件（etl.py 已上传则跳过）
  2. 创建/确认 IAM Role
  3. 创建 AOSS 安全策略（加密、网络、数据访问）
  4. 创建 OpenSearch Serverless Collection，等待 ACTIVE
  5. 在 Collection 中创建 Vector Index
  6. 创建 Bedrock Knowledge Base
  7. 创建 S3 数据源并触发同步
"""

import json
import time
import boto3
from pathlib import Path
from opensearchpy import OpenSearch, RequestsHttpConnection, AWSV4SignerAuth

# ── 配置 ──────────────────────────────────────────────────
REGION      = "us-east-1"
# Resolve account ID and caller identity dynamically (nothing hardcoded)
_identity   = boto3.client("sts", region_name=REGION).get_caller_identity()
ACCOUNT_ID  = _identity["Account"]
CALLER_ARN  = _identity["Arn"]   # current identity, needs AOSS index access

DATA_BUCKET = "reolink-kb-sourcedata"
S3_PREFIX   = "knowledgebase/"

COLLECTION_NAME  = "reolink-kb"
INDEX_NAME       = "reolink-kb-index"

KB_NAME     = "reolink-it-knowledgebase"
KB_DESC     = "Reolink IT 运维知识库（桌面运维、VPN、远程桌面、文件服务器等）"
EMBED_MODEL = "cohere.embed-multilingual-v3"
EMBED_DIM   = 1024

# AOSS 中 Bedrock KB 使用的固定字段名
VECTOR_FIELD   = "bedrock-knowledge-base-default-vector"
TEXT_FIELD     = "AMAZON_BEDROCK_TEXT_CHUNK"
METADATA_FIELD = "AMAZON_BEDROCK_METADATA"

IAM_ROLE_NAME = "BedrockKnowledgeBaseRole-reolink"
TARGET_DIR    = Path(__file__).parent / "targetdata"
# ──────────────────────────────────────────────────────────

s3   = boto3.client("s3",   region_name=REGION)
iam  = boto3.client("iam",  region_name=REGION)
aoss = boto3.client("opensearchserverless", region_name=REGION)
bda  = boto3.client("bedrock-agent", region_name=REGION)


def wait_for(check_fn, interval=10, max_tries=60, label=""):
    for i in range(max_tries):
        result = check_fn()
        if result:
            return result
        print(f"    [{i+1}/{max_tries}] {label}，{interval}s 后重试...")
        time.sleep(interval)
    raise TimeoutError(f"超时: {label}")


# ─────────────────────────────────────────────────────────
# Step 1: 确认 S3 文件
# ─────────────────────────────────────────────────────────
def step1_check_s3():
    print(f"\n[1/6] 确认 S3 数据文件")
    resp = s3.list_objects_v2(Bucket=DATA_BUCKET, Prefix=S3_PREFIX)
    count = resp.get("KeyCount", 0)
    if count == 0:
        raise RuntimeError(f"s3://{DATA_BUCKET}/{S3_PREFIX} 为空，请先运行 etl.py")

    # 如有新文件则补充上传
    local_files = {f.name for f in TARGET_DIR.glob("*.txt")}
    s3_files    = {obj["Key"].split("/")[-1] for obj in resp.get("Contents", []) if obj["Key"].endswith(".txt")}
    to_upload   = local_files - s3_files
    if to_upload:
        print(f"  补传 {len(to_upload)} 个新文件...")
        for name in sorted(to_upload):
            s3.upload_file(str(TARGET_DIR / name), DATA_BUCKET, S3_PREFIX + name)

    total = max(count, len(local_files))
    print(f"  S3 文件数: {total}  ✓")


# ─────────────────────────────────────────────────────────
# Step 2: IAM Role
# ─────────────────────────────────────────────────────────
def step2_iam_role() -> str:
    print(f"\n[2/6] IAM Role: {IAM_ROLE_NAME}")
    try:
        role_arn = iam.get_role(RoleName=IAM_ROLE_NAME)["Role"]["Arn"]
        print(f"  已存在: {role_arn}")
        # 更新策略，加入 AOSS 权限
        _update_role_policy(role_arn)
        return role_arn
    except iam.exceptions.NoSuchEntityException:
        pass

    trust = {
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Allow",
            "Principal": {"Service": "bedrock.amazonaws.com"},
            "Action": "sts:AssumeRole",
            "Condition": {
                "StringEquals": {"aws:SourceAccount": ACCOUNT_ID},
                "ArnLike": {"aws:SourceArn": f"arn:aws:bedrock:{REGION}:{ACCOUNT_ID}:knowledge-base/*"}
            }
        }]
    }
    role_arn = iam.create_role(
        RoleName=IAM_ROLE_NAME,
        AssumeRolePolicyDocument=json.dumps(trust),
        Description="Bedrock KB role for Reolink",
    )["Role"]["Arn"]
    _update_role_policy(role_arn)
    print(f"  创建完成: {role_arn}，等待 IAM 生效（15s）...")
    time.sleep(15)
    return role_arn


def _update_role_policy(role_arn: str):
    policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "S3Read",
                "Effect": "Allow",
                "Action": ["s3:GetObject", "s3:ListBucket"],
                "Resource": [f"arn:aws:s3:::{DATA_BUCKET}", f"arn:aws:s3:::{DATA_BUCKET}/*"]
            },
            {
                "Sid": "BedrockEmbed",
                "Effect": "Allow",
                "Action": "bedrock:InvokeModel",
                "Resource": f"arn:aws:bedrock:{REGION}::foundation-model/{EMBED_MODEL}"
            },
            {
                "Sid": "AOSSAccess",
                "Effect": "Allow",
                "Action": "aoss:APIAccessAll",
                "Resource": f"arn:aws:aoss:{REGION}:{ACCOUNT_ID}:collection/*"
            }
        ]
    }
    iam.put_role_policy(
        RoleName=IAM_ROLE_NAME,
        PolicyName="BedrockKBPolicy",
        PolicyDocument=json.dumps(policy)
    )


# ─────────────────────────────────────────────────────────
# Step 3: AOSS 安全策略 + Collection
# ─────────────────────────────────────────────────────────
def _upsert_security_policy(name: str, policy_type: str, policy: str):
    """AOSS 安全策略：已存在则跳过，不存在则创建"""
    existing = [
        p for p in aoss.list_security_policies(type=policy_type).get("securityPolicySummaries", [])
        if p["name"] == name
    ]
    if not existing:
        aoss.create_security_policy(name=name, type=policy_type, policy=policy)


def _upsert_access_policy(name: str, policy: str, role_arn: str):
    """AOSS 数据访问策略：已存在则跳过，不存在则创建"""
    existing = [
        p for p in aoss.list_access_policies(type="data").get("accessPolicySummaries", [])
        if p["name"] == name
    ]
    if not existing:
        aoss.create_access_policy(name=name, type="data", policy=policy)


def step3_aoss_collection(role_arn: str) -> tuple[str, str]:
    """返回 (collection_arn, collection_endpoint)"""
    print(f"\n[3/6] OpenSearch Serverless Collection: {COLLECTION_NAME}")

    # 1. 加密策略
    _upsert_security_policy(
        name=f"{COLLECTION_NAME}-enc",
        policy_type="encryption",
        policy=json.dumps({
            "Rules": [{"ResourceType": "collection", "Resource": [f"collection/{COLLECTION_NAME}"]}],
            "AWSOwnedKey": True
        })
    )

    # 2. 网络策略（公开访问，生产可改为 VPC）
    _upsert_security_policy(
        name=f"{COLLECTION_NAME}-net",
        policy_type="network",
        policy=json.dumps([{
            "Rules": [
                {"ResourceType": "collection", "Resource": [f"collection/{COLLECTION_NAME}"]},
                {"ResourceType": "dashboard",  "Resource": [f"collection/{COLLECTION_NAME}"]}
            ],
            "AllowFromPublic": True
        }])
    )

    # 3. 数据访问策略（Bedrock Role + 当前 IAM 用户可操作索引）
    _upsert_access_policy(
        name=f"{COLLECTION_NAME}-access",
        policy=json.dumps([{
            "Rules": [
                {
                    "ResourceType": "collection",
                    "Resource": [f"collection/{COLLECTION_NAME}"],
                    "Permission": ["aoss:CreateCollectionItems", "aoss:UpdateCollectionItems",
                                   "aoss:DescribeCollectionItems"]
                },
                {
                    "ResourceType": "index",
                    "Resource": [f"index/{COLLECTION_NAME}/*"],
                    "Permission": ["aoss:CreateIndex", "aoss:UpdateIndex", "aoss:DescribeIndex",
                                   "aoss:ReadDocument", "aoss:WriteDocument"]
                }
            ],
            "Principal": [
                role_arn,
                CALLER_ARN   # deploy identity needs index access to create the vector index
            ]
        }]),
        role_arn=role_arn
    )

    # 4. 创建或获取 Collection
    existing = aoss.list_collections(
        collectionFilters={"name": COLLECTION_NAME}
    ).get("collectionSummaries", [])

    if existing:
        col_id  = existing[0]["id"]
        col_arn = existing[0]["arn"]
        print(f"  Collection 已存在 (id={col_id})")
    else:
        print(f"  创建 Collection...")
        resp    = aoss.create_collection(name=COLLECTION_NAME, type="VECTORSEARCH")
        col_id  = resp["createCollectionDetail"]["id"]
        col_arn = resp["createCollectionDetail"]["arn"]
        print(f"  创建中 (id={col_id})，等待 ACTIVE...")

    # 5. 等待 ACTIVE
    def check_active():
        detail = aoss.batch_get_collection(ids=[col_id])["collectionDetails"][0]
        print(f"    状态: {detail['status']}")
        return detail if detail["status"] == "ACTIVE" else None

    detail   = wait_for(check_active, interval=15, max_tries=40, label="等待 Collection ACTIVE")
    endpoint = detail["collectionEndpoint"]
    col_arn  = detail["arn"]
    print(f"  ACTIVE: {endpoint}")
    print("  等待 AOSS 访问策略生效（30s）...")
    time.sleep(30)
    return col_arn, endpoint


# ─────────────────────────────────────────────────────────
# Step 4: 创建 Vector Index
# ─────────────────────────────────────────────────────────
def _get_os_client(endpoint: str) -> OpenSearch:
    """构建带 AWS SigV4 签名的 OpenSearch 客户端"""
    session     = boto3.Session()
    credentials = session.get_credentials()
    auth        = AWSV4SignerAuth(credentials, REGION, "aoss")
    host        = endpoint.replace("https://", "")
    return OpenSearch(
        hosts=[{"host": host, "port": 443}],
        http_auth=auth,
        use_ssl=True,
        verify_certs=True,
        connection_class=RequestsHttpConnection,
        timeout=30,
    )


def step4_vector_index(endpoint: str):
    print(f"\n[4/6] Vector Index: {INDEX_NAME}")

    index_body = {
        "settings": {"index": {"knn": True, "knn.algo_param.ef_search": 512}},
        "mappings": {
            "properties": {
                VECTOR_FIELD: {
                    "type": "knn_vector",
                    "dimension": EMBED_DIM,
                    "method": {
                        "name": "hnsw",
                        "space_type": "l2",
                        "engine": "faiss",
                        "parameters": {"ef_construction": 512, "m": 16}
                    }
                },
                TEXT_FIELD:     {"type": "text"},
                METADATA_FIELD: {"type": "text", "index": False}
            }
        }
    }

    # 重试，等待访问策略传播
    for attempt in range(8):
        try:
            os_client = _get_os_client(endpoint)
            if os_client.indices.exists(index=INDEX_NAME):
                print(f"  Index 已存在，跳过创建")
                return
            resp = os_client.indices.create(index=INDEX_NAME, body=index_body)
            print(f"  Index 创建成功: {resp}")
            return
        except Exception as e:
            err_str = str(e)
            if "resource_already_exists_exception" in err_str.lower():
                print(f"  Index 已存在")
                return
            if "403" in err_str or "Forbidden" in err_str or "AuthorizationException" in err_str:
                print(f"  [{attempt+1}/8] 访问策略传播中，20s 后重试...")
                time.sleep(20)
                continue
            raise RuntimeError(f"创建 Index 失败: {e}")
    raise RuntimeError("创建 Index 超时：AOSS 访问策略未生效，请稍后手动重试")


# ─────────────────────────────────────────────────────────
# Step 5: Knowledge Base
# ─────────────────────────────────────────────────────────
def step5_knowledge_base(role_arn: str, col_arn: str) -> str:
    print(f"\n[5/6] Bedrock Knowledge Base: {KB_NAME}")

    existing = bda.list_knowledge_bases(maxResults=50).get("knowledgeBaseSummaries", [])
    for kb in existing:
        if kb["name"] == KB_NAME:
            kb_id = kb["knowledgeBaseId"]
            print(f"  已存在 (id={kb_id})")
            return kb_id

    resp = bda.create_knowledge_base(
        name=KB_NAME,
        description=KB_DESC,
        roleArn=role_arn,
        knowledgeBaseConfiguration={
            "type": "VECTOR",
            "vectorKnowledgeBaseConfiguration": {
                "embeddingModelArn": f"arn:aws:bedrock:{REGION}::foundation-model/{EMBED_MODEL}"
            }
        },
        storageConfiguration={
            "type": "OPENSEARCH_SERVERLESS",
            "opensearchServerlessConfiguration": {
                "collectionArn":   col_arn,
                "vectorIndexName": INDEX_NAME,
                "fieldMapping": {
                    "vectorField":   VECTOR_FIELD,
                    "textField":     TEXT_FIELD,
                    "metadataField": METADATA_FIELD,
                }
            }
        }
    )
    kb_id = resp["knowledgeBase"]["knowledgeBaseId"]
    print(f"  创建中 (id={kb_id})，等待 ACTIVE...")

    def check_active():
        status = bda.get_knowledge_base(knowledgeBaseId=kb_id)["knowledgeBase"]["status"]
        print(f"    状态: {status}")
        return kb_id if status == "ACTIVE" else None

    wait_for(check_active, interval=10, max_tries=30, label="等待 KB ACTIVE")
    return kb_id


# ─────────────────────────────────────────────────────────
# Step 6: 数据源 + 同步
# ─────────────────────────────────────────────────────────
def step6_datasource_and_sync(kb_id: str):
    print(f"\n[6/6] 数据源 + 同步")
    ds_name = "s3-reolink-kb"

    existing = bda.list_data_sources(knowledgeBaseId=kb_id, maxResults=10).get("dataSourceSummaries", [])
    ds_id = next((d["dataSourceId"] for d in existing if d["name"] == ds_name), None)

    if ds_id:
        print(f"  数据源已存在 (id={ds_id})")
    else:
        resp = bda.create_data_source(
            knowledgeBaseId=kb_id,
            name=ds_name,
            description="ETL 分块后的运维文档",
            dataSourceConfiguration={
                "type": "S3",
                "s3Configuration": {
                    "bucketArn":         f"arn:aws:s3:::{DATA_BUCKET}",
                    "inclusionPrefixes": [S3_PREFIX],
                }
            },
            vectorIngestionConfiguration={
                "chunkingConfiguration": {
                    "chunkingStrategy": "NONE"   # ETL 已分块，禁用自动分块
                }
            }
        )
        ds_id = resp["dataSource"]["dataSourceId"]
        print(f"  数据源创建完成 (id={ds_id})")

    print(f"  触发 Ingestion Job...")
    job_id = bda.start_ingestion_job(
        knowledgeBaseId=kb_id, dataSourceId=ds_id
    )["ingestionJob"]["ingestionJobId"]
    print(f"  Job ID: {job_id}，等待完成...")

    def check_done():
        job   = bda.get_ingestion_job(
            knowledgeBaseId=kb_id, dataSourceId=ds_id, ingestionJobId=job_id
        )["ingestionJob"]
        state = job["status"]
        stats = job.get("statistics", {})
        print(f"    状态: {state}  扫描:{stats.get('numberOfDocumentsScanned',0)}  "
              f"索引:{stats.get('numberOfNewDocumentsIndexed',0)}  "
              f"失败:{stats.get('numberOfDocumentsFailed',0)}")
        return job if state in ("COMPLETE", "FAILED", "STOPPED") else None

    job = wait_for(check_done, interval=10, max_tries=60, label="等待 Ingestion 完成")
    stats = job.get("statistics", {})

    if job["status"] == "COMPLETE" and stats.get("numberOfDocumentsFailed", 0) == 0:
        print(f"\n  同步成功! 索引: {stats.get('numberOfNewDocumentsIndexed')} 个文档")
    else:
        print(f"\n  同步结束，状态: {job['status']}，失败: {stats.get('numberOfDocumentsFailed')} 个")

    return ds_id, job_id


# ─────────────────────────────────────────────────────────
# 主入口
# ─────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("Reolink Bedrock KB 部署（OpenSearch Serverless 版）")
    print(f"  Region:    {REGION}  |  Account: {ACCOUNT_ID}")
    print(f"  S3:        s3://{DATA_BUCKET}/{S3_PREFIX}")
    print(f"  AOSS:      {COLLECTION_NAME} / {INDEX_NAME}")
    print(f"  KB:        {KB_NAME}")
    print(f"  Embed:     {EMBED_MODEL}")
    print("=" * 60)

    step1_check_s3()
    role_arn          = step2_iam_role()
    col_arn, endpoint = step3_aoss_collection(role_arn)
    step4_vector_index(endpoint)
    kb_id             = step5_knowledge_base(role_arn, col_arn)
    ds_id, job_id     = step6_datasource_and_sync(kb_id)

    print("\n" + "=" * 60)
    print("部署完成！关键 ID：")
    print(f"  Collection: {COLLECTION_NAME}")
    print(f"  KB ID:      {kb_id}")
    print(f"  DS ID:      {ds_id}")
    print(f"  Ingestion:  {job_id}")
    print("=" * 60)
    print(f"\n查询示例：")
    print(f"  import boto3")
    print(f"  c = boto3.client('bedrock-agent-runtime', region_name='{REGION}')")
    print(f"  r = c.retrieve_and_generate(")
    print(f"      input={{\"text\": \"VPN连接不上怎么办？\"}},")
    print(f"      retrieveAndGenerateConfiguration={{")
    print(f"          \"type\": \"KNOWLEDGE_BASE\",")
    print(f"          \"knowledgeBaseConfiguration\": {{")
    print(f"              \"knowledgeBaseId\": \"{kb_id}\",")
    print(f"              \"modelArn\": \"arn:aws:bedrock:{REGION}::foundation-model/anthropic.claude-sonnet-4-5-20250929-v1:0\"")
    print(f"          }}")
    print(f"      }}")
    print(f"  )")
    print(f"  print(r['output']['text'])")


if __name__ == "__main__":
    main()
