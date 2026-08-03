#!/usr/bin/env python3
"""
deploy_cloud.py  —  一键部署到 AWS
=====================================
用法：
  python3 deploy_cloud.py           # 首次部署（约 10 分钟）
  python3 deploy_cloud.py --update  # 仅更新代码（约 30 秒）
"""

import os
import sys
import json
import time
import boto3
from pathlib import Path

REGION      = "us-east-1"
STACK_NAME  = "reolink-kb-app"
APP_BUCKET  = "reolink-kb-sourcedata"
BASE_DIR    = Path(__file__).parent

s3  = boto3.client("s3",             region_name=REGION)
cf  = boto3.client("cloudformation", region_name=REGION)
ssm = boto3.client("ssm",            region_name=REGION)


def upload_files(frontend_bucket: str = None):
    """上传 server.py（到 app/ 前缀）和 index.html（到 S3 前端 Bucket）"""
    print("\n[1] 上传应用文件...")

    # server.py → 供 EC2 下载
    s3.upload_file(str(BASE_DIR / "server.py"), APP_BUCKET, "app/server.py")
    print(f"  ✓ server.py  → s3://{APP_BUCKET}/app/server.py")

    # index.html → 前端静态 Bucket（CloudFront 来源）
    if frontend_bucket:
        # Must set ContentType explicitly, otherwise S3 defaults to
        # binary/octet-stream and browsers download instead of rendering
        s3.upload_file(
            str(BASE_DIR / "index.html"), frontend_bucket, "index.html",
            ExtraArgs={"ContentType": "text/html; charset=utf-8"}
        )
        print(f"  ✓ index.html → s3://{frontend_bucket}/index.html")


def get_stack_outputs():
    try:
        resp = cf.describe_stacks(StackName=STACK_NAME)
        return {o["OutputKey"]: o["OutputValue"]
                for o in resp["Stacks"][0].get("Outputs", [])}
    except Exception:
        return {}


def deploy_stack():
    template = (BASE_DIR / "cloudformation.yaml").read_text()

    try:
        cf.describe_stacks(StackName=STACK_NAME)
        stack_exists = True
    except cf.exceptions.ClientError:
        stack_exists = False

    # KB_ID comes from the environment (printed by deploy_kb.py);
    # on update we can reuse the previously deployed value
    kb_id  = os.environ.get("KB_ID", "")
    params = [{"ParameterKey": "AppBucket", "ParameterValue": APP_BUCKET}]
    if kb_id:
        params.append({"ParameterKey": "KBId", "ParameterValue": kb_id})
    elif stack_exists:
        params.append({"ParameterKey": "KBId", "UsePreviousValue": True})
    else:
        print("缺少 KB_ID：请先运行 deploy_kb.py 获取 Knowledge Base ID，")
        print("然后执行：export KB_ID=<你的KB_ID> && python3 deploy_cloud.py")
        sys.exit(1)

    kwargs = dict(
        StackName=STACK_NAME,
        TemplateBody=template,
        Parameters=params,
        Capabilities=["CAPABILITY_NAMED_IAM"],
        Tags=[{"Key": "Project", "Value": "reolink-kb"}]
    )

    if stack_exists:
        action = "update"
        print(f"\n[2] 更新 CloudFormation 栈: {STACK_NAME}")
        try:
            cf.update_stack(**kwargs)
        except cf.exceptions.ClientError as e:
            if "No updates are to be performed" in str(e):
                print("  栈无变化，跳过")
                return
            raise
    else:
        action = "create"
        print(f"\n[2] 创建 CloudFormation 栈: {STACK_NAME}")
        cf.create_stack(**kwargs)

    print(f"  等待完成（约 10 分钟）...")
    waiter = cf.get_waiter(f"stack_{action}_complete")
    t0 = time.time()
    try:
        waiter.wait(StackName=STACK_NAME,
                    WaiterConfig={"Delay": 20, "MaxAttempts": 60})
        print(f"  ✓ 完成（{int(time.time()-t0)}s）")
    except Exception as e:
        events = cf.describe_stack_events(StackName=STACK_NAME)["StackEvents"]
        for ev in events:
            if "FAILED" in ev.get("ResourceStatus", ""):
                print(f"  ✗ {ev['ResourceType']}: {ev.get('ResourceStatusReason','')}")
        raise


def update_code_only(instance_id: str, frontend_bucket: str):
    """通过 SSM 远程更新 EC2 代码，重启服务"""
    print(f"\n[2] 通过 SSM 更新 EC2 代码...")
    # Use the app venv's boto3 to download (system aws cli may be unavailable)
    dl_py = (
        "import boto3; boto3.client('s3', region_name='us-east-1')"
        f".download_file('{APP_BUCKET}', 'app/server.py', '/opt/reolink-kb/server.py')"
    )
    cmd = (
        f'/opt/reolink-kb/venv/bin/python -c "{dl_py}" && '
        "chown ec2-user:ec2-user /opt/reolink-kb/server.py && "
        "systemctl restart reolink-kb && "
        "sleep 2 && systemctl is-active reolink-kb"
    )
    resp   = ssm.send_command(
        InstanceIds=[instance_id],
        DocumentName="AWS-RunShellScript",
        Parameters={"commands": [cmd]},
    )
    cmd_id = resp["Command"]["CommandId"]

    for _ in range(20):
        time.sleep(3)
        r = ssm.get_command_invocation(CommandId=cmd_id, InstanceId=instance_id)
        if r["Status"] == "Success":
            print(f"  ✓ {r['StandardOutputContent'].strip()}")
            return
        if r["Status"] in ("Failed", "TimedOut"):
            raise RuntimeError(r["StandardErrorContent"])
        print(f"  ... {r['Status']}")


def main():
    update_only = "--update" in sys.argv
    outputs     = get_stack_outputs()

    if update_only:
        if not outputs:
            print("未找到已部署的栈，请先执行 python3 deploy_cloud.py")
            sys.exit(1)
        upload_files(frontend_bucket=outputs.get("FrontendBucket"))
        update_code_only(outputs["InstanceId"], outputs["FrontendBucket"])
    else:
        # 首次部署：先上传 server.py，栈部署后再上传 index.html
        upload_files()          # 先传 server.py（EC2 启动时需要）
        deploy_stack()
        outputs = get_stack_outputs()
        # 栈创建后才知道 FrontendBucket 名称，再传 index.html
        upload_files(frontend_bucket=outputs.get("FrontendBucket"))
        print("\n  注意：CloudFront 分发需约 5 分钟全球生效")

    print("\n" + "=" * 55)
    print("部署完成！")
    print(f"  访问地址：{outputs.get('AppURL', 'N/A')}")
    print(f"  实例 ID： {outputs.get('InstanceId', 'N/A')}")
    print()
    print("安全登录（无需 SSH）：")
    print(f"  {outputs.get('SSMLogin', 'N/A')}")
    print()
    print("下次更新代码：python3 deploy_cloud.py --update")
    print("=" * 55)


if __name__ == "__main__":
    main()
