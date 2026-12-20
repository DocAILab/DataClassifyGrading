"""将推理框架的消息列表发送给配置的模型服务，返回模型生成的文本。"""

import json
import os
from http.client import IncompleteRead
from random import uniform
from time import sleep
from urllib import request
from urllib.error import HTTPError, URLError

from src.config import ModelConfig


def _stored_api_key(base_url: str, env_name: str) -> str | None:
    """从当前 Windows 用户的凭据管理器读取与此 API 地址对应的密钥。"""
    if os.name != "nt":
        return None
    import win32cred
    from pywintypes import error as WindowsError

    target = f"DataClassifyGrading/{env_name}/{base_url.rstrip('/')}"
    try:
        entry = win32cred.CredRead(target, win32cred.CRED_TYPE_GENERIC)
    except WindowsError as exc:
        # 当前用户尚未保存凭据或没有登录会话时，本地匿名服务仍可照常调用。
        if exc.winerror in (1168, 1312):
            return None
        raise
    return entry["CredentialBlob"].decode("utf-16-le").rstrip("\0")


def _complete(req, config):
    """重试瞬时传输错误和服务限流，保留模型服务的永久错误供批处理判断。"""
    for attempt in range(config.request_retries + 1):
        try:
            with request.urlopen(req, timeout=config.timeout_seconds) as response:
                return json.load(response)
        except HTTPError as exc:
            exc.close()
            if (
                exc.code not in {408, 429, 500, 502, 503, 504}
                or attempt >= config.request_retries
            ):
                raise
        except (
            URLError,
            TimeoutError,
            ConnectionError,
            IncompleteRead,
            json.JSONDecodeError,
        ):
            if attempt >= config.request_retries:
                raise
        # 分散并发任务再次请求的时间，避免服务刚恢复时所有线程同时重试。
        sleep(min(30, 2**attempt) + uniform(0, 1))


def chat_generator(config: ModelConfig):
    """构造 generate(messages) 回调；只在模型真正被调用时读取设置并发出请求。"""

    def generate(messages):
        """发送一次非流式 Chat Completions 请求，校验响应中的文本内容。"""
        base_url = os.environ.get("DCG_BASE_URL") or config.base_url
        model = os.environ.get("DCG_MODEL") or config.name
        if not base_url or not model:
            raise ValueError(
                "请在 config.yaml 设置 model.base_url 和 model.name，"
                "或设置 DCG_BASE_URL 和 DCG_MODEL"
            )
        headers = {"Content-Type": "application/json; charset=utf-8"}
        payload = {
            "model": model,
            "messages": messages,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            "stream": False,
        }
        if config.enable_thinking is not None and model == config.name:
            payload["enable_thinking"] = config.enable_thinking
        # 只发送调用方提供的消息；原始样本、查询句柄和评分表均不属于请求内容。
        req = request.Request(
            base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
        )
        # 临时环境变量优先；保存的凭据只交给对应服务，不随 HTTP 重定向转发。
        token = os.environ.get(config.api_key_env) or _stored_api_key(
            base_url, config.api_key_env
        )
        if token:
            req.add_unredirected_header("Authorization", f"Bearer {token}")
        result = _complete(req, config)
        content = result["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("模型服务未返回非空文本")
        return content

    generate.plan_retries = config.plan_retries
    return generate
