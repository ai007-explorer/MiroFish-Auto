"""
Graphiti-core Monkey Patch

Workaround for graphiti-core Issue #683:
LLM 生成的嵌套属性会导致 Neo4j 写入失败
(Neo4j property values only accept primitive types or arrays thereof)

Patch 策略：
- 拦截 bulk_utils.add_nodes_and_edges_bulk_tx
- 在写入 Neo4j 前将嵌套 dict/list 转为 JSON 字符串

环境变量：
- GRAPHITI_DISABLE_PATCH=1  禁用此 patch（用于测试或 upstream 修复后）

参考：
- Issue: https://github.com/getzep/graphiti/issues/683
- 测试版本: graphiti-core 0.25.x
"""

import inspect
import json
import functools
import os
from typing import Any, Dict

from ..utils.logger import get_logger

logger = get_logger('mirofish.graphiti_patch')

_patch_applied = False

# 预期的函数签名参数（用于版本检查）
EXPECTED_PARAMS = ['tx', 'episodic_nodes', 'episodic_edges', 'entity_nodes', 'entity_edges', 'embedder', 'driver']


def sanitize_for_neo4j(value: Any, path: str = "") -> Any:
    """
    递归 sanitize 值以适配 Neo4j 属性限制

    Neo4j 只接受:
    - 原始类型: str, int, float, bool, None
    - 原始类型的数组 (不能嵌套)

    策略:
    - 嵌套 dict → JSON 字符串
    - 嵌套 list (包含 dict) → JSON 字符串
    - 简单 list (只有原始类型) → 保持不变
    """
    if value is None:
        return None

    if isinstance(value, (str, int, float, bool)):
        return value

    if isinstance(value, dict):
        # dict 需要序列化为 JSON 字符串
        try:
            return json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError) as e:
            logger.warning(f"无法序列化 dict 属性 {path}: {e}")
            return str(value)

    if isinstance(value, (list, tuple)):
        # 检查是否是简单数组 (只有原始类型)
        is_simple = all(isinstance(v, (str, int, float, bool, type(None))) for v in value)
        if is_simple:
            return list(value)
        # 包含复杂类型，序列化为 JSON
        try:
            return json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError) as e:
            logger.warning(f"无法序列化 list 属性 {path}: {e}")
            return str(value)

    # 其他类型转字符串
    return str(value)


def sanitize_attributes(attrs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Sanitize 整个 attributes 字典
    """
    if not attrs:
        return {}

    sanitized = {}
    for key, value in attrs.items():
        sanitized[key] = sanitize_for_neo4j(value, path=key)
    return sanitized


def apply_patch() -> bool:
    """
    应用 monkey-patch 到 graphiti-core

    环境变量控制：
    - GRAPHITI_DISABLE_PATCH=1  禁用 patch

    Returns:
        bool: patch 是否成功应用
    """
    global _patch_applied

    if _patch_applied:
        logger.debug("Graphiti patch 已应用，跳过")
        return True

    # 检查环境变量开关
    if os.environ.get('GRAPHITI_DISABLE_PATCH', '').lower() in ('1', 'true', 'yes'):
        logger.info("Graphiti patch 已通过 GRAPHITI_DISABLE_PATCH 禁用")
        return False

    try:
        from graphiti_core.utils import bulk_utils

        # 保存原始函数
        original_add_nodes_and_edges_bulk_tx = bulk_utils.add_nodes_and_edges_bulk_tx

        # 版本检查：验证函数签名是否匹配预期
        try:
            sig = inspect.signature(original_add_nodes_and_edges_bulk_tx)
            actual_params = list(sig.parameters.keys())
            if actual_params != EXPECTED_PARAMS:
                logger.error(
                    f"Graphiti patch 签名不匹配！"
                    f"预期: {EXPECTED_PARAMS}, 实际: {actual_params}. "
                    f"可能 graphiti-core 版本已更新，请检查 Issue #683 是否已修复。"
                )
                return False
        except Exception as e:
            logger.warning(f"无法检查函数签名: {e}，继续应用 patch")

        @functools.wraps(original_add_nodes_and_edges_bulk_tx)
        async def patched_add_nodes_and_edges_bulk_tx(
            tx,  # GraphDriverSession (from session.execute_write)
            episodic_nodes,
            episodic_edges,
            entity_nodes,
            entity_edges,
            embedder,
            driver,
        ):
            """
            Patched version: sanitize node/edge attributes before Neo4j write

            签名与 graphiti-core 0.25.0 的 add_nodes_and_edges_bulk_tx 保持一致:
            (tx, episodic_nodes, episodic_edges, entity_nodes, entity_edges, embedder, driver)
            """
            # Sanitize entity_nodes attributes
            for node in entity_nodes:
                if hasattr(node, 'attributes') and node.attributes:
                    node.attributes = sanitize_attributes(node.attributes)

            # Sanitize entity_edges attributes
            for edge in entity_edges:
                if hasattr(edge, 'attributes') and edge.attributes:
                    edge.attributes = sanitize_attributes(edge.attributes)

            # 调用原始函数
            return await original_add_nodes_and_edges_bulk_tx(
                tx,
                episodic_nodes,
                episodic_edges,
                entity_nodes,
                entity_edges,
                embedder,
                driver,
            )

        # 应用 patch
        bulk_utils.add_nodes_and_edges_bulk_tx = patched_add_nodes_and_edges_bulk_tx

        _patch_applied = True
        logger.info("Graphiti bulk_utils patch 应用成功")
        return True

    except ImportError as e:
        logger.warning(f"无法导入 graphiti_core.utils.bulk_utils: {e}")
        return False
    except Exception as e:
        logger.error(f"应用 Graphiti patch 失败: {e}")
        return False


# ---------------------------------------------------------------------------
# LLM Client Patch: 支持 reasoning / reasoning_content 字段回退
# ---------------------------------------------------------------------------

_llm_patch_applied = False

import re
def _strip_code_fences(text: str) -> str:
    """Strip a wrapping markdown code fence from a JSON payload.

    OpenAI-compatible models served via Ollama/llama.cpp etc. frequently wrap their
    output in a ```json … ``` fence even when a json_schema/json_object response_format
    is requested, which breaks a bare ``json.loads``. No-op when there is no fence.
    """
    stripped = text.strip()
    if stripped.startswith('```'):
        stripped = re.sub(r'^```[a-zA-Z0-9_-]*[ \t]*\r?\n?', '', stripped)
        stripped = re.sub(r'\r?\n?```[ \t]*$', '', stripped)
    return stripped.strip()

def apply_llm_client_patch() -> bool:
    """
    Patch OpenAIGenericClient._generate_response 以支持 reasoning 字段回退

    问题：GLM-V5-Beta 等模型将实际内容放在 reasoning 字段，content 返回 null。
    原始代码只读 content，导致 EmptyResponseError → tenacity 重试4次全部失败。

    Patch 策略：
    - content 为空时依次回退读取 reasoning_content / reasoning 字段
    - 保持原始函数签名和异常处理逻辑不变

    环境变量：
    - GRAPHITI_DISABLE_PATCH=1  禁用此 patch
    """
    global _llm_patch_applied
    print(f"DEBUG graphiti message  111")
    logger.info("DEBUG graphiti message  111")
    if _llm_patch_applied:
        logger.info("LLM client patch 已应用，跳过")
        return True

    if os.environ.get('GRAPHITI_DISABLE_PATCH', '').lower() in ('1', 'true', 'yes'):
        logger.info("LLM client patch 已通过 GRAPHITI_DISABLE_PATCH 禁用")
        return False

    try:
        import openai
        from graphiti_core.llm_client.openai_generic_client import (
            OpenAIGenericClient,
            DEFAULT_MODEL,
        )
        from graphiti_core.llm_client.config import DEFAULT_MAX_TOKENS, ModelSize
        from graphiti_core.llm_client.errors import EmptyResponseError, RateLimitError

        original_generate_response = OpenAIGenericClient._generate_response

        @functools.wraps(original_generate_response)
        async def patched_generate_response(
            self,
            messages,
            response_model=None,
            max_tokens=DEFAULT_MAX_TOKENS,
            model_size=ModelSize.medium,
        ):
            openai_messages = []
            print(f"DEBUG graphiti message  222")
            logger.info("DEBUG graphiti message  222")
            for m in messages:
                m.content = self._clean_input(m.content)
                if m.role == 'user':
                    openai_messages.append({'role': 'user', 'content': m.content})
                elif m.role == 'system':
                    openai_messages.append({'role': 'system', 'content': m.content})
            try:
                # 大模型仅支持 json_object，需把 response_model 的 schema 注入 prompt 让 LLM 知道期望结构
                if response_model is not None:
                    schema = response_model.model_json_schema()
                    schema_hint = f"\n\n请严格按照以下JSON Schema返回，只返回JSON对象，不要返回数组：\n{json.dumps(schema, ensure_ascii=False)}"
                    if openai_messages and openai_messages[-1]['role'] == 'user':
                        openai_messages[-1]['content'] += schema_hint
                    else:
                        openai_messages.append({'role': 'system', 'content': schema_hint.strip()})

                # 大模型仅支持 json_object，统一用此格式
                request_params = {
                    'model': self.model or DEFAULT_MODEL,
                    'messages': openai_messages,
                    'temperature': self.temperature,
                    'max_tokens': max_tokens,
                    'stream': True,
                    'response_format': {'type': 'json_object'},
                }
                print(f"DEBUG graphiti message: {openai_messages}")
                logger.info(f"LLM请求参数: {json.dumps({k: v for k, v in request_params.items() if k != 'messages'}, ensure_ascii=False)}")
                response = await self.client.chat.completions.create(**request_params)

                # 流式响应：逐块累积 content，遇到 data: [DONE] 终止
                result = ''
                async for chunk in response:
                    if chunk.choices is None:
                        error_msg = getattr(chunk, 'error_msg', '') or getattr(chunk, 'error', '')
                        raise RuntimeError(f"LLM API 返回异常: {error_msg}")
                    if chunk.choices and chunk.choices[0].delta:
                        delta = chunk.choices[0].delta
                        if delta.content:
                            result += delta.content
                print(f"DEBUG LLM响应: {result}")
                if not result:
                    raise EmptyResponseError('LLM returned an empty response')

                parsed = json.loads(_strip_code_fences(result))

                # 大模型只返回 json_object，需手动校验并强制转换为 response_model 结构
                print(f"DEBUG response_model: {response_model}")
                if response_model is not None:
                    # LLM 可能返回 list 而非 dict，需包装成模型期望的结构
                    if isinstance(parsed, list):
                        for field_name, field_info in response_model.model_fields.items():
                            origin = getattr(field_info.annotation, '__origin__', None)
                            if origin is list:
                                parsed = {field_name: parsed}
                                break
                    validated = response_model.model_validate(parsed)
                    print(f"DEBUG parsed: {parsed}")
                    return validated.model_dump()

                print(f"DEBUG parsed: {parsed}")
                return parsed
            except openai.RateLimitError as e:
                raise RateLimitError from e
            except Exception as e:
                logger.error(f'11 Error in generating LLM response: {e}')
                raise

        OpenAIGenericClient._generate_response = patched_generate_response
        _llm_patch_applied = True
        logger.info("LLM client reasoning 字段 patch 应用成功")
        return True

    except ImportError as e:
        logger.warning(f"无法导入 graphiti_core.llm_client: {e}")
        return False
    except Exception as e:
        logger.error(f"应用 LLM client patch 失败: {e}")
        return False
