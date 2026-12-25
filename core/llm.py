import base64
import json
import os
import ssl
from pathlib import Path
from typing import Annotated, TypedDict

import cv2
import numpy as np
import openai
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ValidationError

from core.state import add_tokens

ROOT = Path(__file__).parent.parent
MAX_TOKENS = 8_000
MAX_ATTEMPTS = 3
CUT_OFF = "the answer was cut off before its end"
WHOLE_ANSWER = "with the complete corrected JSON object only"


class Question(TypedDict, total=False):
    schema: type[BaseModel]
    context: dict
    messages: list[dict]
    attempts: int
    error: str
    answer: BaseModel | None
    tokens: Annotated[list[int], add_tokens]


def no_duplicates(pairs: list[tuple]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        keys = [key for key, _ in pairs]
        raise ValueError(f"the same key is used twice in one object: {sorted({k for k in keys if keys.count(k) > 1})}")
    return result


def generate(state: Question) -> Question:
    text, finish, usage = "", None, None
    stream = client().chat.completions.create(
        model=model_name(),
        max_tokens=state["context"].get("limit", MAX_TOKENS),
        temperature=0,
        reasoning_effort="none",
        stream=True,
        stream_options={"include_usage": True},
        messages=state["messages"],
    )
    for chunk in stream:
        usage = chunk.usage or usage
        if chunk.choices:
            text += chunk.choices[0].delta.content or ""
            finish = chunk.choices[0].finish_reason or finish
    return {
        "messages": [*state["messages"], {"role": "assistant", "content": text}],
        "attempts": state.get("attempts", 0) + 1,
        "error": "" if finish == "stop" else CUT_OFF,
        "tokens": [usage.prompt_tokens, usage.completion_tokens] if usage else [0, 0],
    }


def check(state: Question) -> Question:
    text = state["messages"][-1]["content"]
    error = state["error"]
    context = {**state["context"], "attempt": state["attempts"], "last_attempt": state["attempts"] >= MAX_ATTEMPTS}
    again = WHOLE_ANSWER
    if not error:
        try:
            data = json.loads(text[text.find("{"):text.rfind("}") + 1], strict=False, object_pairs_hook=no_duplicates)
            return {"answer": state["schema"].model_validate(data, context=context)}
        except ValidationError as problem:
            error = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in problem.errors()[:5])
            if describe := getattr(state["schema"], "correction", None):
                again = describe(context) or WHOLE_ANSWER
        except ValueError as problem:
            error = str(problem)
    retry = {"role": "user", "content": f"This answer is not valid: {error}. Look at the source again and reply {again}."}
    return {"answer": None, "error": error, "messages": [*state["messages"], retry]}


def after_check(state: Question) -> str:
    too_long = state["error"] == CUT_OFF and state["context"].get("divisible")
    return END if state["answer"] is not None or too_long or state["attempts"] >= MAX_ATTEMPTS else "generate"


_ask = StateGraph(Question)
_ask.add_node(generate)
_ask.add_node(check)
_ask.add_edge(START, "generate")
_ask.add_edge("generate", "check")
_ask.add_conditional_edges("check", after_check, ["generate", END])
ask_graph = _ask.compile(checkpointer=False)


class ModelError(Exception):
    pass


class TooLong(ModelError):
    pass


def ask(schema: type[BaseModel], prompt: str, *images: np.ndarray, **context):
    content: list[dict] = []
    for image in images:
        jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
        url = "data:image/jpeg;base64," + base64.standard_b64encode(jpeg).decode()
        content.append({"type": "image_url", "image_url": {"url": url}})
    content.append({"type": "text", "text": prompt})
    try:
        result = ask_graph.invoke(
            {"schema": schema, "context": context, "messages": [{"role": "user", "content": content}]}
        )
    except openai.AuthenticationError as error:
        raise ModelError("Сервер LLM не прийняв ключ. Перевірте LLM_API_KEY у .env.") from error
    except openai.APITimeoutError as error:
        raise ModelError("Сервер LLM не відповів вчасно.") from error
    except openai.APIConnectionError as error:
        raise ModelError(f"Немає з'єднання із сервером LLM: {base_url()}") from error
    except openai.APIError as error:
        raise ModelError(f"Помилка сервера LLM: {error.message}") from error
    if result["answer"] is None and result["error"] == CUT_OFF:
        raise TooLong("Відповідь моделі задовга і обірвалася.")
    if result["answer"] is None:
        raise ModelError(f"Модель {MAX_ATTEMPTS} рази дала некоректну відповідь ({result['error']}).")
    return result["answer"], result["tokens"]


_client: openai.OpenAI | None = None


def base_url() -> str:
    return os.environ.get("LLM_BASE_URL", "").strip()


def model_name() -> str:
    return os.environ.get("LLM_MODEL", "").strip() or "strata"


def client() -> openai.OpenAI:
    global _client
    if _client is None:
        certificate = os.environ.get("LLM_CA_CERT", "").strip()
        verify = ssl.create_default_context(cafile=ROOT / certificate) if certificate else True
        _client = openai.OpenAI(
            base_url=base_url(),
            api_key=os.environ.get("LLM_API_KEY", "").strip() or "none",
            http_client=openai.DefaultHttpxClient(verify=verify),
        )
    return _client


def load() -> int | None:
    try:
        status = client().with_options(timeout=5, max_retries=0).get("/status", cast_to=object)
        return status["activity"]["in_flight"]
    except (openai.OpenAIError, KeyError, TypeError):
        return None
