# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Tokenizer / chat template / multimodal preprocessing using mistral-common."""
from __future__ import annotations

import base64
import io
import codecs
import json
import urllib.request
from pathlib import Path

from PIL import Image

try:
    from mistral_common.protocol.instruct.messages import (
        AssistantMessage,
        ImageChunk,
        SystemMessage,
        TextChunk,
        ThinkChunk,
        ToolMessage,
        UserMessage,
    )
    from mistral_common.protocol.instruct.request import (
        ChatCompletionRequest,
        JsonSchema,
        ResponseFormat,
        ResponseFormats,
    )
    from mistral_common.protocol.instruct.tool_calls import (
        Function,
        FunctionCall,
        Tool,
        ToolCall,
    )
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
except Exception as _e:  # pragma: no cover
    MistralTokenizer = None
    SpecialTokenPolicy = None
    _MC_IMPORT_ERROR = _e

EOS_ID = 2


def _load_image(url: str) -> Image.Image:
    if isinstance(url, Image.Image):
        return url
    if url.startswith("data:"):
        _, _, b64 = url.partition(",")
        data = base64.b64decode(b64)
        return Image.open(io.BytesIO(data))
    if url.startswith("file://"):
        return Image.open(url[len("file://"):])
    if url.startswith("http://") or url.startswith("https://"):
        req = urllib.request.Request(url, headers={"User-Agent": "chonkmlx/0.1"})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = r.read()
        return Image.open(io.BytesIO(data))
    return Image.open(url)


def _to_chunks(content):
    if content is None:
        return None
    if isinstance(content, str):
        return content
    chunks = []
    for part in content:
        if isinstance(part, str):
            chunks.append(TextChunk(text=part))
            continue
        ptype = part.get("type")
        if ptype == "text":
            chunks.append(TextChunk(text=part.get("text", "")))
        elif ptype in ("image_url", "image"):
            url = part.get("image_url", {}).get("url") if ptype == "image_url" else part.get("image")
            if isinstance(url, dict):
                url = url.get("url")
            img = _load_image(url)
            chunks.append(ImageChunk(image=img))
        elif ptype == "thinking":
            chunks.append(ThinkChunk(thinking=part.get("thinking", ""),
                                     closed=part.get("closed", True)))
        else:
            raise ValueError(f"Unsupported content part type: {ptype}")
    return chunks


def _convert_messages(messages: list[dict], preserve_reasoning: bool = True):
    out = []
    for m in messages:
        role = m.get("role")
        content = m.get("content")
        if role == "system":
            out.append(SystemMessage(content=_to_chunks(content) or ""))
        elif role == "user":
            out.append(UserMessage(content=_to_chunks(content) if content is not None else ""))
        elif role == "assistant":
            chunks = None
            reasoning = None
            if preserve_reasoning:
                reasoning = m.get("reasoning_content") or m.get("reasoning")
            if reasoning:
                chunks = [ThinkChunk(thinking=reasoning, closed=True)]
                if content:
                    c = _to_chunks(content)
                    chunks += [TextChunk(text=c)] if isinstance(c, str) else c
            elif content is not None:
                chunks = _to_chunks(content)
            tool_calls = None
            if m.get("tool_calls"):
                tool_calls = []
                for tc in m["tool_calls"]:
                    fn = tc.get("function", {})
                    args = fn.get("arguments", "{}")
                    if not isinstance(args, str):
                        args = json.dumps(args)
                    tool_calls.append(ToolCall(
                        id=tc.get("id", "null"),
                        function=FunctionCall(name=fn.get("name", ""), arguments=args),
                    ))
            out.append(AssistantMessage(content=chunks, tool_calls=tool_calls))
        elif role == "tool":
            text = content if isinstance(content, str) else json.dumps(content)
            out.append(ToolMessage(
                content=text,
                tool_call_id=m.get("tool_call_id"),
                name=m.get("name"),
            ))
        else:
            raise ValueError(f"Unsupported role: {role}")
    return out


def _convert_tools(tools):
    if not tools:
        return None
    res = []
    for t in tools:
        if t.get("type", "function") != "function":
            raise ValueError("Only function tools are supported")
        fn = t.get("function", {})
        res.append(Tool(function=Function(
            name=fn.get("name", ""),
            description=fn.get("description", "") or "",
            parameters=fn.get("parameters", {"type": "object", "properties": {}}),
        )))
    return res


def _convert_response_format(rf):
    if not rf:
        return None
    t = rf.get("type")
    if t == "json_object":
        return ResponseFormat(type=ResponseFormats.json_object)
    if t == "json_schema":
        js = rf.get("json_schema", {})
        schema = js.get("schema", js)
        return ResponseFormat(
            type=ResponseFormats.json_schema,
            json_schema=JsonSchema(
                name=js.get("name", "response"),
                description=js.get("description"),
                schema=schema,
                strict=js.get("strict", False),
            ),
        )
    return None


EFFORT_MAP = {
    "low": "low", "minimal": "low",
    "high": "high", "medium": "high", "xhigh": "high",
    "max": "max",
}


class Tokenizer:
    def __init__(self, tekken_path: str | Path, preserve_reasoning: bool = True):
        if MistralTokenizer is None:
            raise ImportError(f"mistral_common is required: {_MC_IMPORT_ERROR}")
        self.tok = MistralTokenizer.from_file(str(tekken_path))
        self.inner = self.tok.instruct_tokenizer.tokenizer
        self.eos_id = EOS_ID
        self.bos_id = 1
        self.preserve_reasoning = bool(preserve_reasoning)

    @property
    def image_token_id(self) -> int:
        return self.inner.get_special_token("[IMG]")

    def encode_text(self, text: str, bos: bool = True, eos: bool = False) -> list[int]:
        return self.inner.encode(text, bos=bos, eos=eos)

    def encode_chat(self, messages: list[dict], tools=None, reasoning_effort=None,
                    response_format=None, truncate_len=None,
                    preserve_reasoning: bool | None = None):
        if preserve_reasoning is None:
            preserve_reasoning = self.preserve_reasoning
        req = ChatCompletionRequest(
            messages=_convert_messages(messages, preserve_reasoning=preserve_reasoning),
            tools=_convert_tools(tools),
            response_format=_convert_response_format(response_format) or ResponseFormat(),
            reasoning_effort=EFFORT_MAP.get(reasoning_effort, reasoning_effort),
            truncate_for_context_length=truncate_len is not None,
        )
        out = self.tok.encode_chat_completion(req, max_model_input_len=truncate_len)
        images = list(out.images) if getattr(out, "images", None) else []
        return list(out.tokens), images

    def decode(self, tokens: list[int], clean: bool = False) -> str:
        pol = SpecialTokenPolicy.IGNORE if clean else SpecialTokenPolicy.KEEP
        return self.tok.decode(tokens, special_token_policy=pol)

    def incremental_decoder(self, clean: bool = False) -> IncrementalDecoder:
        return IncrementalDecoder(self, clean=clean)


class IncrementalDecoder:
    """Incremental equivalent of Tokenizer.decode for generated token streams.

    Uses tiktoken raw byte decoding for regular tokens plus a streaming UTF-8
    decoder, and handles special tokens with the same KEEP/IGNORE boundary
    semantics as Tekkenizer._decode_all. Avoids re-decoding the whole prefix on
    every streaming token.
    """

    def __init__(self, tokenizer: "Tokenizer", clean: bool = False):
        self.tokenizer = tokenizer
        self.inner = tokenizer.inner
        self.clean = bool(clean)
        self.n_special = int(self.inner._num_special_tokens)
        self._dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.text = ""

    def _reset_decoder(self):
        self._dec = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def add(self, token_id: int) -> str:
        token_id = int(token_id)
        if token_id < self.n_special:
            # Full decode separates special and regular token groups; flush
            # incomplete regular bytes at the group boundary.
            tail = self._dec.decode(b"", final=True)
            self._reset_decoder()
            if self.clean:
                piece = tail
            else:
                try:
                    info = self.inner._all_special_tokens[token_id]
                    special = info["token_str"]
                except (KeyError, TypeError):
                    special = self.tokenizer.tok.decode(
                        [token_id],
                        special_token_policy=SpecialTokenPolicy.KEEP,
                    )
                piece = tail + special
        else:
            regular = token_id - self.n_special
            raw = self.inner._model.decode_bytes([regular])
            piece = self._dec.decode(raw, final=False)
        self.text += piece
        return self.text

    def finish(self) -> str:
        tail = self._dec.decode(b"", final=True)
        self._reset_decoder()
        self.text += tail
        return self.text
