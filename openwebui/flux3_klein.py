"""
title: FLUX.3 Klein OpenAI-Compatible Pipe Function for Image Generation and Editing.
author: bgeneto
author_url: https://github.com/bgeneto/flux3-klein
funding_url: https://github.com/bgeneto/flux3-klein
modified: 2026-12-31
version: 1.0.0
license: MIT
requirements: pydantic, aiohttp
environment_variables: FLUX3_KLEIN_API_BASE_URL, FLUX3_KLEIN_API_KEY, FLUX3_KLEIN_MODEL_ID, FLUX3_KLEIN_IMAGE_SIZE, FLUX3_KLEIN_EDIT_SIZE, FLUX3_KLEIN_NUM_IMAGES, FLUX3_KLEIN_QUALITY, FLUX3_KLEIN_OUTPUT_FORMAT, FLUX3_KLEIN_OUTPUT_COMPRESSION, FLUX3_KLEIN_REQUEST_TIMEOUT_SECONDS
"""

import asyncio
import json
import logging
import os
import time
from typing import Any, Awaitable, Callable, Dict, List, Literal, Optional

import aiohttp
from pydantic import BaseModel, Field, ValidationError

try:
    from open_webui.utils.misc import get_last_user_message
except ImportError:
    from chat_webui.utils.misc import get_last_user_message


logger = logging.getLogger(__name__)

ENV_PREFIX = "FLUX3_KLEIN_"  # keeps these apart from the variables of other image pipes
MAX_SEED = 2**53 - 1

EventEmitter = Optional[Callable[[Dict[str, Any]], Awaitable[None]]]


class Pipe:
    """Open WebUI pipe for FLUX.3 Klein: text to image, or editing of attached images."""

    class Valves(BaseModel):
        """Runtime configuration for the image endpoint."""

        API_BASE_URL: str = Field(
            default="http://host.docker.internal:8368/v1",
            description="Base URL of the flux3-klein API, ending in /v1.",
        )
        API_KEY: str = Field(
            default="",
            description="API_KEY from the .env of the flux3-klein server.",
        )
        MODEL_ID: str = Field(
            default="flux3-klein",
            description="Model identifier sent to the endpoint.",
        )
        IMAGE_SIZE: str = Field(
            default="1024x1024",
            description="Size of generated images: WIDTHxHEIGHT, multiples of 16 from 256, up to 1536x1024 pixels in total (server's MAX_PIXELS).",
        )
        EDIT_SIZE: str = Field(
            default="auto",
            description="Size of edited images; auto follows the first attached image.",
        )
        NUM_IMAGES: int = Field(
            default=1,
            ge=1,
            le=10,
            description="Images per request, made one after the other.",
        )
        QUALITY: Literal["auto", "low", "medium", "high"] = Field(
            default="auto",
            description="low is fastest; high computes every one of the 16 steps.",
        )
        OUTPUT_FORMAT: Literal["webp", "jpeg", "png"] = Field(
            default="webp",
            description="Image format. png is lossless and makes chats much larger.",
        )
        OUTPUT_COMPRESSION: int = Field(
            default=92,
            ge=0,
            le=100,
            description="webp and jpeg quality (0-100).",
        )
        REQUEST_TIMEOUT_SECONDS: int = Field(
            default=600,
            ge=1,
            le=3600,
            description="Total time allowed, including waiting for a busy GPU.",
        )

    def __init__(self):
        self.type = "pipe"
        self.id = "flux3_klein"
        self.name = "FLUX.3 Klein"
        self.valves = self.valves_from_env()

    def valves_from_env(self) -> "Pipe.Valves":
        """Defaults overridden by FLUX3_KLEIN_* variables; invalid ones are ignored."""
        values: Dict[str, Any] = {}
        for name in self.Valves.model_fields:
            value = os.getenv(ENV_PREFIX + name)
            if not value:
                continue
            try:
                self.Valves(**{name: value})
                values[name] = value
            except ValidationError:
                logger.warning("Ignoring invalid %s%s", ENV_PREFIX, name)
        return self.Valves(**values)

    def base_url(self) -> str:
        url = self.valves.API_BASE_URL.strip().rstrip("/")
        for suffix in ("/images/generations", "/images/edits"):  # a full endpoint works too
            url = url.removesuffix(suffix)
        return url

    def attached_images(self, messages: List[Dict[str, Any]]) -> List[str]:
        """Images in the last user message. Open WebUI has already made them data URLs."""
        for message in reversed(messages):
            if message.get("role") != "user":
                continue
            content = message.get("content")
            if not isinstance(content, list):
                return []
            urls = []
            for part in content:
                if not isinstance(part, dict) or part.get("type") != "image_url":
                    continue
                image = part.get("image_url")
                url = image.get("url") if isinstance(image, dict) else image
                if isinstance(url, str) and url:
                    urls.append(url)
            return urls
        return []

    def build_payload(
        self, body: Dict[str, Any], prompt: str, images: List[str]
    ) -> Dict[str, Any]:
        """Only fields the endpoint knows: it answers 400 to any other."""
        valves = self.valves
        payload: Dict[str, Any] = {
            "model": valves.MODEL_ID.strip() or "flux3-klein",
            "prompt": prompt,
            "n": body.get("n") or valves.NUM_IMAGES,
            "size": body.get("size") or (valves.EDIT_SIZE if images else valves.IMAGE_SIZE),
            "quality": body.get("quality") or valves.QUALITY,
            "output_format": body.get("output_format") or valves.OUTPUT_FORMAT,
        }
        if payload["output_format"] != "png":
            payload["output_compression"] = valves.OUTPUT_COMPRESSION
        # "Seed" in the advanced parameters of the chat or model. Negative means random.
        try:
            seed = int(body.get("seed"))
        except (TypeError, ValueError):
            seed = -1
        if 0 <= seed <= MAX_SEED:
            payload["seed"] = seed
        if images:
            payload["images"] = [{"image_url": url} for url in images]
        return payload

    def error_message(self, status: int, text: str) -> str:
        if status == 401:
            return "Authentication failed: check API_KEY in the function's valves."
        try:
            return json.loads(text)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            return f"the endpoint answered HTTP {status}: {text[:200]}"

    async def request_images(
        self, path: str, payload: Dict[str, Any], notify: Callable[[str], Awaitable[None]]
    ) -> List[str]:
        """Post the request, waiting while the GPU is busy, and return data URLs."""
        limit = self.valves.REQUEST_TIMEOUT_SECONDS
        deadline = time.monotonic() + limit
        headers = {}
        if self.valves.API_KEY.strip():
            headers["Authorization"] = f"Bearer {self.valves.API_KEY.strip()}"

        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None, connect=15)
        ) as session, asyncio.timeout(limit):
            while True:
                async with session.post(
                    self.base_url() + path, headers=headers, json=payload
                ) as response:
                    if response.status == 200:
                        data = (await response.json())["data"]
                        break
                    error = self.error_message(response.status, await response.text())
                    if response.status != 429 or deadline - time.monotonic() < 3:
                        raise ValueError(error)
                await notify("GPU busy, waiting for my turn...")
                await asyncio.sleep(2)

        mime = f"image/{payload['output_format']}"
        return [f"data:{mime};base64,{item['b64_json']}" for item in data]

    async def pipe(
        self,
        body: Dict[str, Any],
        __event_emitter__: EventEmitter = None,
        __task__: Optional[str] = None,
    ) -> str:
        """Main entry point for the Open WebUI pipe function."""
        # Titles, tags and follow-ups are also asked of the chat's model.
        if __task__:
            return ""

        messages = body.get("messages") or []
        prompt = body.get("prompt") or get_last_user_message(messages)
        if not isinstance(prompt, str) or not prompt.strip():
            return "Error: No prompt provided."
        if not self.base_url():
            return "Error: API_BASE_URL is not configured."

        async def notify(text: str, done: bool = False) -> None:
            if __event_emitter__:
                await __event_emitter__(
                    {"type": "status", "data": {"description": text, "done": done}}
                )

        images = self.attached_images(messages)
        payload = self.build_payload(body, prompt.strip(), images)
        start = time.monotonic()
        await notify("Editing image..." if images else "Generating image...")
        try:
            results = await self.request_images(
                "/images/edits" if images else "/images/generations", payload, notify
            )
        except aiohttp.ClientError as exc:  # includes connection timeouts
            error = f"cannot reach {self.base_url()}: {exc}"
        except TimeoutError:
            error = f"no answer within {self.valves.REQUEST_TIMEOUT_SECONDS} seconds."
        except ValueError as exc:
            error = str(exc)
        except Exception as exc:
            logger.exception("Unexpected FLUX.3 Klein error")
            error = f"unexpected failure: {type(exc).__name__}"
        else:
            await notify(f"Done in {time.monotonic() - start:.1f} s", done=True)
            return "\n\n".join(f"![FLUX.3 Klein]({url})" for url in results)

        logger.error("FLUX.3 Klein request failed: %s", error)
        await notify("Failed", done=True)
        return f"Error: {error}"
