from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from ora import config
from ora.schema import LLMResult


def _strip_markdown_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def _is_cacheable_json_content(raw_content: str) -> bool:
    cleaned = _strip_markdown_fences(raw_content)
    if not cleaned:
        return False
    try:
        parsed = json.loads(cleaned)
    except (ValueError, TypeError):
        return False
    return isinstance(parsed, dict)


def generate_cache_key(
    provider: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    options: dict[str, Any] | None = None,
    cache_version: int | None = None,
) -> str:
    version = config.CACHE_VERSION if cache_version is None else cache_version
    key_payload = {
        "cache_version": version,
        "provider": provider.strip().lower(),
        "model": model.strip(),
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "options": options or {},
    }
    canonical_json = json.dumps(
        key_payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def get_cache_path(
    provider: str,
    cache_key: str,
    cache_dir: Path | None = None,
) -> Path:
    base_dir = config.CACHE_DIR if cache_dir is None else cache_dir
    safe_provider = provider.strip().lower()
    return base_dir / safe_provider / f"{cache_key}.json"


def load_cached_response(
    provider: str,
    cache_key: str,
    cache_dir: Path | None = None,
    cache_version: int | None = None,
) -> LLMResult | None:
    expected_version = config.CACHE_VERSION if cache_version is None else cache_version
    cache_path = get_cache_path(provider=provider, cache_key=cache_key, cache_dir=cache_dir)
    if not cache_path.is_file():
        return None

    try:
        raw_text = cache_path.read_text(encoding="utf-8")
        entry = json.loads(raw_text)
    except (OSError, ValueError):
        return None

    if not isinstance(entry, dict):
        return None
    if entry.get("cache_version") != expected_version:
        return None
    if entry.get("cache_key") != cache_key:
        return None
    if str(entry.get("provider", "")).strip().lower() != provider.strip().lower():
        return None
    if entry.get("success") is not True:
        return None

    content = entry.get("content")
    if not isinstance(content, str) or not _is_cacheable_json_content(content):
        return None

    try:
        return LLMResult(
            content=content,
            provider=str(entry["provider"]),
            model=str(entry["model"]),
            latency_seconds=float(entry["latency_seconds"]),
            rate_limit_wait_seconds=float(entry.get("rate_limit_wait_seconds", 0.0)),
            request_count=int(entry.get("request_count", 1)),
            input_tokens=entry.get("input_tokens"),
            output_tokens=entry.get("output_tokens"),
            success=True,
            error=None,
            cache_hit=True,
            cache_lookup_seconds=0.0,
        )
    except Exception:
        return None


def save_cached_response(
    cache_key: str,
    result: LLMResult,
    cache_dir: Path | None = None,
    cache_version: int | None = None,
) -> Path | None:
    if not result.success or result.content is None or not _is_cacheable_json_content(result.content):
        return None

    version = config.CACHE_VERSION if cache_version is None else cache_version
    cache_path = get_cache_path(
        provider=result.provider,
        cache_key=cache_key,
        cache_dir=cache_dir,
    )

    entry = {
        "cache_key": cache_key,
        "cache_version": version,
        "provider": result.provider,
        "model": result.model,
        "content": result.content,
        "latency_seconds": result.latency_seconds,
        "rate_limit_wait_seconds": result.rate_limit_wait_seconds,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "request_count": result.request_count,
        "success": True,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    serialized = json.dumps(entry, indent=2, ensure_ascii=False)

    tmp_path: Path | None = None
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=cache_path.parent,
            prefix=f".{cache_key[:12]}_",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_file.write(serialized)
            tmp_path = Path(tmp_file.name)

        os.replace(tmp_path, cache_path)
        return cache_path
    except OSError:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        return None