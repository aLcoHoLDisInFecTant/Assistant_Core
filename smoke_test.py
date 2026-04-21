from __future__ import annotations

import os
import sys

from dotenv import find_dotenv, load_dotenv
from openai import OpenAI


def main() -> int:
    env_path = find_dotenv(usecwd=True)
    if env_path:
        load_dotenv(env_path, override=False)

    base_url = os.getenv("OPENAI_BASE_URL")
    api_key = os.getenv("OPENAI_API_KEY")
    if not base_url or not api_key:
        print("Missing OPENAI_BASE_URL or OPENAI_API_KEY. Put them in ZerolanDesktopAssistantCore/.env")
        return 2

    client = OpenAI(api_key=api_key, base_url=base_url)

    model = os.getenv("LLM_MODEL") or "gpt-4o-mini"
    try:
        models = [m.id for m in client.models.list().data]
        if model not in models and models:
            model = models[0]
    except Exception:
        pass

    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Reply with OK only."}],
        temperature=0,
    )

    text = (resp.choices[0].message.content or "").strip()
    print("base_url:", base_url)
    print("model:", model)
    print("reply:", text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
