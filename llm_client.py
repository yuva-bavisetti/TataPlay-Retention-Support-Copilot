"""Small chat client with a bounded retry budget for rate limits."""
import os
import time
import warnings
from collections import Counter

import mock_llm

BASE_DELAY = 0.05
stats = Counter()


def reset_run():
    """Start a fresh offline demonstration and clear its transport counters."""
    if os.environ.get("LLM_MODE") == "live":
        raise RuntimeError("Offline evaluation requires LLM_MODE=mock.")
    mock_llm.reset()
    stats.clear()


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Return reply text, retrying HTTP 429 up to three times."""
    post = mock_llm.post
    token = "offline-placeholder"
    if os.environ.get("LLM_MODE") == "live":
        import requests
        post = requests.post
        token = os.environ.get("OPENROUTER_API_KEY")
        if not token:
            raise RuntimeError("Live mode requires OPENROUTER_API_KEY.")

    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    payload = {"model": "openai/gpt-4o-mini", "messages": messages,
               "temperature": temperature, "max_tokens": max_tokens}
    for attempt in range(4):
        stats["posts"] += 1
        response = post(mock_llm.URL, headers=headers, json=payload, timeout=30)
        if response.status_code == 200:
            stats["recovered"] += attempt
            choice = response.json()["choices"][0]
            if choice["finish_reason"] == "length":
                warnings.warn("finish_reason=length: the reply was truncated.", stacklevel=2)
            return choice["message"]["content"]
        if response.status_code != 429 or attempt == 3:
            raise RuntimeError(f"Chat request failed with HTTP {response.status_code} after {attempt + 1} attempt(s).")
        time.sleep(BASE_DELAY * 2**attempt)


def chat(prompt_value):
    """Translate LangChain roles to the API roles and return the reply."""
    roles = {"system": "system", "human": "user", "ai": "assistant"}
    messages = [{"role": roles[m.type], "content": m.content} for m in prompt_value.to_messages()]
    return call_llm(messages)


def demonstrations():
    """Exercise rejected requests, truncation, explicit memory and rate limits."""
    reset_run()
    print("Missing authorization:", mock_llm.post(mock_llm.URL).status_code)
    reset_run()
    print("Wrong URL:", mock_llm.post("offline-invalid-url").status_code)
    reset_run()
    question = [{"role": "user", "content": "What is my name?"}]
    print("Capped reply:", call_llm(question, max_tokens=3))
    reset_run()
    print("Question alone:", call_llm(question))
    reset_run()
    history = [{"role": "user", "content": "My name is Asha."},
               {"role": "assistant", "content": "Hello, Asha."}]
    print("With previous turns:", call_llm(history + question))
    reset_run()
    for _ in range(30):
        call_llm(question)
    print("30 successful calls:", dict(stats))
