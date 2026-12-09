import json

import httpx

from halo.llm.base import OpenAILLM, to_openai_messages


def test_message_conversion_handles_tools_and_images():
    msgs = [
        {"role": "user", "content": "slept 5h"},
        {"role": "assistant", "content": [{"type": "text", "text": "ok"},
                                          {"type": "tool_use", "id": "t1", "name": "log_day", "input": {"date": "2026-12-09"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "{'ok': True}"}]},
        {"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAA"}},
                                     {"type": "text", "text": "what is this"}]},
    ]
    out = to_openai_messages("sys", msgs)
    assert out[0] == {"role": "system", "content": "sys"}
    assert out[2]["tool_calls"][0]["function"]["name"] == "log_day"
    assert out[3] == {"role": "tool", "tool_call_id": "t1", "content": "{'ok': True}"}
    assert out[4]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_openai_response_becomes_tool_use_with_usage():
    seen = {}

    def handler(req: httpx.Request):
        seen["body"] = json.loads(req.content)
        seen["auth"] = req.headers["authorization"]
        return httpx.Response(200, json={"model": "gpt-4o-mini", "usage": {"prompt_tokens": 120, "completion_tokens": 30},
            "choices": [{"message": {"content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "log_day", "arguments": "{\"date\": \"2026-12-09\", \"sleep_hrs\": 5}"}}]}}]})

    llm = OpenAILLM(api_key="sk-test", model="gpt-4o-mini", client=httpx.Client(transport=httpx.MockTransport(handler)))
    r = llm.create(system="s", messages=[{"role": "user", "content": "hi"}],
                   tools=[{"name": "log_day", "description": "d", "input_schema": {"type": "object"}}])
    assert seen["auth"] == "Bearer sk-test" and seen["body"]["tools"][0]["function"]["name"] == "log_day"
    assert r["stop_reason"] == "tool_use" and r["content"][0]["input"]["sleep_hrs"] == 5
    assert r["usage"] == {"input_tokens": 120, "output_tokens": 30}
