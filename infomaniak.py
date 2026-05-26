import os
import requests
import math
import json
from dotenv import load_dotenv
load_dotenv()

INFOMANIAK_API_KEY = os.getenv("INFOMANIAK_API_KEY")
PRODUCT_ID = os.getenv("PRODUCT_ID")
HEADERS = {
    "Authorization": f"Bearer {INFOMANIAK_API_KEY}",
    "Content-Type": "application/json"
}

SMALL_MODEL = "mistral24b"
LARGE_MODEL = "llama3"

def is_non_informative(text: str) -> bool:
    if not text or not text.strip():
        return True
    stripped = text.strip().lower()
    non_info_phrases = ["i don't know", "i cannot", "sorry", "no information", "as an ai"]
    return any(phrase in stripped for phrase in non_info_phrases)

def extract_assistant_content(resp):
    try:
        return resp["choices"][0]["message"]["content"]
    except:
        return None

def call_infomaniak(model: str, messages: list, logprobs: bool = False, max_tokens: int = 256):
    url = f"https://api.infomaniak.com/1/ai/{PRODUCT_ID}/openai/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.7,
    }
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 2

    
    with requests.post(url, headers=HEADERS, json=payload) as r:
        if r.status_code != 200:
            print(" Payload Sent:")
            print(json.dumps(payload, indent=2))
            print(" Infomaniak Error Response:")
            print(r.text)
            r.raise_for_status()
        return r.json()


def combined_query(prompt_text: str, lang: str = "EN"):
    system_prompt = f"""
    You are given two responses generated from different sources for the same user query. Follow these rules strictly:

    1. If both responses are similar or overlapping, synthesize and summarize them into one concise answer. Do not say there's nothing to merge.
    2. If one response contains an error or is unhelpful while the other provides a valid answer, ignore the erroneous one and generate the answer from the correct one.
    3. Your final answer must directly address the user's query only—avoid any extra information or commentary.
    4. - Do **not repeat** the user's question in your response.
    """.strip()

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt_text}
    ]

    small_resp = call_infomaniak(LARGE_MODEL, messages, logprobs=True)
    small_text = extract_assistant_content(small_resp)

    avg_logprob, avg_top2_gap = None, None
    try:
        logprobs_data = small_resp["choices"][0].get("logprobs")

        if logprobs_data:
            token_logprobs = logprobs_data.get("token_logprobs")
            top_logprobs_list = logprobs_data.get("top_logprobs")

            if token_logprobs:
                avg_logprob = sum(token_logprobs) / len(token_logprobs)

            if top_logprobs_list:
                gaps = []
                for top_probs in top_logprobs_list:
                    vals = sorted(top_probs.values(), reverse=True)
                    if len(vals) >= 2:
                        gaps.append(math.exp(vals[0]) - math.exp(vals[1]))
                avg_top2_gap = sum(gaps) / len(gaps) if gaps else 0
    except Exception as e:
        print("[LogProb Parsing Error]", str(e))

    fallback_needed = (
        avg_logprob is not None and avg_logprob < -0.8 or
        avg_top2_gap is not None and avg_top2_gap < 0.2 or
        is_non_informative(small_text)
    )

    if fallback_needed:
        print("[Fallback Triggered] Switching to LLaMA-70B")
        print(f"[Fallback Reason] avg_logprob={avg_logprob}, avg_top2_gap={avg_top2_gap}, is_non_informative={is_non_informative(small_text)}")
        large_resp = call_infomaniak(LARGE_MODEL, messages)
        return extract_assistant_content(large_resp), "Llama-70B"
    else:
        return small_text, "Mistral-24B"
