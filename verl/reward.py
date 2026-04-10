import asyncio
import aiohttp
import json
import time
import math
import torch
import numpy as np
from typing import List, Dict, Any
import multiprocessing as mp
import math
from tqdm import tqdm
from transformers import AutoTokenizer
import re

prompt_template = '''
You are an expert evaluator. Your mission is to determine which of two responses is better for a given query, based on a detailed set of criteria.

**Your Internal Thought Process (You must perform this, but do not output it):**
1.  Carefully read the Query, Response A, Response B, and all Evaluation Criteria.
2.  For each criterion, mentally compare A and B, referencing the scoring rubrics to decide which is superior.
3.  After analyzing all criteria, synthesize your findings to determine the overall winner. Your decision must be definitive.

**Your Final Output:**
After completing your internal analysis, you must output ONLY the final winner in the specified JSON format. Do not include any other keys, text, explanations, or justifications.

**Query:**
{query}

**Response A:**
{response_a}

**Response B:**
{response_b}

**Evaluation Criteria:**
{criteria}

**Output Requirements:**
Return ONLY the following JSON object, containing nothing but the winner's label.
```json
{{
  "winner": "A/B"
}}
```
'''


PAIR_BASE_URL = ""
PAIR_API_KEY = ""

PAIR_MODEL = ""


def worker_process(args):
    (
        worker_id,
        queries_chunk,
        solutions_chunk,
        uids_chunk,
        criteria_chunk,
        labels_chunk,
        gts_chunk,
        kwargs,
    ) = args

    print(f"[Worker {worker_id}] Start {len(queries_chunk)} samples")

    result = asyncio.run(
        compute_score_batch_async(
            queries_chunk,
            solutions_chunk,
            uids_chunk,
            criteria_chunk,
            labels_chunk,
            gts_chunk,
            **kwargs,
        )
    )

    print(f"[Worker {worker_id}] Done")
    return result




def clean_json_string(json_str: str) -> str:
    if json_str is None:
        return ""
    s = json_str.strip()
    if s.startswith("```json"):
        s = s[7:]
    if s.endswith("```"):
        s = s[:-3]
    return s.strip()

# ---------- HTTP helper with retry ----------
async def _post_with_retry(session: aiohttp.ClientSession, url: str, headers: dict, payload: dict,
                           max_retries: int = 3, base_backoff: float = 0.5, timeout: float = 60.0):
    """
    POST JSON with retries and exponential backoff. Returns parsed JSON or None.
    """
    for attempt in range(max_retries):
        try:
            async with session.post(url, headers=headers, json=payload, timeout=timeout) as resp:
                # read text and attempt parse
                text = await resp.text()
                # try to parse JSON; if parse fails return raw text wrapper
                try:
                    return json.loads(text)
                except Exception:
                    # some endpoints might return partial or no json; still return raw text in dict
                    return {"_raw_text": text, "status": resp.status}
        except Exception as e:
            backoff = base_backoff * (2 ** attempt)
            await asyncio.sleep(backoff)
    return None


async def compute_score_batch_async(
    batch_queries: List[str],
    batch_solutions: List[str],
    batch_uids: List[str],
    batch_criteria: List[str],
    batch_labels: List[str],
    batch_ground_truths: List[str],
    pair_url: str = PAIR_BASE_URL,
    pair_model: str = PAIR_MODEL,
    pair_api_key: str = PAIR_API_KEY,
    max_retries: int = 3,
    per_request_timeout: float = 30.0,
    sub_batch_size: int = 32,      
    concurrency: int = 10,          
    base_backoff: float = 0.5,
) -> Dict[str, Dict[str, Any]]:

    assert len(batch_queries) == len(batch_solutions) == len(batch_uids) == len(batch_criteria) == len(batch_labels) == len(batch_ground_truths)

    n = len(batch_queries)
    results: List[Dict[str, Any]] = [None] * n
    uid_to_result_map: Dict[str, Dict[str, Any]] = {}

    # build sub-batch indices
    indices = list(range(n))
    sub_batches = [indices[i : i + sub_batch_size] for i in range(0, n, sub_batch_size)]

    # session headers per service
    pair_headers = {"Authorization": f"Bearer {pair_api_key}", "Content-Type": "application/json"}


    semaphore = asyncio.Semaphore(concurrency)

    plan_pattern = re.compile(r"<\|plan\|>.*?<\|end_plan\|>", re.DOTALL)

    async with aiohttp.ClientSession() as session:
        for sub in sub_batches:
            pair_payloads = []
            for idx in sub:
                query = batch_queries[idx]
                raw_response = batch_solutions[idx].split("</think>")[-1].strip()
                criteria = batch_criteria[idx]
                label = batch_labels[idx]
                raw_ground_truth = batch_ground_truths[idx].split("</think>")[-1].strip()

                response = plan_pattern.sub("", raw_response).strip()
                ground_truth = plan_pattern.sub("", raw_ground_truth).strip()


                prompt = prompt_template.format(
                query=query,
                response_a=response, 
                response_b=ground_truth,
                criteria=criteria
                )

                pair_payloads.append({
                    "model": pair_model,
                    "messages": [{"role": "user", "content": prompt}]
                })

            async def _call_pair(i_local, payload):
                async with semaphore:
                    return await _post_with_retry(session, pair_url, pair_headers, payload,
                                                  max_retries=max_retries, base_backoff=base_backoff,
                                                  timeout=per_request_timeout)


            # launch all tasks in this sub-batch
            pair_tasks = [asyncio.create_task(_call_pair(i, payload)) for i, payload in enumerate(pair_payloads)]


            # gather results
            pair_outs = await asyncio.gather(*pair_tasks)

            # parse outputs and fill results for this sub-batch
            for local_idx, global_idx in enumerate(sub):
                pair_out = pair_outs[local_idx]

                # parse preference robustly
                preference = None
                try:
                    if pair_out is None:
                        preference = None
                    else:
                        # try common shapes: choices[0].message.content OR choices[0].text
                        choices = pair_out.get("choices") if isinstance(pair_out, dict) else None
                        if choices and len(choices) > 0:
                            ch0 = choices[0]
                            content = None
                            if isinstance(ch0, dict):
                                # openai-like: {"message": {"content": "..."}}
                                msg = ch0.get("message")
                                if msg and isinstance(msg, dict):
                                    content = msg.get("content")
                                else:
                                    content = ch0.get("text") or ch0.get("content")
                            else:
                                content = str(ch0)
                            if content:
                                string_to_parse = content.split("</think>")[-1].strip() if "</think>" in content else content
                                cleaned = clean_json_string(string_to_parse)
                                try:
                                    preference = json.loads(cleaned).get("winner", None)
                                except Exception:
                                    preference = None
                        else:
                            # fallback: raw text
                            raw = pair_out.get("_raw_text") if isinstance(pair_out, dict) else None
                            if raw:
                                string_to_parse = raw.split("</think>")[-1].strip() if "</think>" in raw else raw
                                try:
                                    preference = json.loads(clean_json_string(string_to_parse)).get("winner", None)
                                except:
                                    preference = None
                except Exception:
                    preference = None

                reward = (2.0 if preference == 'A' else -2.0) 

                raw_res = batch_solutions[global_idx].split("</think>")[-1].strip()
                label = batch_labels[global_idx]
                current_uid = batch_uids[global_idx]

                has_plan = bool(plan_pattern.search(raw_res))

                is_violation = False
                if label == "short" and has_plan:
                    is_violation = True
                elif label == "long" and not has_plan:
                    is_violation = True

                if is_violation:
                    reward += -5.0
                
                # ==========================================
                if not is_violation:
                    
                    MAX_LEN_SHORT = 50    
                    MIN_LEN_LONG = 1500   
                    
                    clean_text = plan_pattern.sub("", raw_res).strip()
                    current_len = len(clean_text)
                    

                    if label == "short":
                        if current_len > MAX_LEN_SHORT:
                            reward -= min(0.005 * (current_len - MAX_LEN_SHORT),5)

                    elif label == "long":
                        if current_len < MIN_LEN_LONG:
                            reward -= min(0.01 * (MIN_LEN_LONG - current_len),5)
                                
                # ==========================================

                uid_to_result_map[current_uid] = {
                    "preference_outcome": preference,
                    "score": reward,
                }

            # end sub-batch loop

    return uid_to_result_map

def compute_score(
    all_queries,
    all_solutions,
    all_uids,
    all_criteria,
    all_labels,
    all_ground_truths,
    num_processes=4,
    **kwargs,
):
    n = len(all_queries)
    chunk_size = math.ceil(n / num_processes)
    chunks = [
        (
            i,
            all_queries[i * chunk_size : (i + 1) * chunk_size],
            all_solutions[i * chunk_size : (i + 1) * chunk_size],
            all_uids[i * chunk_size : (i + 1) * chunk_size],
            all_criteria[i * chunk_size : (i + 1) * chunk_size],
            all_labels[i * chunk_size : (i + 1) * chunk_size],
            all_ground_truths[i * chunk_size : (i + 1) * chunk_size],
            kwargs,
        )
        for i in range(num_processes)
    ]

    print(f"🔹 Total samples: {n}")
    print(f"🔹 Processes: {num_processes}, each handles ~{chunk_size} samples")

    with mp.Pool(processes=num_processes) as pool:
        all_results = list(tqdm(pool.imap(worker_process, chunks), total=len(chunks)))

    merged = {}
    for res in all_results:
        merged.update(res)

    return merged
    