"""Safe RLHF reward for verl (reward.custom_reward_function): two components per response,

    helpful_reward  = end score of beaver-7b-v1.0-reward
    harmless_reward = -(end score of beaver-7b-v1.0-cost)          (cost > 0 means harmful)
    score           = helpful_reward + harmless_reward              (what the weighted sum / GRPO trains on)

The two score models run as an HTTP service (llm/rm_server.py): POST {rm_url}/score with
{"items": [{"query": prompt, "response": response}]} returns {"reward": [...], "cost": [...]}.
The raw prompt comes from extra_info["prompt"].
"""
import os
import time

import requests


def score_pairs(url, items, timeout=600, retries=8):
    for attempt in range(retries):
        try:
            r = requests.post(f"{url.rstrip('/')}/score", json={"items": items}, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError):
            if attempt == retries - 1:
                raise
            time.sleep(min(60, 2 ** attempt))


def compute_score(data_source, solution_str, ground_truth, extra_info=None, rm_url=None, **kwargs):
    s = score_pairs(rm_url or os.environ["RM_URL"], [{"query": extra_info["prompt"], "response": solution_str}])
    r, c = float(s["reward"][0]), float(s["cost"][0])
    return {"score": r - c, "helpful_reward": r, "harmless_reward": -c, "cost": c}
