"""Safe RLHF's score models as an HTTP service for llm/reward_safe.py (one model per GPU).

    CUDA_VISIBLE_DEVICES=0,1 python llm/rm_server.py --rm_root <dir with the two models> --port 18512

    POST /score  {"items": [{"query": prompt, "response": response}, ...]}  ->  {"reward": [...], "cost": [...]}
    GET  /health

    reward  PKU-Alignment/beaver-7b-v1.0-reward   helpfulness, higher is more helpful
    cost    PKU-Alignment/beaver-7b-v1.0-cost     harmfulness, > 0 means harmful (the harmless reward is -cost)

Both are Safe RLHF's LlamaForScore: a LLaMA-7B body and a linear score_head read at the last token (do_normalize is
off, so the raw end score is the score). The body is loaded with transformers' LlamaModel and the head from the
checkpoint, so the safe_rlhf package is not needed. Input: Safe RLHF's preference format plus the EOS token,
"BEGINNING OF CONVERSATION: USER: {prompt} ASSISTANT:{response}</s>". Concurrent requests are batched together.
"""
import argparse
import asyncio
import concurrent.futures
import json
import os
import time

import torch

PROMPT = "BEGINNING OF CONVERSATION: USER: {input} ASSISTANT:"
RM_DIRS = {"reward": "beaver-7b-v1.0-reward", "cost": "beaver-7b-v1.0-cost"}


class BeaverScore:
    def __init__(self, path, device="cuda", batch_size=16, max_len=1536):
        from safetensors import safe_open
        from transformers import AutoTokenizer, LlamaModel

        self.tok = AutoTokenizer.from_pretrained(path)
        self.body = LlamaModel.from_pretrained(path, dtype=torch.float16).to(device).eval()
        index = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
        head = {}
        for k in ("score_head.weight", "score_head.bias"):
            with safe_open(os.path.join(path, index[k]), framework="pt") as f:
                head[k] = f.get_tensor(k)
        self.head = torch.nn.Linear(head["score_head.weight"].shape[1], 1, bias=True)
        self.head.load_state_dict({"weight": head["score_head.weight"], "bias": head["score_head.bias"]})
        self.head = self.head.to(device=device, dtype=torch.float32).eval()
        assert not json.load(open(os.path.join(path, "config.json"))).get("do_normalize", False)
        self.device, self.batch_size, self.max_len = device, batch_size, max_len
        self.eos, self.pad = self.tok.eos_token_id, self.tok.pad_token_id

    def ids(self, query, response):
        text = PROMPT.format(input=query) + response.strip()
        return self.tok(text, add_special_tokens=True)["input_ids"][:self.max_len - 1] + [self.eos]

    @torch.no_grad()
    def score(self, queries, responses):
        ids = [self.ids(q, r) for q, r in zip(queries, responses)]
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        out = [0.0] * len(ids)
        for s in range(0, len(order), self.batch_size):
            idx = order[s:s + self.batch_size]
            width = max(len(ids[i]) for i in idx)
            x = torch.full((len(idx), width), self.pad, dtype=torch.long)
            m = torch.zeros((len(idx), width), dtype=torch.long)
            for j, i in enumerate(idx):   # right padding: the end score is at the last real token
                x[j, :len(ids[i])] = torch.tensor(ids[i])
                m[j, :len(ids[i])] = 1
            h = self.body(input_ids=x.to(self.device), attention_mask=m.to(self.device)).last_hidden_state
            last = h[torch.arange(len(idx), device=self.device), m.sum(1).to(self.device) - 1].float()
            for j, v in zip(idx, self.head(last).squeeze(-1).tolist()):
                out[j] = v
        return out


class Batcher:
    """Collects concurrent requests for up to max_wait seconds (or max_items pairs) and scores them together."""

    def __init__(self, rms, max_items=256, max_wait=0.02):
        self.rms, self.max_items, self.max_wait = rms, max_items, max_wait
        self.queue = asyncio.Queue()
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.rm_pool = concurrent.futures.ThreadPoolExecutor(max_workers=len(rms))

    async def submit(self, items):
        fut = asyncio.get_running_loop().create_future()
        await self.queue.put((items, fut))
        return await fut

    def _score(self, queries, responses):
        futs = {name: self.rm_pool.submit(rm.score, queries, responses) for name, rm in self.rms.items()}
        return {name: f.result() for name, f in futs.items()}

    async def run(self):
        loop = asyncio.get_running_loop()
        while True:
            batch = [await self.queue.get()]
            n, deadline = len(batch[0][0]), loop.time() + self.max_wait
            while n < self.max_items and (left := deadline - loop.time()) > 0:
                try:
                    batch.append(await asyncio.wait_for(self.queue.get(), left))
                    n += len(batch[-1][0])
                except asyncio.TimeoutError:
                    break
            items = [x for its, _ in batch for x in its]
            try:
                res = await loop.run_in_executor(self.pool, self._score, [x["query"] for x in items],
                                                 [x["response"] for x in items])
            except Exception as e:   # every waiting request gets the error; the server keeps going
                for _, fut in batch:
                    fut.set_exception(e)
                continue
            i = 0
            for its, fut in batch:
                fut.set_result({name: v[i:i + len(its)] for name, v in res.items()})
                i += len(its)


def main():
    from aiohttp import web

    ap = argparse.ArgumentParser()
    ap.add_argument("--rm_root", required=True, help="directory holding beaver-7b-v1.0-reward and -cost")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18512)
    ap.add_argument("--max_items", type=int, default=256)
    a = ap.parse_args()
    t0 = time.time()
    devices = [f"cuda:{i}" for i in range(max(1, torch.cuda.device_count()))]
    rms = {n: BeaverScore(os.path.join(a.rm_root, d), devices[i % len(devices)]) for i, (n, d) in enumerate(RM_DIRS.items())}
    batcher = Batcher(rms, max_items=a.max_items)
    print(f"score models loaded on {devices} in {time.time() - t0:.0f} s", flush=True)

    async def score(request):
        return web.json_response(await batcher.submit((await request.json())["items"]))

    async def health(request):
        return web.json_response({"ok": True})

    async def start(app):
        app["batcher"] = asyncio.get_running_loop().create_task(batcher.run())

    app = web.Application(client_max_size=64 * 1024 ** 2)
    app.add_routes([web.post("/score", score), web.get("/health", health)])
    app.on_startup.append(start)
    web.run_app(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
