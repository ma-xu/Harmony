"""HPSv3 reward for the training scripts: a client of rewards/hpsv3_server.py with the reward-function interface of
flow_grpo/rewards.py (registered as "hpsv3" by the patches in t2i/).

    HPSV3_URL=http://host1:18109,http://host2:18109     (default http://127.0.0.1:18109)

Each call sends its images to the next server in the list, starting at server RANK (so that the training processes,
which call in step, spread over the servers); failed requests are retried on the next one. hpsv3_score() first waits
up to 10 minutes for a server to answer /health and stops with a message if none does.
"""
import base64
import io
import itertools
import os
import time

import numpy as np
import requests
from PIL import Image


def to_uint8_nhwc(images):
    """Float tensor NCHW in [0, 1] (the training scripts' images) or uint8 NHWC array -> uint8 NHWC array."""
    try:
        import torch
        if isinstance(images, torch.Tensor):
            return (images * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy().transpose(0, 2, 3, 1)
    except ImportError:
        pass
    return np.asarray(images, dtype=np.uint8)


def _png_b64(x):
    buf = io.BytesIO()
    Image.fromarray(x).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def server_urls(urls=None):
    urls = urls or os.environ.get("HPSV3_URL", "http://127.0.0.1:18109")
    return [u.strip().rstrip("/") for u in urls.split(",") if u.strip()]


def answering(urls):
    """The servers of `urls` whose /health answers."""
    alive = []
    for u in urls:
        try:
            if requests.get(f"{u}/health", timeout=5).ok:
                alive.append(u)
        except requests.RequestException:
            pass
    return alive


def wait_for_servers(urls, wait=600):
    """Wait up to `wait` seconds until at least one server answers (HPSv3 loads in 2-4 minutes)."""
    t0 = time.time()
    while not (alive := answering(urls)):
        if time.time() - t0 > wait:
            raise RuntimeError(
                f"no HPSv3 server answers at {', '.join(urls)} after {wait} s: start rewards/hpsv3_server.py in "
                f"envs/hpsv3 (README, text-to-image training, step 2) and set HPSV3_URL to its address(es)")
        if time.time() - t0 < 1:
            print(f"HPSv3: waiting for a server at {', '.join(urls)} (HPSV3_URL)", flush=True)
        time.sleep(10)
    if len(alive) < len(urls):
        print(f"HPSv3: not answering yet: {', '.join(u for u in urls if u not in alive)}", flush=True)
    return alive


class HPSv3Client:
    def __init__(self, urls=None, timeout=600, retries=8):
        self.urls = server_urls(urls)
        self.timeout, self.retries = timeout, retries
        self._next = itertools.count(int(os.environ.get("RANK", 0)))

    def __call__(self, images_u8, prompts):
        payload = {"prompts": list(prompts), "images": [_png_b64(x) for x in images_u8]}
        for attempt in range(self.retries):
            url = self.urls[next(self._next) % len(self.urls)]
            try:
                r = requests.post(f"{url}/score", json=payload, timeout=self.timeout)
                if r.status_code != 200:
                    raise requests.HTTPError(f"{url}: HTTP {r.status_code}: {r.text[:500]}")
                return [float(s) for s in r.json()["scores"]]
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError):
                if attempt == self.retries - 1:
                    raise
                time.sleep(min(30, 2 ** attempt))


def hpsv3_score(device=None):
    client = HPSv3Client()
    wait_for_servers(client.urls)

    def _fn(images, prompts, metadata):
        return client(to_uint8_nhwc(images), prompts), {}

    return _fn
