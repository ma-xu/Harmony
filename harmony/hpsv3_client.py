"""HPSv3 reward for the training scripts: a client of rewards/hpsv3_server.py with the reward-function interface of
flow_grpo/rewards.py (registered as "hpsv3" by the patches in t2i/).

    HPSV3_URL=http://host1:18109,http://host2:18109     (default http://127.0.0.1:18109)

Each call sends its images to the next server in the list; failed requests are retried on the next one.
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


class HPSv3Client:
    def __init__(self, urls=None, timeout=600, retries=8):
        urls = urls or os.environ.get("HPSV3_URL", "http://127.0.0.1:18109")
        self.urls = [u.strip().rstrip("/") for u in urls.split(",") if u.strip()]
        self.timeout, self.retries = timeout, retries
        self._next = itertools.count()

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

    def _fn(images, prompts, metadata):
        return client(to_uint8_nhwc(images), prompts), {}

    return _fn
