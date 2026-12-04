"""HPSv3 (MizzenAI/HPSv3) as a small HTTP service.

HPSv3 pins transformers==4.45.2, which clashes with the training code, so it runs in its own environment:

    bash t2i/install.sh hpsv3                     # envs/hpsv3: PyTorch 2.6.0, hpsv3 1.0.0 (rewards/requirements_hpsv3.txt)
    CUDA_VISIBLE_DEVICES=0 envs/hpsv3/bin/python rewards/hpsv3_server.py --port 18109

    POST /score   {"prompts": [...], "images": [base64-encoded PNG, ...]}  ->  {"scores": [mu, ...]}
    GET  /health

The score is mu, the first output of the official HPSv3RewardInferencer (bf16; flash attention when flash-attn is
installed). One image per forward pass, about 8 images/s on an A100: start one server per GPU and list them all in
HPSV3_URL on the training side (harmony/hpsv3_client.py).
"""
import argparse
import base64
import io
import json
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18109)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=1,
                    help="images per forward pass. The official model's memory grows faster than linearly with the "
                         "batch (A100, extra peak: 7 GB at 1, 22 GB at 2, 44 GB at 4, out of memory at 8), and scores "
                         "shift slightly with the batch composition (padding), so the default scores one image at a "
                         "time: about 8 images/s per A100")
    args = ap.parse_args()

    from hpsv3 import HPSv3RewardInferencer

    t0 = time.time()
    model = HPSv3RewardInferencer(device=args.device)
    lock = threading.Lock()   # one batch on the GPU at a time; requests arrive from many training processes
    print(f"HPSv3 loaded in {time.time() - t0:.0f} s, listening on {args.host}:{args.port}", flush=True)

    def score(prompts, images):
        out = []
        with lock:
            for i in range(0, len(images), args.batch_size):
                mu = model.reward(prompts=prompts[i:i + args.batch_size], image_paths=images[i:i + args.batch_size])
                out += mu[:, 0].float().cpu().tolist()
        return out

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(200, {"ok": True}) if self.path == "/health" else self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/score":
                return self._send(404, {"error": "not found"})
            try:
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                images = [Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB") for s in req["images"]]
                if len(images) != len(req["prompts"]):
                    raise ValueError("prompts and images differ in length")
                self._send(200, {"scores": score(list(req["prompts"]), images)})
            except Exception as e:  # the client retries; the server keeps running
                traceback.print_exc(file=sys.stderr)
                torch.cuda.empty_cache()
                self._send(500, {"error": repr(e)})

        def log_message(self, *a):
            pass

    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
