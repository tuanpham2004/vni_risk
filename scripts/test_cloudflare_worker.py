
"""Test Cloudflare Workers AI from the local VNI_Risk project."""

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
import ssl
import certifi

from dotenv import load_dotenv


# 1. Load environment variables
ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")

WORKER_URL = os.getenv("CLOUDFLARE_WORKER_URL", "").strip()
WORKER_TOKEN = os.getenv("CLOUDFLARE_WORKER_TOKEN", "").strip()

if not WORKER_URL or not WORKER_TOKEN:
    raise RuntimeError(
        "Missing CLOUDFLARE_WORKER_URL or CLOUDFLARE_WORKER_TOKEN"
    )


# 2. Prepare a harmless test question
payload = {
    "question": (
        "Xin chào. Hãy giải thích ngắn gọn "
        "GARCH là gì và nó được sử dụng để làm gì "
        "trong nghiên cứu volatility tài chính?"
    ),
    "history": [],
    "context": {
        "test": True,
        "project": "VNI_Risk"
    },
    "sources": []
}


# 3. Send POST request to Cloudflare Worker
request = urllib.request.Request(
    WORKER_URL.rstrip("/") + "/assistant",

    data=json.dumps(
        payload,
        ensure_ascii=False
    ).encode("utf-8"),

    headers={
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "VNI-Risk-AI/1.0",
        "Authorization": f"Bearer {WORKER_TOKEN}"
    },

    method="POST"
)


# 4. Receive and display response
try:
    ssl_context = ssl.create_default_context(
    cafile=certifi.where()
    )
    with urllib.request.urlopen(
    request,
    timeout=90,
    context=ssl_context
    ) as response:

        result = json.loads(
            response.read().decode("utf-8")
        )

        print("\nHTTP STATUS:", response.status)
        print("MODEL:", result.get("model"))
        print("\nAI ANSWER:\n")
        print(result.get("answer", result))

except urllib.error.HTTPError as error:
    print("\nHTTP ERROR:", error.code)
    print("\nRESPONSE HEADERS:")
    print(dict(error.headers))

    print("\nRESPONSE BODY:")
    print(error.read().decode(
        "utf-8",
        errors="replace"
    ))

except urllib.error.URLError as error:
    print("\nCONNECTION ERROR:", error.reason)

except TimeoutError:
    print("\nREQUEST TIMEOUT: Worker did not respond in time.")
