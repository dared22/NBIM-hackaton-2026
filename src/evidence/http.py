"""HTTP transport for hosted OpenRouter model assessments."""

import json
import time
import urllib.error
import urllib.request

URL = "https://openrouter.ai/api/v1/chat/completions"


def call_model(body, key, tries=4, *, url=URL, timeout=180, delay=2.0, retry_408=True):
    data = json.dumps(body).encode("utf-8")
    for attempt in range(tries):
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if (
                e.code not in ((408,) if retry_408 else ()) + (429, 500, 502, 503, 524, 529)
                or attempt == tries - 1
            ):
                raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8')[:300]}")
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt == tries - 1:
                raise
        time.sleep(delay * (attempt + 1))
