import json
import time
from urllib.request import urlopen

start = time.monotonic()
while time.monotonic() - start < 220:
    try:
        with urlopen("http://127.0.0.1:19636/get_model_info", timeout=2) as response:
            value = json.load(response)
        if value:
            print(f"Ready after {time.monotonic() - start:.2f} seconds", flush=True)
            break
    except (OSError, ValueError):
        time.sleep(0.5)
else:
    raise TimeoutError("isolated SGLang service did not start in 220 seconds")
