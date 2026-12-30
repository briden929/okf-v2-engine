# ONE COLAB CELL. Before running, add in Colab Secrets (key icon, "Notebook access" on):
#   GITHUB_TOKEN  - only needed if the repo is made private again
#   LLM_KEYS      - your keys, one per line (see keys.example.txt)
#                   or put them in MyDrive/okf_keys.txt instead
import base64, os, subprocess, sys
from google.colab import drive, userdata

# ---- CONFIG ----------------------------------------------------------------
BASE = "/content/drive/MyDrive/Gemini/Ecom Photoshoot/skanovia/pdf ocr try"
BOOKS = ["Photoprotection"]   # parts of folder names; [] = every book
LIMIT = 30                    # pages per book. Pilot first; 0 = whole book
JUDGE = True                  # second model call checks every fact
# ----------------------------------------------------------------------------

if not os.path.exists("/content/drive/MyDrive"):
    drive.mount("/content/drive")

def secret(name):
    try:
        return userdata.get(name) or ""
    except Exception:
        return ""

keys = secret("LLM_KEYS")
if not keys and os.path.exists("/content/drive/MyDrive/okf_keys.txt"):
    keys = open("/content/drive/MyDrive/okf_keys.txt", encoding="utf-8-sig").read()
assert keys.strip(), "No keys: add the LLM_KEYS secret or MyDrive/okf_keys.txt"

ENGINE = "/content/okf-v2-engine"
if os.path.exists(ENGINE):       # an earlier cell run: take the newest code
    subprocess.run(["git", "-C", ENGINE, "pull", "--ff-only"], check=False)
    for name in [m for m in sys.modules if m == "run" or m.startswith("okf_v2")]:
        del sys.modules[name]
else:
    command = ["git"]
    token = secret("GITHUB_TOKEN")
    if token:   # sent as a header, so it is not saved in the clone
        basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        command += ["-c", f"http.extraHeader=Authorization: Basic {basic}"]
    done = subprocess.run(command + ["clone", "--depth", "1",
                          "https://github.com/briden929/okf-v2-engine.git", ENGINE],
                          capture_output=True, text=True)
    assert done.returncode == 0, "Clone failed (check GITHUB_TOKEN): " + done.stderr[-300:]

sys.path.insert(0, ENGINE)
import run

argv = ["--input", f"{BASE}/OKF_BOOKS", "--out", "/content/okf_v2_out",
        "--cache", f"{BASE}/OKF_V2/cache", "--limit", str(LIMIT)]
argv += [x for name in BOOKS for x in ("--book", name)]
argv += [] if JUDGE else ["--no-judge"]
run.run(run.arguments(argv), keys)

import shutil
for name in ("OKF_V2.zip", "REPORT.json"):
    shutil.copy(f"/content/okf_v2_out/{name}", f"{BASE}/OKF_V2/{name}")
print(f"\nSaved on Drive: {BASE}/OKF_V2/OKF_V2.zip and REPORT.json")
