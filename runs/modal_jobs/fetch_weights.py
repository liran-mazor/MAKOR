# Download a model's weights into the shared hf-cache volume on a CPU box, so a GPU job does not
# sit idle while ~64 GB download (HEBATRON timed out vLLM's 30-min start wait, 2026-12-05).
# Run: uvx modal run runs/modal_jobs/fetch_weights.py --repo HebArabNlpProject/Hebatron
import modal

app = modal.App("makor-fetch-weights")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").uv_pip_install("huggingface_hub[hf_xet]")


@app.function(image=image, volumes={"/root/.cache/huggingface": hf_cache}, timeout=3 * 3600)
def fetch(repo: str) -> str:
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo, cache_dir="/root/.cache/huggingface/hub")
    hf_cache.commit()
    return path


@app.local_entrypoint()
def main(repo: str):
    print(fetch.remote(repo))
