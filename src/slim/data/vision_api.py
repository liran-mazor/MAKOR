"""Chart and image-only pages read by Claude Sonnet 5.5 through the API (D47), for the 2024
training reports (D89 program item 7).

D47's dev run went through Claude Code subagents, which cropped and enlarged chart regions on
their own (step 5 of the frozen prompt). A bare API call cannot crop, so a request carries the
page at 150 dpi and the same page at 300 dpi in six overlapping tiles, a 2x zoom of every
region; the prompt is runs/vision/prompt.md unchanged, after one line that names the images.
`dev` reruns D47's own test (the 22 dev gold chart pages), so the method is checked against
D47's row before the training pages are read:

    uv run python -m slim.data.vision_api submit dev
    uv run python -m slim.data.vision_api collect dev    # -> parse_check/claude_sonnet_api/
    uv run python -m slim.data.parse_check claude_sonnet_api
    uv run python -m slim.data.vision_api submit train   # 416 chart and image-only pages
    uv run python -m slim.data.vision_api collect train  # -> train_vision/md/<page_id>.md
    uv run --extra track python -m slim.data.vision_api wandb

Message Batches (half price), split under the 256 MB batch limit; `submit` sends only the pages
with no output yet, so a failed page is retried by running it again. Each split keeps
usage.jsonl (tokens, stop reason, batch) per page. Needs ANTHROPIC_API_KEY in .env.
"""

import base64
import csv
import json
import sys
import time
from pathlib import Path

from slim.data.context_lines import PROC, ROOT, load_env

MODEL = "claude-sonnet-5-5"  # adaptive thinking and effort at the model's defaults
MAX_TOKENS = 16000
USD_PER_MTOK = (1.0, 5.0)  # batch input, output (anthropic.com pricing, checked 2026-12-06)
DPI, ZOOM, OVERLAP = 150, 2, 0.1
BATCH_BYTES = 60 * 2**20  # base64 per batch, well under the 256 MB limit
PROMPT = ROOT / "runs" / "vision" / "prompt.md"
NOTE = (
    "Attached: the page, then {n} overlapping crops of the same page enlarged {z}x (rows top to "
    "bottom, in each row left to right). They are the enlarged crops step 5 asks for."
)
DIRS = {"dev": PROC / "parse_check" / "claude_sonnet_api", "train": PROC / "train_vision" / "md"}


def pages(split: str) -> list[tuple[str, Path, int]]:
    """(page id, pdf, 1-based page): D47's 22 gold chart pages, or the training reports' pages
    labeled chart or image-only."""
    raw = ROOT / "data" / "raw"
    if split == "dev":
        gold = csv.DictReader((ROOT / "data" / "gold_cells.csv").open(encoding="utf-8-sig"))
        keys = sorted({(g["file"], int(g["page"])) for g in gold if g["kind"] == "chart"})
        return [(f"{Path(f).stem}_p{p}", raw / f, p) for f, p in keys]
    labels = csv.DictReader((PROC / "train_page_labels.csv").open(encoding="utf-8"))
    return [(r["page_id"], raw / r["file"], int(r["page"]))
            for r in labels if r["kind"] in ("chart", "image-only")]  # fmt: skip


def tiles(w: float, h: float) -> list[tuple[float, float, float, float]]:
    """Six overlapping boxes (x0, y0, x1, y1) that cover a w x h page: 3 rows x 2 columns for a
    portrait page, 2 x 3 for a landscape one; neighbours share OVERLAP of a tile's side."""
    rows, cols = (3, 2) if h >= w else (2, 3)
    tw, th = w / cols * (1 + OVERLAP), h / rows * (1 + OVERLAP)
    return [(x, y, x + tw, y + th)
            for y in [(h - th) * r / (rows - 1) for r in range(rows)]
            for x in [(w - tw) * c / (cols - 1) for c in range(cols)]]  # fmt: skip


def images(pdf: Path, page: int) -> list[bytes]:
    """PNG bytes: the page at DPI, then its tiles at DPI x ZOOM."""
    import pymupdf

    with pymupdf.open(pdf) as d:
        p = d[page - 1]
        out = [p.get_pixmap(dpi=DPI).tobytes("png")]
        for box in tiles(p.rect.width, p.rect.height):  # page.rect starts at (0, 0)
            out.append(p.get_pixmap(dpi=DPI * ZOOM, clip=pymupdf.Rect(*box)).tobytes("png"))
    return out


def request(pid: str, pdf: Path, page: int) -> dict:
    def img(b: bytes) -> dict:
        data = base64.standard_b64encode(b).decode()
        return {"type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": data}}  # fmt: skip

    page_png, *crops = images(pdf, page)
    content = [{"type": "text", "text": "The page:"}, img(page_png)]
    for i, c in enumerate(crops):
        content += [{"type": "text", "text": f"Crop {i + 1} of {len(crops)}:"}, img(c)]
    prompt = PROMPT.read_text(encoding="utf-8").split("\n", 1)[1].strip()  # drop the file's title
    note = NOTE.format(n=len(crops), z=ZOOM)
    content.append({"type": "text", "text": f"{note}\n\n{prompt}"})
    return {"custom_id": pid,
            "params": {"model": MODEL, "max_tokens": MAX_TOKENS,
                       "messages": [{"role": "user", "content": content}]}}  # fmt: skip


def submit(split: str, limit: str = "") -> None:
    import anthropic

    d = DIRS[split]
    state = d / "batches.json"
    if state.exists():
        sys.exit(f"batches already submitted: {state.read_text()} (run collect)")
    d.mkdir(parents=True, exist_ok=True)
    todo = [p for p in pages(split) if not (d / f"{p[0]}.md").exists()][: int(limit or 0) or None]
    client = anthropic.Anthropic(timeout=1800.0)
    sent, cur, size = [], [], 0

    def flush() -> None:
        nonlocal cur, size
        if cur:
            b = client.messages.batches.create(requests=cur)
            sent.append({"id": b.id, "n": len(cur)})
            state.write_text(json.dumps(sent))  # after every batch: a crash loses nothing sent
            print(f"submitted {len(cur)} pages ({size / 2**20:.0f} MB) as {b.id}", flush=True)
        cur, size = [], 0

    for pid, pdf, page in todo:
        r = request(pid, pdf, page)
        n = sum(len(c["source"]["data"]) for c in r["params"]["messages"][0]["content"]
                if c["type"] == "image")  # fmt: skip
        if cur and size + n > BATCH_BYTES:
            flush()
        cur.append(r)
        size += n
    flush()
    print(f"{len(todo)} pages in {len(sent)} batches" if todo else "nothing to send")


def collect(split: str) -> None:
    import anthropic

    d = DIRS[split]
    state = d / "batches.json"
    client = anthropic.Anthropic()
    ok = empty = bad = tin = tout = 0
    for b in json.loads(state.read_text()):
        while (s := client.messages.batches.retrieve(b["id"])).processing_status != "ended":
            print(f"{b['id']} {s.processing_status}: {s.request_counts.processing} left",
                  flush=True)  # fmt: skip
            time.sleep(60)
        with (d / "usage.jsonl").open("a", encoding="utf-8") as log:
            for res in client.messages.batches.results(b["id"]):
                if res.result.type != "succeeded":
                    bad += 1
                    print(f"{res.custom_id}: {res.result.type}")
                    continue
                m = res.result.message
                text = "\n".join(c.text for c in m.content if c.type == "text").strip()
                row = {"page_id": res.custom_id, "stop": m.stop_reason, "model": m.model,
                       "in": m.usage.input_tokens, "out": m.usage.output_tokens,
                       "batch": b["id"]}  # fmt: skip
                log.write(json.dumps(row) + "\n")
                tin += m.usage.input_tokens  # a failed page is billed too
                tout += m.usage.output_tokens
                if m.stop_reason != "end_turn":
                    bad += 1
                    print(f"{res.custom_id}: stop={m.stop_reason}")
                    continue
                ok += 1
                empty += not text  # nothing to read (a blank divider page): an empty file
                (d / f"{res.custom_id}.md").write_text(text + "\n", encoding="utf-8")
    state.unlink()
    usd = tin / 1e6 * USD_PER_MTOK[0] + tout / 1e6 * USD_PER_MTOK[1]
    print(f"ok {ok} ({empty} with no text), failed {bad} (rerun submit to retry), "
          f"tokens in {tin:,} out {tout:,}, ${usd:.2f}")  # fmt: skip


def wandb() -> None:
    """One run: the dev check's chart-cell counts beside D47's cached row, pages read, tokens
    and dollars of both splits."""
    import wandb as wb
    from slim.eval.track import ENTITY, load_env, run_id

    load_env()
    flat = {}
    for split, d in DIRS.items():
        use = [json.loads(x) for x in (d / "usage.jsonl").open(encoding="utf-8")]
        tin, tout = sum(u["in"] for u in use), sum(u["out"] for u in use)
        flat |= {f"{split}/pages": len(list(d.glob("*.md"))), f"{split}/requests": len(use),
                 f"{split}/tokens_in": tin, f"{split}/tokens_out": tout,
                 f"{split}/usd": round(tin / 1e6 * USD_PER_MTOK[0] + tout / 1e6 * USD_PER_MTOK[1],
                                       2)}  # fmt: skip
    for name in ("claude_sonnet_api", "claude_sonnet_zoom"):
        f = PROC / "parse_check" / f"{name}_scores.csv"
        rows = [r for r in csv.DictReader(f.open(encoding="utf-8-sig")) if r["kind"] == "chart"]
        flat |= {f"dev/{name}/{k}": sum(r[k] == "1" for r in rows)
                 for k in ("found", "label", "cell")}  # fmt: skip
        flat[f"dev/{name}/cells"] = len(rows)
    rid = run_id("p3-vision-api", MODEL)  # one run, updated as pages are read
    run = wb.init(entity=ENTITY, project="makor-search", id=rid, name="p3-vision-api",
                  group="p3-data", tags=["exploratory", "vision"], resume="allow",
                  config={"model": MODEL, "max_tokens": MAX_TOKENS, "dpi": DPI, "zoom": ZOOM,
                          "prompt": "runs/vision/prompt.md", "plan": "docs/decisions/D89.md",
                          "usd_per_mtok_batch": USD_PER_MTOK})  # fmt: skip
    run.summary.update(flat)
    run.finish()
    print(f"W&B run {rid}", flat)


if __name__ == "__main__":
    if sys.argv[1] in ("submit", "collect"):
        load_env()
    {"submit": submit, "collect": collect, "wandb": wandb}[sys.argv[1]](*sys.argv[2:])
