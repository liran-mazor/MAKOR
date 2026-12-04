# One-engine feasibility PoC (paper 3, exploratory): can ONE vLLM generate-mode process on
# Qwen/Qwen3.5-4B, with the vision-pilot search LoRA active, return the last prompt token's final
# hidden state as a search vector, and does it match HF transformers + PEFT with the same LoRA?
# Path 1: the extract_hidden_states speculator + ExampleHiddenStatesConnector (vLLM >= 0.18),
# layer id = num_hidden_layers (last layer, pre output-norm), then the model's zero-centred
# RMSNorm x/rms * (1 + w) and L2 norm here. Encoding = slim.train.vision_lora (pilot format).
# Data: 20 questions + 20 gold pages of 2 TRAINING reports (altshuler, libra), seed 0.
# Run:  uvx modal run runs/modal_jobs/oneengine_poc.py [--smoke]
# Log:  uv run --extra track python runs/modal_jobs/oneengine_poc.py wandb
import json
import random
import subprocess
import sys
import time
from pathlib import Path

try:
    import modal
except ImportError:  # the local `wandb` step runs in the uv env, without modal
    modal = None

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/root")
OUT = ROOT / "data/processed/oneengine_poc"
PILOT = "data/processed/vision_pilot"
REPORTS = ("altshuler_2024_FY", "libra_2024_FY")  # training reports (held_out=false)
CFG = {"model": "Qwen/Qwen3.5-4B", "revision": "main", "dtype": "bfloat16", "attn": "sdpa",
       "query_instruction": "Retrieve relevant documents for the query.", "query_max_len": 512,
       "dpi": 150, "max_pixels": 1048576, "min_pixels": 4096, "seed": 0}  # fmt: skip
VLLM = "0.34.0"
GPU = "L40S"

if modal is not None:
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install(
            f"vllm=={VLLM}",
            "transformers==5.22.0",
            "peft==0.22.0",
            "pillow",
            "pyyaml",
            "numpy",
            "safetensors",
            "flash-linear-attention",
        )  # fmt: skip
        .add_local_file(ROOT / "src/slim/__init__.py", "/root/src/slim/__init__.py")
        .add_local_file(ROOT / "src/slim/train/__init__.py", "/root/src/slim/train/__init__.py")
        .add_local_file(
            ROOT / "src/slim/train/vision_lora.py", "/root/src/slim/train/vision_lora.py"
        )  # fmt: skip
        .add_local_dir(OUT / "inputs", "/root/inputs")
        .add_local_dir(ROOT / PILOT / "pilot-35-4b/adapter", "/root/lora_search")
        .add_local_dir(ROOT / PILOT / "pilot-35-4b-smoke/adapter", "/root/lora_rerank")
    )
    app = modal.App("makor-oneengine-poc")
    hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
    KW = dict(image=image, gpu=GPU, timeout=12 * 60, cpu=4, memory=32768,
              volumes={"/root/.cache/huggingface": hf_cache})  # fmt: skip


def _items(smoke: bool) -> list[dict]:
    items = json.loads(Path("/root/inputs/items.json").read_text(encoding="utf-8"))
    if smoke:
        return [i for i in items if i["kind"] == "query"][:2] + [
            i for i in items if i["kind"] == "page"][:2]  # fmt: skip
    return items


# ---------------------------------------------------------------- HF + PEFT reference


def hf_reference(smoke: bool) -> dict:
    sys.path.insert(0, "/root/src")
    import numpy as np
    import torch
    from peft import PeftModel

    from slim.train.vision_lora import Encoder

    t0 = time.time()
    torch.manual_seed(0)
    items = _items(smoke)
    enc = Encoder(CFG, Path("/root/inputs/pages"))
    model = PeftModel.from_pretrained(enc.model, "/root/lora_search")
    model.eval()
    lm = enc.model.language_model
    cap = {}
    lm.norm.register_forward_hook(lambda m, i, o: cap.__setitem__("pre", i[0]))
    t_load = time.time() - t0
    res = {"lora": [], "base": [], "ids": [], "pre_check": []}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for it in items:  # batch size 1: no padding in the reference
            x = (enc.inputs(questions=[it["text"]]) if it["kind"] == "query"
                 else enc.inputs(pages=[it["id"]]))  # fmt: skip
            res["ids"].append(x["input_ids"][0].tolist())
            v = enc.encode(x, model)
            pre = cap["pre"][0, -1].float()  # self-check of the norm formula used for vLLM
            w = lm.norm.weight.float()
            v2 = pre * torch.rsqrt(pre.pow(2).mean() + lm.norm.eps) * (1 + w)
            res["pre_check"].append(float(torch.nn.functional.cosine_similarity(
                v2 / v2.norm(), v[0], dim=0)))  # fmt: skip
            res["lora"].append(v[0].cpu().numpy())
            with model.disable_adapter():
                res["base"].append(enc.encode(x, model)[0].cpu().numpy())
    import peft
    import transformers

    return {"lora": np.stack(res["lora"]).tolist(), "base": np.stack(res["base"]).tolist(),
            "ids": res["ids"], "pre_check": res["pre_check"],
            "norm_w": lm.norm.weight.float().cpu().tolist(), "norm_eps": float(lm.norm.eps),
            "wall_s": round(time.time() - t0, 1), "load_s": round(t_load, 1),
            "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "gpu": torch.cuda.get_device_name(),
            "versions": {"torch": str(torch.__version__), "transformers": transformers.__version__,
                         "peft": peft.__version__}}  # fmt: skip


# ---------------------------------------------------------------- vLLM, one generate engine


def vllm_adapter(src: str, dst: str) -> str:
    """The pilot adapter was saved from AutoModel (Qwen3_5Model): keys start
    `base_model.model.language_model.`, the HF checkpoint (and vLLM's mapper) expects
    `model.language_model.`. Same tensors, renamed; regex target_modules -> module names."""
    from safetensors.torch import load_file, save_file

    Path(dst).mkdir(parents=True, exist_ok=True)
    sd = load_file(f"{src}/adapter_model.safetensors")
    pre = "base_model.model.language_model."
    sd = {("base_model.model.model.language_model." + k[len(pre):]) if k.startswith(pre) else k: v
          for k, v in sd.items()}  # fmt: skip
    save_file(sd, f"{dst}/adapter_model.safetensors")
    cfg = json.loads(Path(f"{src}/adapter_config.json").read_text())
    cfg["target_modules"] = sorted({k.split(".lora_")[0].rsplit(".", 1)[1] for k in sd})
    Path(f"{dst}/adapter_config.json").write_text(json.dumps(cfg))
    return dst


def vllm_engine(smoke: bool, ref_norm: dict) -> dict:

    # Engine core stays in its own process (default): in-process, no engine step runs after
    # generate() returns, so the connector never submits the last writes and the client's
    # flock in load_hidden_states waits forever (seen in the first smoke, 2026-12-03).
    import faulthandler
    import threading

    faulthandler.dump_traceback_later(480, exit=False)
    peak = {"mib": 0}

    def poll():  # GPU memory of the whole device (engine core is another process)
        while True:
            r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,"
                                "nounits"], capture_output=True, text=True)  # fmt: skip
            try:
                peak["mib"] = max(peak["mib"], int(r.stdout.split()[0]))
            except (ValueError, IndexError):
                pass
            time.sleep(0.5)

    threading.Thread(target=poll, daemon=True).start()
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.distributed.kv_transfer.kv_connector.v1 import example_hidden_states_connector as hs
    from vllm.lora.request import LoRARequest

    sys.path.insert(0, "/root/src")
    from slim.train.vision_lora import GEN, PAGE_INSTR

    t0 = time.time()
    items = _items(smoke)
    tok = AutoTokenizer.from_pretrained(CFG["model"])
    hcfg = AutoConfig.from_pretrained(CFG["model"])
    n_layers = hcfg.get_text_config().num_hidden_layers
    store = "/dev/shm/hs"
    llm = LLM(
        model=CFG["model"], dtype="bfloat16", max_model_len=4096, max_num_seqs=64,
        gpu_memory_utilization=0.6, enable_lora=True, max_loras=2, max_lora_rank=32,
        enable_chunked_prefill=False, max_num_batched_tokens=16384,
        enable_prefix_caching=False, seed=0, limit_mm_per_prompt={"image": 1, "video": 0},
        speculative_config={"method": "extract_hidden_states", "num_speculative_tokens": 1,
                            "draft_model_config": {"hf_config": {
                                "eagle_aux_hidden_state_layer_ids": [n_layers]}}},
        kv_transfer_config=KVTransferConfig(
            kv_connector="ExampleHiddenStatesConnector", kv_role="kv_producer",
            kv_connector_extra_config={"shared_storage_path": store}),
    )  # fmt: skip
    t_load = time.time() - t0
    search = LoRARequest("search", 1, vllm_adapter("/root/lora_search", "/tmp/lora_search"))
    rerank = LoRARequest("rerank", 2, vllm_adapter("/root/lora_rerank", "/tmp/lora_rerank"))
    w = torch.tensor(ref_norm["w"])

    def chat(instr, content):
        conv = [{"role": "system", "content": [{"type": "text", "text": instr}]},
                {"role": "user", "content": content}]  # fmt: skip
        return tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)

    def embed_prompt(it):
        if it["kind"] == "query":
            return {"prompt": chat(CFG["query_instruction"],
                                   [{"type": "text", "text": it["text"]}]) + GEN}  # fmt: skip
        img = Image.open(f"/root/inputs/pages/{it['id']}.png").convert("RGB")
        return {"prompt": chat(PAGE_INSTR, [{"type": "image"}]) + GEN,
                "multi_modal_data": {"image": img}}  # fmt: skip

    def vec(out):
        obj = hs.load_hidden_states(out.kv_transfer_params["hidden_states_path"])
        x = obj["hidden_states"][-1, -1].float()  # last prompt token, the one layer asked
        y = x * torch.rsqrt(x.pow(2).mean() + ref_norm["eps"]) * (1 + w)
        hs.cleanup_hidden_states(out.kv_transfer_params["hidden_states_path"])
        return (y / y.norm()).numpy(), obj["token_ids"].tolist()

    sp_embed = SamplingParams(max_tokens=1, temperature=0)
    gen_q = ["מהו הון עצמי של חברה? ענה בשני משפטים.", "Name three Israeli banks."]
    gen_prompts = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                   add_generation_prompt=True, enable_thinking=False) for q in gen_q]  # fmt: skip
    sp_gen = SamplingParams(max_tokens=48, temperature=0)
    yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
    sp_rr = SamplingParams(max_tokens=1, temperature=0, logprobs=2, allowed_token_ids=[yes, no])
    rr_sys = ('Judge whether the Document meets the requirements based on the Query and the '
              'Instruct provided. Note that the answer can only be "yes" or "no".')  # fmt: skip
    pages = [i for i in items if i["kind"] == "page"]
    queries = [i for i in items if i["kind"] == "query"]
    rr = []
    for q, p in [(queries[0], pages[0]), (queries[0], pages[-1])]:
        img = Image.open(f"/root/inputs/pages/{p['id']}.png").convert("RGB")
        content = [{"type": "text", "text": f"<Query>: {q['text']}\n<Document>:"},
                   {"type": "image"}]  # fmt: skip
        s = chat(rr_sys, content) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        rr.append({"prompt": s, "multi_modal_data": {"image": img}})

    out = {"n_layers": n_layers, "load_s": round(t_load, 1)}
    torch.cuda.synchronize()

    def timed(name, prompts, sps, loras):
        t = time.time()
        r = llm.generate(prompts, sps, lora_request=loras, use_tqdm=False)
        out[f"{name}_s"] = round(time.time() - t, 2)
        return r

    n = len(items)
    # A: embeddings only, LoRA on every request
    rA = timed("embed_lora", [embed_prompt(i) for i in items], [sp_embed] * n, [search] * n)
    A = [vec(o) for o in rA]
    # B: embeddings only, no LoRA (base parity)
    rB = timed("embed_base", [embed_prompt(i) for i in items], [sp_embed] * n, [None] * n)
    B = [vec(o) for o in rB]
    # C: generation alone, no LoRA (reference text for the mixed batch)
    rC = timed("gen_alone", gen_prompts, [sp_gen] * 2, [None] * 2)
    # D: ONE batch mixing search-LoRA embeddings, no-LoRA generation, rerank-LoRA yes/no
    prompts = [embed_prompt(i) for i in items] + gen_prompts + rr
    sps = [sp_embed] * n + [sp_gen] * 2 + [sp_rr] * len(rr)
    loras = [search] * n + [None] * 2 + [rerank] * len(rr)
    rD = timed("mixed", prompts, sps, loras)
    D = [vec(o) for o in rD[:n]]
    out["hs_written_for_non_embed"] = [bool(o.kv_transfer_params) for o in rD[n:]]
    for o in rD[n:]:  # generation + rerank requests also wrote prompt states; drop them
        if o.kv_transfer_params:
            hs.cleanup_hidden_states(o.kv_transfer_params["hidden_states_path"])
    # E: rerank alone, and the same rerank prompts with no LoRA (LoRA switching changes logits)
    rE = timed("rerank_alone", rr, [sp_rr] * len(rr), [rerank] * len(rr))
    rF = timed("rerank_base", rr, [sp_rr] * len(rr), [None] * len(rr))
    for o in list(rE) + list(rF):
        if o.kv_transfer_params:
            hs.cleanup_hidden_states(o.kv_transfer_params["hidden_states_path"])

    def p_yes(o):
        lp = o.outputs[0].logprobs[0]
        a = float(np.exp(lp[yes].logprob)) if yes in lp else 0.0
        b = float(np.exp(lp[no].logprob)) if no in lp else 0.0
        return round(a / (a + b), 5) if a + b else None

    out |= {
        "lora": [v.tolist() for v, _ in A], "base": [v.tolist() for v, _ in B],
        "mixed": [v.tolist() for v, _ in D], "ids": [t for _, t in A],
        "prompt_ids": [list(o.prompt_token_ids) for o in rA],
        "gen_alone": [o.outputs[0].text for o in rC],
        "gen_mixed": [o.outputs[0].text for o in rD[n : n + 2]],
        "rerank_mixed": [p_yes(o) for o in rD[n + 2 :]],
        "rerank_alone": [p_yes(o) for o in rE], "rerank_base": [p_yes(o) for o in rF],
        "peak_gpu_used_gib": round(peak["mib"] / 1024, 2),
    }  # fmt: skip
    smi = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                          "--format=csv,noheader"], capture_output=True, text=True)  # fmt: skip
    out["nvidia_smi"] = smi.stdout.strip()
    # Last: does the adapter as PEFT saved it (keys without `model.`) load at all?
    try:
        raw = LoRARequest("search_raw", 3, "/root/lora_search")
        r = llm.generate([embed_prompt(items[0])], [sp_embed], lora_request=[raw], use_tqdm=False)
        v = vec(r[0])[0]
        out["raw_adapter"] = {"loaded": True, "cos_vs_renamed": float(v @ np.array(out["lora"][0])),
                              "cos_vs_base": float(v @ np.array(out["base"][0]))}  # fmt: skip
    except Exception as e:  # noqa: BLE001
        out["raw_adapter"] = {"loaded": False, "error": repr(e)[:600]}
    import vllm

    out["versions"] = {"vllm": str(vllm.__version__), "torch": str(torch.__version__)}
    out["wall_s"] = round(time.time() - t0, 1)
    return out


if modal is not None:

    @app.function(**KW)
    def ref_job(smoke: bool) -> dict:
        return hf_reference(smoke)

    @app.function(**KW)
    def vllm_job(smoke: bool, norm: dict) -> dict:
        return vllm_engine(smoke, norm)

    @app.local_entrypoint()
    def main(smoke: bool = False):
        OUT.mkdir(parents=True, exist_ok=True)
        t = time.time()
        ref = ref_job.remote(smoke)
        t_ref = time.time() - t
        print("ref done", ref["wall_s"], "s; pre_check min", min(ref["pre_check"]))
        t = time.time()
        try:
            v = vllm_job.remote(smoke, {"w": ref["norm_w"], "eps": ref["norm_eps"]})
        except Exception as e:  # noqa: BLE001
            v = {"error": repr(e)[:2000]}
        t_v = time.time() - t
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "src", "runs", "configs"],
                               capture_output=True, text=True).stdout.strip() != ""  # fmt: skip
        res = {"smoke": smoke, "cfg": CFG, "vllm_version": VLLM, "gpu": GPU,
               "commit": sha.stdout.strip(), "dirty": dirty, "ref": ref, "vllm": v,
               "client_wall_s": {"ref": round(t_ref, 1), "vllm": round(t_v, 1)}}  # fmt: skip
        f = OUT / ("result-smoke.json" if smoke else "result.json")
        f.write_text(json.dumps(res))
        print(json.dumps(summary(res), indent=1, ensure_ascii=False))
        print("wrote", f)


def summary(res: dict) -> dict:
    import numpy as np

    ref, v = res["ref"], res["vllm"]
    s = {"pre_check_min": min(ref["pre_check"]), "client_wall_s": res["client_wall_s"]}
    if "error" in v:
        return s | {"vllm_error": v["error"]}
    R, Rb = np.array(ref["lora"]), np.array(ref["base"])
    for k, X, Y in [("lora", v["lora"], R), ("base", v["base"], Rb), ("mixed", v["mixed"], R),
                    ("mixed_vs_alone", v["mixed"], np.array(v["lora"]))]:  # fmt: skip
        c = (np.array(X) * Y).sum(1)
        s[k] = {
            "min": round(float(c.min()), 5),
            "median": round(float(np.median(c)), 5),
            "per_item": [round(float(x), 5) for x in c],
        }
    s["lora_vs_base_ref_median"] = round(float(np.median((R * Rb).sum(1))), 4)
    # Does the drift change retrieval? 20 queries x 20 pages, HF vs vLLM (LoRA) score matrices
    q = [i for i, x in enumerate(ref["ids"]) if len(x) < 512]
    p = [i for i in range(len(R)) if i not in q]
    V = np.array(v["lora"])
    Sh, Sv = R[q] @ R[p].T, V[q] @ V[p].T
    s["top1_agree"] = int((Sh.argmax(1) == Sv.argmax(1)).sum())
    s["n_queries"] = len(q)
    s["max_abs_score_diff"] = round(float(np.abs(Sh - Sv).max()), 4)
    rk = lambda a: a.argsort(1).argsort(1)  # noqa: E731
    cors = [np.corrcoef(a, b)[0, 1] for a, b in zip(rk(Sh), rk(Sv), strict=True)]
    s["rank_corr_min"] = round(float(min(cors)), 4)
    s["ids_equal"] = [a == b for a, b in zip(ref["ids"], v["ids"], strict=True)]
    s["ids_len"] = [(len(a), len(b)) for a, b in zip(ref["ids"], v["ids"], strict=True)]
    keep = ("gen_alone", "gen_mixed", "rerank_mixed", "rerank_alone", "rerank_base",
            "peak_gpu_used_gib", "hs_written_for_non_embed", "nvidia_smi", "raw_adapter",
            "versions", "load_s", "wall_s",
            "embed_lora_s", "embed_base_s", "mixed_s", "n_layers")  # fmt: skip
    s |= {k: v.get(k) for k in keep}
    s["ref_max_mem_gb"], s["ref_wall_s"] = ref["max_mem_gb"], ref["wall_s"]
    return s


def prepare() -> None:
    """Local: pick 20 training questions (10 per report, seed 0) and render their first gold
    page (20 distinct pages) exactly as the pilot (150 DPI, smart_resize to max_pixels)."""
    sys.path.insert(0, str(ROOT / "src"))
    from slim.train.vision_lora import _render_one, page_num

    rows = [json.loads(x) for x in (ROOT / "data/processed/rerank_train_v2.jsonl")
            .open(encoding="utf-8")]  # fmt: skip
    rng = random.Random(0)
    items, seen = [], set()
    for f in REPORTS:
        mine = [r for r in rows if r["filing"] == f and not r["held_out"]]
        rng.shuffle(mine)
        k = 0
        for r in mine:
            if k == 10 or r["positives"][0] in seen:
                continue
            seen.add(r["positives"][0])
            items.append({"kind": "query", "id": r["id"], "text": r["question"]})
            k += 1
    pages = sorted(seen)
    (OUT / "inputs/pages").mkdir(parents=True, exist_ok=True)
    for f in REPORTS:
        nums = sorted(page_num(p) for p in pages if p.rsplit("_p", 1)[0] == f)
        _render_one((str(ROOT / "data/raw" / f"{f}.pdf"), nums, CFG["dpi"], CFG["max_pixels"],
                     CFG["min_pixels"], str(OUT / "inputs/pages")))  # fmt: skip
    items += [{"kind": "page", "id": p} for p in pages]
    (OUT / "inputs/items.json").write_text(json.dumps(items, ensure_ascii=False, indent=1),
                                           encoding="utf-8")  # fmt: skip
    print(len(items), "items;", len(pages), "pages")


def wandb_log() -> None:
    import hashlib

    import wandb as wb

    sys.path.insert(0, str(ROOT / "src"))
    from slim.eval.track import ENTITY, load_env

    load_env()
    f = OUT / "result.json"
    res = json.loads(f.read_text())
    s = summary(res)
    rid = hashlib.sha1(f"oneengine_poc|{hashlib.sha256(f.read_bytes()).hexdigest()}"
                       .encode()).hexdigest()[:12]  # fmt: skip
    run = wb.init(entity=ENTITY, project="makor-search", id=rid, name="oneengine-poc/qwen35-4b",
                  group="serving", tags=["exploratory", "poc", "serving"], resume="allow",
                  config=res["cfg"] | {"commit": res["commit"], "dirty": res["dirty"],
                  "seed": 0, "gpu": res["gpu"], "vllm": res["vllm_version"],
                  "path": "extract_hidden_states speculator + ExampleHiddenStatesConnector",
                  "items": "20 queries + 20 gold pages, altshuler + libra (train)"})  # fmt: skip
    flat = {f"cos/{k}/{m}": s[k][m] for k in ("lora", "base", "mixed", "mixed_vs_alone")
            for m in ("min", "median")}  # fmt: skip
    flat |= {"pass": s["lora"]["min"] >= 0.999 and s["mixed"]["min"] >= 0.999,
             "vllm_peak_gpu_used_gib": s["peak_gpu_used_gib"],
             "ref_max_mem_gb": s["ref_max_mem_gb"], "vllm_load_s": s["load_s"],
             "vllm_wall_s": s["wall_s"], "ref_wall_s": s["ref_wall_s"],
             "embed_lora_s": s["embed_lora_s"], "mixed_s": s["mixed_s"],
             "gen_same_in_mixed": s["gen_alone"] == s["gen_mixed"],
             "ids_all_equal": all(s["ids_equal"]), "top1_agree": s["top1_agree"],
             "max_abs_score_diff": s["max_abs_score_diff"], "rank_corr_min": s["rank_corr_min"],
             "cos/lora/query_min": min(s["lora"]["per_item"][:20]),
             "cos/lora/page_min": min(s["lora"]["per_item"][20:]),
             "raw_peft_adapter_silent_noop": s["raw_adapter"].get("cos_vs_base", 0) > 0.9999,
             "rerank_p_yes_lora": s["rerank_alone"],
             "rerank_p_yes_base": s["rerank_base"]}  # fmt: skip
    tbl = wb.Table(columns=["i", "cos_lora", "cos_base", "cos_mixed"])
    for i in range(len(s["lora"]["per_item"])):
        tbl.add_data(i, s["lora"]["per_item"][i], s["base"]["per_item"][i],
                     s["mixed"]["per_item"][i])  # fmt: skip
    run.log({"per_item": tbl})
    run.summary.update(flat)
    run.finish()
    print("W&B run", rid)


if __name__ == "__main__":
    {"prepare": prepare, "wandb": wandb_log}[sys.argv[1]]()
