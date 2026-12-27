"""Packs a job's accepted model into a zip that a person can download and try on their own machine.

The zip holds the trained weights exactly as the verifiers accepted them (the checkpoint's own file, checked against
its manifest hash), the job's workload, the manifest, and a script that loads it: one for the news-topic template and one
for language models trained from a recipe. The synthetic test workload has no script.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile

from fastapi.responses import StreamingResponse

from ekido_core.recipes import recipe

LABELS = ["World", "Sports", "Business", "Sci/Tech"]

TRY_SCRIPT = '''"""Try the model Ekido trained for you.

    pip install torch transformers peft safetensors
    python try_model.py "Stocks rally as the central bank cuts rates" "Striker scores twice in the derby"

The first run downloads the public base model (distilbert-base-uncased, about 270 MB) from Hugging Face.
Your trained part is the small file next to this script: trainable.safetensors.
"""

import json
import sys
import warnings
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from safetensors.torch import load_file
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.utils import logging as hf_logging

# Loading the public base model reports its untrained head as "missing" before your weights replace it. That's expected.
hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()
warnings.filterwarnings("ignore")

LABELS = ["World", "Sports", "Business", "Sci/Tech"]
HERE = Path(__file__).resolve().parent
spec = json.loads((HERE / "workload.json").read_text(encoding="utf-8"))
base_id, revision, lora = spec["model"]["id"], spec["model"]["revision"], spec["lora"]

tokenizer = AutoTokenizer.from_pretrained(base_id, revision=revision)
base = AutoModelForSequenceClassification.from_pretrained(base_id, revision=revision, num_labels=4)
model = get_peft_model(
    base,
    LoraConfig(task_type=TaskType.SEQ_CLS, r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"], target_modules=lora["target_modules"]),
)
trained = load_file(str(HERE / "trainable.safetensors"))
params = {name: p for name, p in model.named_parameters() if p.requires_grad}
if set(params) != set(trained):
    sys.exit(f"These weights don't match the model: {len(set(params) ^ set(trained))} names differ.")
with torch.no_grad():
    for name, p in params.items():
        p.copy_(trained[name].to(p.dtype))
model.eval()

texts = sys.argv[1:] or [
    "India beat Australia in the final over",
    "Stocks rally as the central bank cuts interest rates",
    "NASA launches a new telescope to study distant galaxies",
    "UN Security Council meets on the Gaza ceasefire",
]
with torch.no_grad():
    for text in texts:
        encoded = tokenizer(text, truncation=True, max_length=spec.get("max_seq_length", 128), return_tensors="pt")
        probs = model(**encoded).logits.softmax(-1)[0]
        best = int(probs.argmax())
        print(f"{LABELS[best]:<9} {float(probs[best]):>4.0%}  {text}")
'''


TRY_LLM_SCRIPT = '''"""Try the model Ekido trained for you.

    pip install torch transformers peft safetensors
    python try_model.py "Text like the examples you trained on"

The first run downloads the public base model named in workload.json from Hugging Face. Its weights alone
take about 2 GB of memory for a 0.5B model and about 6 GB for a 1.5B one. It runs on the processor; no graphics card is needed.
Your trained part is the file next to this script: trainable.safetensors.
"""

import json
import sys
import warnings
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
warnings.filterwarnings("ignore")

texts = sys.argv[1:]
if not texts:
    sys.exit('Give it a text, for example:  python try_model.py "Text like the examples you trained on"')

HERE = Path(__file__).resolve().parent
spec = json.loads((HERE / "workload.json").read_text(encoding="utf-8"))
ask = json.loads((HERE / "prompt.json").read_text(encoding="utf-8"))  # the words put around your text in training
base_id, revision, lora = spec["model"]["id"], spec["model"]["revision"], spec["lora"]

tokenizer = AutoTokenizer.from_pretrained(base_id, revision=revision)
base = AutoModelForCausalLM.from_pretrained(base_id, revision=revision, torch_dtype=torch.float32)
model = get_peft_model(
    base,
    LoraConfig(task_type=TaskType.CAUSAL_LM, r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"], target_modules=lora["target_modules"]),
)
trained = load_file(str(HERE / "trainable.safetensors"))
params = {name: p for name, p in model.named_parameters() if p.requires_grad}
if set(params) != set(trained):
    sys.exit(f"These weights don't match the model: {len(set(params) ^ set(trained))} names differ.")
with torch.no_grad():
    for name, p in params.items():
        p.copy_(trained[name].to(p.dtype))
model.eval()

pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
for text in texts:
    ids = tokenizer(ask["before"] + text.strip() + ask["after"], add_special_tokens=False)["input_ids"][-ask["max_prompt_tokens"]:]
    inputs = torch.tensor([ids])
    with torch.no_grad():
        output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=ask["max_new_tokens"], do_sample=False, eos_token_id=tokenizer.eos_token_id, pad_token_id=pad)
    print(tokenizer.decode(output[0, len(ids):].tolist(), skip_special_tokens=True).strip())
'''


def prompt_parts(spec: dict) -> dict | None:
    """What surrounds the customer's text in a prompt, and the limits the verifiers used, so the script asks exactly as they did.
    None when the job's recipe is not known here (then there is no script, rather than one that asks in the wrong way)."""
    try:
        r = recipe(spec["recipe_id"])
    except (KeyError, ValueError):
        return None
    mark = "\x00"
    before, after = r.prompt(mark).split(mark)
    return {"before": before, "after": after, "max_new_tokens": r.max_answer_tokens, "max_prompt_tokens": max(1, spec["max_seq_length"] - r.max_answer_tokens)}


def readme(job_id: str, step: int, manifest_hash: str, kind: str, encrypted: bool = False) -> str:
    lines = [
        "Your model, trained on Ekido",
        "",
        f"Job:            {job_id}",
        f"Final step:     {step}",
        f"Checkpoint:     {manifest_hash}",
        "",
        "trainable.safetensors  the trained weights, exactly as the verifiers accepted them",
        "manifest.json          the checkpoint manifest: file hashes, lineage and signer",
        "workload.json          what was trained: base model, data, settings",
    ]
    if kind == "news":
        lines += ["try_model.py           load it and classify news headlines (World, Sports, Business, Sci/Tech)", "", "    pip install torch transformers peft safetensors", '    python try_model.py "Your headline here"']
    elif kind == "llm":
        lines += [
            "prompt.json            the words put around your text, as in training",
            "try_model.py           load it and ask it about a text of yours", "", "    pip install torch transformers peft safetensors", '    python try_model.py "Text like the examples you trained on"',
        ]
    elif kind == "llm-no-script":
        lines += ["", "These are LoRA weights for the base model named in workload.json."]
    elif kind == "custom":
        lines += ["", "These are the weights your own training code produced. Load them with the same model code."]
    else:
        lines += ["", "This job ran the synthetic test workload, so these weights are a test model, not a useful one."]
    if encrypted:
        lines += ["", "Ekido stored this model encrypted and opened it for this download. In manifest.json, plaintext_sha256 is the hash of the", "trainable.safetensors you have here; sha256 is the hash of the encrypted copy."]
    return "\n".join(lines) + "\n"


class ModelResponse(StreamingResponse):
    """Keep the file open through the last send, including disconnects."""

    def __init__(self, file, headers):
        self.file = file
        headers["Content-Length"] = str(file.tell())
        file.seek(0)
        super().__init__(iter(lambda: file.read(64 * 1024), b""), media_type="application/zip", headers=headers)

    async def __call__(self, scope, receive, send):
        with self.file:
            await super().__call__(scope, receive, send)


def bundle(job_id: str, spec: dict, manifest: dict, manifest_hash: str, step: int, trainable: bytes) -> bytes:
    buffer = io.BytesIO()
    write_bundle(job_id, spec, manifest, manifest_hash, step, io.BytesIO(trainable), buffer)
    return buffer.getvalue()


def write_bundle(job_id: str, spec: dict, manifest: dict, manifest_hash: str, step: int, source, buffer) -> str:
    """Writes the zip in small pieces and returns the SHA-256 of the weights it read."""
    template, script, prompt = spec.get("template"), None, None
    if template == "distilbert-lora-agnews/v1":
        kind, script = "news", TRY_SCRIPT
    elif template == "llm-lora/v1":
        prompt = prompt_parts(spec)
        kind, script = ("llm", TRY_LLM_SCRIPT) if prompt else ("llm-no-script", None)
    else:
        kind = "synthetic" if str(template).startswith("synthetic-") else "custom"
    digest = hashlib.sha256()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        with archive.open("trainable.safetensors", "w") as weights:
            while chunk := source.read(64 * 1024):
                digest.update(chunk)
                weights.write(chunk)
        archive.writestr("manifest.json", json.dumps(manifest, indent=2, sort_keys=True))
        archive.writestr("workload.json", json.dumps(spec, indent=2, sort_keys=True))
        archive.writestr("README.txt", readme(job_id, step, manifest_hash, kind, manifest.get("format") == "GPCK/2"))
        if prompt:
            archive.writestr("prompt.json", json.dumps(prompt, indent=2, ensure_ascii=False))
        if script:
            archive.writestr("try_model.py", script)
    return digest.hexdigest()
