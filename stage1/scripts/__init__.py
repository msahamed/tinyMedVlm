"""Inference with the published tinyMedVlm projectors and Qwen adapters."""
import json
from importlib import import_module
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.utils import EntryNotFoundError
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer

vlm = import_module(".03_vlm", __name__)
BASES = {
    "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
    "google/medsiglip-448": "9cea28a1a1195f665105faa6e8544c112fd960a4",
}


class TinyMedVLM:
    def __init__(self, checkpoint="stage3/sft.pt", repo="sabber/tinyMedVlm", revision=None, models_dir=None):
        path = Path(checkpoint)
        bases = BASES
        if not path.is_file():
            if repo == "sabber/tinyMedVlm":
                try:
                    config = hf_hub_download(repo, "config.json", revision=revision)
                except EntryNotFoundError:
                    pass  # Older releases and offline caches may only contain the checkpoint.
                else:
                    bases = json.loads(Path(config).read_text())["base_model_revisions"]
            path = hf_hub_download(repo, checkpoint, revision=revision)
        paths = [str(Path(models_dir) / name.split("/")[1]) if models_dir else
                 snapshot_download(name, revision=bases[name], allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"])
                 for name in BASES]
        saved = torch.load(path, weights_only=True, map_location="cpu")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(paths[0], local_files_only=True)
        lm = AutoModelForCausalLM.from_pretrained(paths[0], dtype=torch.bfloat16, local_files_only=True)
        self.model = vlm.MedicalVLM(lm, saved["tokens"]).to(self.device)
        vlm.load_alignment(self.model, saved)
        self.model.eval()
        self.vision, self.processor = vlm.load_vision(paths[1], self.device)

    @torch.inference_mode()
    def answer(self, image, question, max_new_tokens=64):
        if not isinstance(image, Image.Image):
            with Image.open(image) as opened:
                image = opened.convert("RGB")
        pixels = self.processor(images=image.convert("RGB"), return_tensors="pt").pixel_values
        patches = self.vision(pixels.to(self.device)).last_hidden_state.half()
        prompt = self.tok.apply_chat_template([dict(role="user", content=question)], enable_thinking=False,
                                              add_generation_prompt=True, return_tensors="pt").to(self.device)
        ids = self.model.predict(patches, prompt, max_new_tokens)
        return self.tok.decode(ids[0], skip_special_tokens=True).strip()
