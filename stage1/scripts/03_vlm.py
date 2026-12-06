"""Spatial image features and a frozen causal LM joined by one linear layer."""

import torch
from torch import nn
from torch.nn import functional as F

BUDGETS = (256, 512, 1024)
CONTEXT = 2048


def compress(patches, budget):
    if patches.ndim != 3 or patches.shape[1] != 1024 or budget not in BUDGETS:
        raise ValueError(
            "Expected [batch, 1024, width] and a 256, 512 or 1024 token budget")
    if budget == 1024:
        return patches
    grid = patches.transpose(1, 2).reshape(len(patches), -1, 32, 32)
    kernel = (2, 2) if budget == 256 else (1, 2)
    return F.avg_pool2d(grid, kernel).flatten(2).transpose(1, 2)


def load_vision(path, device):
    from transformers import AutoImageProcessor, AutoModel

    vision = AutoModel.from_pretrained(
        path, local_files_only=True).vision_model
    cfg = vision.config
    if (cfg.image_size, cfg.patch_size, cfg.hidden_size, cfg.num_hidden_layers) != (
        448,
        14,
        1152,
        27,
    ):
        raise ValueError(
            "Expected MedSigLIP 448 with 27 layers and width 1152")
    vision.use_head = False
    if hasattr(vision, "head"):
        del vision.head
    processor = AutoImageProcessor.from_pretrained(path, local_files_only=True)
    return vision.requires_grad_(False).eval().to(device), processor


class MedicalVLM(nn.Module):
    def __init__(self, language, budget, vision_width=1152):
        super().__init__()
        if budget not in BUDGETS:
            raise ValueError("Unsupported visual token budget")
        self.language = language.requires_grad_(False).eval()
        self.projector = nn.Linear(vision_width, language.config.hidden_size)
        self.budget = budget

    def prefix(self, patches, ids):
        text = self.language.get_input_embeddings()(ids)
        visual = self.projector(
            compress(patches.to(self.projector.weight), self.budget))
        if self.budget + ids.shape[1] > CONTEXT:
            raise ValueError("Image and text exceed the 2048-token context")
        return torch.cat((visual.to(text.dtype), text), dim=1)

    def forward(self, patches, prompt, answer):
        ids = torch.cat((prompt, answer), dim=1)
        embeddings = self.prefix(patches, ids)
        ignored = answer.new_full(
            (len(ids), self.budget + prompt.shape[1]), -100)
        return self.language(
            inputs_embeds=embeddings,
            labels=torch.cat((ignored, answer), dim=1),
            use_cache=False,
        ).loss

    @torch.no_grad()
    def predict(self, patches, prompt, max_new_tokens):
        if max_new_tokens < 1 or self.budget + prompt.shape[1] + max_new_tokens > CONTEXT:
            raise ValueError(
                "Generation exceeds available context or has an empty answer budget"
            )
        return self.language.generate(
            inputs_embeds=self.prefix(patches, prompt),
            do_sample=False,
            max_new_tokens=max_new_tokens,
            use_cache=True,
        )

def load_alignment(model, saved):
    """Load a projector checkpoint and any trained Qwen attention adapters."""
    if saved["tokens"] != model.budget:
        raise ValueError("Checkpoint and requested token budgets differ")
    model.projector.load_state_dict(saved["projector"])
    if saved.get("lora"):
        from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
        model.language.model = get_peft_model(model.language.model, LoraConfig(**saved["lora_config"]))
        result = set_peft_model_state_dict(model.language.model, saved["lora"])
        if result.unexpected_keys or any("lora_" in key for key in result.missing_keys):
            raise ValueError("Adapter checkpoint keys do not match Qwen")
        model.eval()
