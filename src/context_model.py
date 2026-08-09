"""
Context-embedding model: sensor window -> encoder -> projector -> one
continuous vector spliced into a frozen LLM's input embeddings -> linear
head on the final hidden state.

The prompt is fixed for every example:

    "Classify the activity as walking, walking upstairs, walking
    downstairs, sitting, standing, or laying.\n\nSensor context:
    <SENSOR>\n\nActivity:"

<SENSOR> is a literal placeholder in the *string*, but it is never
tokenized or embedded via the LLM's vocabulary. Instead we tokenize the
text before and after it separately, look up the frozen token embeddings
for those two spans, and concatenate:

    [prefix_embeds] + [projected_context_embedding] + [suffix_embeds]

so the projected vector occupies exactly one position in the embedding
sequence and is never converted to text or mapped to a vocabulary entry.
The classification head reads the hidden state at the final position
(the token right after "Activity:").
"""

from __future__ import annotations

import torch
import torch.nn as nn

PROMPT_PREFIX = (
    "Classify the activity as walking, walking upstairs, walking "
    "downstairs, sitting, standing, or laying.\n\nSensor context: "
)
PROMPT_SUFFIX = "\n\nActivity:"


class ContextEmbeddingModel(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        projector: nn.Module,
        llm,  # frozen transformers.PreTrainedModel (causal LM)
        tokenizer,
        num_classes: int = 6,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        self.encoder = encoder
        self.projector = projector
        self.llm = llm
        self.tokenizer = tokenizer
        self.device = device

        for p in self.llm.parameters():
            p.requires_grad_(False)
        self.llm.eval()

        hidden_size = self.llm.config.hidden_size
        self.head = nn.Linear(hidden_size, num_classes)

        embed_layer = self.llm.get_input_embeddings()
        prefix_ids = tokenizer(PROMPT_PREFIX, return_tensors="pt", add_special_tokens=True)["input_ids"]
        suffix_ids = tokenizer(PROMPT_SUFFIX, return_tensors="pt", add_special_tokens=False)["input_ids"]

        with torch.no_grad():
            prefix_embeds = embed_layer(prefix_ids.to(device))  # (1, Tp, D)
            suffix_embeds = embed_layer(suffix_ids.to(device))  # (1, Ts, D)

        self.register_buffer("prefix_embeds", prefix_embeds, persistent=False)
        self.register_buffer("suffix_embeds", suffix_embeds, persistent=False)
        self.prefix_len = prefix_embeds.shape[1]
        self.suffix_len = suffix_embeds.shape[1]

    def train(self, mode: bool = True):
        # Only the trainable submodules (encoder, projector, head) should
        # ever enter train() mode -- the frozen LLM must always stay in
        # eval() so its dropout/batchnorm-equivalents don't drift or
        # inject randomness into an otherwise-frozen forward pass.
        super().train(mode)
        self.llm.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        feats = self.encoder(x)
        context_embed = self.projector(feats)  # (B, D)
        context_embed = context_embed.unsqueeze(1)  # (B, 1, D)

        prefix = self.prefix_embeds.expand(B, -1, -1)
        suffix = self.suffix_embeds.expand(B, -1, -1)
        inputs_embeds = torch.cat([prefix, context_embed, suffix], dim=1)  # (B, T, D)

        attention_mask = torch.ones(
            inputs_embeds.shape[:2], dtype=torch.long, device=inputs_embeds.device
        )

        outputs = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        last_hidden = outputs.hidden_states[-1]  # (B, T, D)
        final_state = last_hidden[:, -1, :]  # position right after "Activity:"
        return self.head(final_state)

    def forward_with_shuffled_context(
        self, x: torch.Tensor, perm: torch.Tensor
    ) -> torch.Tensor:
        """
        Sensor-dependence check: compute the projected context embeddings
        for a batch normally, then shuffle *whole embeddings* across the
        batch using `perm` before splicing them into the LLM, and run the
        forward pass again. No parameters are touched or retrained.
        """
        B = x.shape[0]
        feats = self.encoder(x)
        context_embed = self.projector(feats)  # (B, D)
        context_embed = context_embed[perm]  # shuffle whole vectors
        context_embed = context_embed.unsqueeze(1)

        prefix = self.prefix_embeds.expand(B, -1, -1)
        suffix = self.suffix_embeds.expand(B, -1, -1)
        inputs_embeds = torch.cat([prefix, context_embed, suffix], dim=1)
        attention_mask = torch.ones(
            inputs_embeds.shape[:2], dtype=torch.long, device=inputs_embeds.device
        )
        outputs = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        last_hidden = outputs.hidden_states[-1]
        final_state = last_hidden[:, -1, :]
        return self.head(final_state)
