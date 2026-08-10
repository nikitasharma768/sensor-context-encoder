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
    """
    Wraps a frozen causal LLM so that a single projected sensor embedding
    can be spliced into its input-embedding sequence in place of a
    <SENSOR> placeholder, and exposes a trainable linear head on top of
    the LLM's final hidden state for 6-way activity classification.

    Only `encoder`, `projector`, and `head` are ever trained. `llm`'s
    parameters are frozen in __init__ and the LLM is force-kept in
    eval() mode even when this wrapper is put into train() mode.
    """

    def __init__(
        self,
        encoder: nn.Module,
        projector: nn.Module,
        llm,
        tokenizer,
        num_classes: int = 6,
        device: str | torch.device = "cpu",
    ):
        """
        Build the wrapper and pre-compute the frozen prefix/suffix token
        embeddings for the fixed prompt template.

        Parameters
        ----------
        encoder : nn.Module
            Trainable sensor encoder. Must map an input of shape
            (B, 128, 9) to a fixed-size feature vector (B, encoder.out_dim).
        projector : nn.Module
            Trainable module mapping the encoder's output (B, encoder.out_dim)
            to (B, llm_hidden_dim) -- one vector per example, i.e. one
            embedding-space "token" per sensor window.
        llm : transformers.PreTrainedModel
            A frozen causal language model (e.g. SmolLM2-360M-Instruct).
            All of its parameters are set to requires_grad=False here and
            it is switched to eval() mode; the caller does not need to do
            this beforehand.
        tokenizer : transformers.PreTrainedTokenizerBase
            Tokenizer matching `llm`, used once here to tokenize the fixed
            prompt prefix/suffix around the <SENSOR> placeholder.
        num_classes : int, default 6
            Number of output classes for the trainable classification head
            (one of the six UCI HAR activities).
        device : str | torch.device, default "cpu"
            Device used when computing the frozen prefix/suffix embeddings
            at construction time. The caller is still responsible for
            moving the whole model (`.to(device)`) afterwards.

        Returns
        -------
        None
        """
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
        """
        Override nn.Module.train() so that switching this wrapper into
        training mode does NOT also switch the frozen LLM into training
        mode. Without this override, the default nn.Module.train()
        recurses into every submodule, which would put the frozen LLM's
        own dropout layers into training mode and inject noise into an
        otherwise-frozen forward pass.

        Parameters
        ----------
        mode : bool, default True
            True to set encoder/projector/head to training mode, False
            for evaluation mode. The LLM is always forced to eval()
            regardless of this value.

        Returns
        -------
        ContextEmbeddingModel
            self, per the usual nn.Module.train() convention (enables
            chaining, e.g. `model.train().to(device)`).
        """
        super().train(mode)
        self.llm.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Standard forward pass: encode the sensor window, project it to a
        single embedding, splice it into the frozen LLM's input sequence,
        and classify from the final hidden state.

        Parameters
        ----------
        x : torch.Tensor
            Sensor windows, shape (B, 128, 9), float.

        Returns
        -------
        torch.Tensor
            Class logits, shape (B, num_classes). Not passed through
            softmax -- use nn.CrossEntropyLoss (or apply softmax/argmax
            yourself) downstream.
        """
        B = x.shape[0]
        feats = self.encoder(x)
        context_embed = self.projector(feats)  # (B, D)
        context_embed = context_embed.unsqueeze(1)  # (B, 1, D)

        prefix = self.prefix_embeds.expand(B, -1, -1)
        suffix = self.suffix_embeds.expand(B, -1, -1)
        inputs_embeds = torch.cat([prefix, context_embed, suffix], dim=1)  # (B, T, D)
        # Match whatever dtype the (possibly bfloat16-loaded) LLM expects,
        # regardless of how it was loaded -- our trainable modules stay
        # in float32 for stable optimization either way.
        inputs_embeds = inputs_embeds.to(dtype=self.llm.get_input_embeddings().weight.dtype)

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
        final_state = final_state.to(dtype=self.head.weight.dtype)
        return self.head(final_state)

    def forward_with_shuffled_context(
        self, x: torch.Tensor, perm: torch.Tensor
    ) -> torch.Tensor:
        """
        Sensor-dependence check. Identical to forward(), except the batch
        of projected context embeddings is permuted across examples
        (whole embeddings moved, not individual values within one
        embedding) before being spliced into the LLM. No parameters are
        touched, updated, or retrained -- this is purely an inference-time
        control to test whether the trained model's predictions actually
        depend on which sensor window produced which embedding.

        Parameters
        ----------
        x : torch.Tensor
            Sensor windows, shape (B, 128, 9), float.
        perm : torch.Tensor
            A permutation of indices [0, B), shape (B,), int64/long,
            on the same device as `x`. `context_embed[perm]` reassigns
            each example's projected embedding to a different example's
            slot; the caller is responsible for ensuring `perm` has no
            (or very few) fixed points if a maximally "broken"
            correspondence is desired.

        Returns
        -------
        torch.Tensor
            Class logits computed from the *shuffled* embeddings, shape
            (B, num_classes). Compare against forward(x)'s logits/accuracy
            on the same batch to measure the effect of breaking the
            sensor<->embedding correspondence.
        """
        B = x.shape[0]
        feats = self.encoder(x)
        context_embed = self.projector(feats)  # (B, D)
        context_embed = context_embed[perm]  # shuffle whole vectors
        context_embed = context_embed.unsqueeze(1)

        prefix = self.prefix_embeds.expand(B, -1, -1)
        suffix = self.suffix_embeds.expand(B, -1, -1)
        inputs_embeds = torch.cat([prefix, context_embed, suffix], dim=1)
        inputs_embeds = inputs_embeds.to(dtype=self.llm.get_input_embeddings().weight.dtype)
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
        final_state = final_state.to(dtype=self.head.weight.dtype)
        return self.head(final_state)

    def forward_from_context_embed(self, context_embed: torch.Tensor) -> torch.Tensor:
        """
        Like forward(), but takes an already-computed batch of projected
        context embeddings directly, skipping the encoder and projector.
        Used by the sensor-dependence check to splice in embeddings that
        were computed from a *different* example than the one currently
        being scored, without needing to re-run the encoder on raw
        sensor windows for every shuffle trial.

        Parameters
        ----------
        context_embed : torch.Tensor
            Already-projected context embeddings, shape (B, D), where D
            is the LLM's hidden size (llm.config.hidden_size). Typically
            produced by `self.projector(self.encoder(x))` ahead of time,
            possibly reordered/shuffled across examples afterward.

        Returns
        -------
        torch.Tensor
            Class logits, shape (B, num_classes).
        """
        B = context_embed.shape[0]
        context_embed = context_embed.unsqueeze(1)  # (B, 1, D)
        prefix = self.prefix_embeds.expand(B, -1, -1)
        suffix = self.suffix_embeds.expand(B, -1, -1)
        inputs_embeds = torch.cat([prefix, context_embed, suffix], dim=1)
        inputs_embeds = inputs_embeds.to(dtype=self.llm.get_input_embeddings().weight.dtype)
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
        final_state = final_state.to(dtype=self.head.weight.dtype)
        return self.head(final_state)