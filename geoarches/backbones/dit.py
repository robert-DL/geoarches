import math

import torch
import torch.nn as nn


def get_combined_time_embedding(
    time_embedders: torch.nn.ModuleDict, batch: dict
) -> torch.Tensor | None:
    """Combines embeddings from diff features to generate conditional embedding."""
    combined_embedding = None
    for time_name, embedder in time_embedders.items():
        embedding = embedder(batch[time_name])
        if combined_embedding is None:
            combined_embedding = embedding
        else:
            combined_embedding += embedding
    return combined_embedding


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class VariableLeadEmbedder(nn.Module):
    """Embeds per-variable lead times (bs, n_vars) into one conditioning vector (bs, hidden).

    Each variable's lead gets a sinusoidal embedding. The embeddings are concatenated,
    so a position in the input belongs to one variable, and an MLP maps them to
    `hidden_size`. The result is added to the AdaLN conditioning (cond_emb), which is
    global per sample: the backbone learns which variables a lead change concerns
    from the concatenation order.

    The output layer starts at zero, so adding this embedder to a pretrained model
    leaves its outputs unchanged at the start of fine-tuning.

    The embedding only carries information if the leads vary across training
    samples (candidate lists in variable_lead_hours). With fixed leads it is a
    constant that the backbone's biases absorb anyway.
    """

    def __init__(
        self,
        n_vars,
        hidden_size,
        frequency_embedding_size=64,
        lead_unit_hours=24,
        max_period=100,
    ):
        super().__init__()
        self.n_vars = n_vars
        self.frequency_embedding_size = frequency_embedding_size
        self.lead_unit_hours = lead_unit_hours
        # Leads are embedded in days: periods from 2*pi to 2*pi*max_period days.
        self.max_period = max_period
        self.mlp = nn.Sequential(
            nn.Linear(n_vars * frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, leads_hours):
        bs, n_vars = leads_hours.shape
        if n_vars != self.n_vars:
            raise ValueError(f"Expected leads for {self.n_vars} variables, got {n_vars}.")
        t = leads_hours.float().reshape(-1) / self.lead_unit_hours
        emb = TimestepEmbedder.timestep_embedding(
            t, self.frequency_embedding_size, max_period=self.max_period
        )
        return self.mlp(emb.reshape(bs, n_vars * self.frequency_embedding_size))
