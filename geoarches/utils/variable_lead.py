"""Per-variable lead times, shared by the dataloader and the DiffusionModule.

A lead specification maps variable names to a lead in hours, or to a list of
candidate leads that the dataloader samples from (once per training sample).
Variables that are not listed use the base lead `lead_time_hours`:

    variable_lead_hours:
      sea_surface_temperature: 120   # fixed 5-day lead
      sea_ice_cover: [72, 120]       # sampled per training sample

All levels of a level variable share its lead. Leads are flattened in one fixed
order, surface variables first and then level variables, and that order is used
everywhere: batch["variable_lead_hours"], the lead embedder and the per-variable
diffusion target scaler.
"""

from collections.abc import Hashable, Mapping, Sequence

import torch
from tensordict.tensordict import TensorDict

GROUPS = ("surface", "level")


def flat_variables(variables: Mapping[str, Sequence[str]]) -> list[tuple[str, int, str]]:
    """Returns [(group, index within group, name)] in the canonical order."""
    unknown = set(variables) - set(GROUPS)
    if unknown:
        raise ValueError(f"Unknown variable groups {unknown}, expected a subset of {GROUPS}.")
    return [(g, j, name) for g in GROUPS for j, name in enumerate(variables.get(g, []))]


def parse_variable_lead_hours(
    variable_lead_hours: Mapping | None,
    variables: Mapping[str, Sequence[str]],
    lead_time_hours: int,
) -> list[tuple[int, ...]]:
    """Returns the candidate leads (hours) of each variable in the canonical order."""
    spec = dict(variable_lead_hours or {})
    names = [name for _, _, name in flat_variables(variables)]
    unknown = [k for k in spec if k not in names]
    if unknown:
        raise ValueError(
            f"variable_lead_hours: unknown variables {unknown}. Dataset variables: {names}"
        )

    candidates = []
    for name in names:
        leads = spec.get(name, lead_time_hours)
        leads = (int(leads),) if isinstance(leads, int) else tuple(int(x) for x in leads)
        if not leads:
            raise ValueError(f"variable_lead_hours: empty candidate list for {name}.")
        for lead in leads:
            # Pred stores are "stepNN" stores of the det model's rollout with stride
            # lead_time_hours, so a lead must be a whole number of steps.
            if lead <= 0 or lead % lead_time_hours:
                raise ValueError(
                    f"variable_lead_hours: lead {lead}h of {name} must be a positive "
                    f"multiple of lead_time_hours ({lead_time_hours}h)."
                )
        candidates.append(leads)
    return candidates


def check_lead_sampling(candidates: list[tuple[int, ...]], lead_sampling: str) -> None:
    if lead_sampling not in ("joint", "independent"):
        raise ValueError(f"lead_sampling must be 'joint' or 'independent', got {lead_sampling}.")
    if lead_sampling == "joint":
        lengths = {len(c) for c in candidates if len(c) > 1}
        if len(lengths) > 1:
            raise ValueError(
                "lead_sampling='joint' draws one index for all variables with several "
                f"candidate leads, so their lists need the same length (got {sorted(lengths)})."
            )


def has_mixed_leads(candidates: list[tuple[int, ...]], lead_time_hours: int) -> bool:
    """Whether any variable deviates from the base lead (or has several candidates)."""
    return any(c != (lead_time_hours,) for c in candidates)


def has_random_leads(candidates: list[tuple[int, ...]]) -> bool:
    return any(len(c) > 1 for c in candidates)


def default_leads(candidates: list[tuple[int, ...]]) -> list[int]:
    """First candidate of every variable (the leads themselves if they are fixed)."""
    return [c[0] for c in candidates]


def draw_leads(candidates: list[tuple[int, ...]], lead_sampling: str = "joint") -> list[int]:
    """Draws one lead per variable.

    Uses torch's RNG, which DataLoader seeds differently in every worker (numpy's
    RNG would give all workers the same draws with some start methods).
    """
    if not has_random_leads(candidates):
        return default_leads(candidates)
    if lead_sampling == "joint":
        n = next(len(c) for c in candidates if len(c) > 1)
        k = int(torch.randint(n, (1,)))
        return [c[k] if len(c) > 1 else c[0] for c in candidates]
    return [c[int(torch.randint(len(c), (1,)))] for c in candidates]


def select_per_variable(
    sources: Mapping[Hashable, TensorDict],
    keys: Sequence[Hashable],
    variables: Mapping[str, Sequence[str]],
) -> TensorDict:
    """Builds one unbatched TensorDict taking variable i from sources[keys[i]].

    sources: unbatched TensorDicts with the variable axis first, e.g. "surface"
        (n_surface, 1, lat, lon) and "level" (n_level, n_levels, lat, lon), all with
        the same variable layout. Keyed e.g. by time offset or by lead.
    keys: one source key per variable, in the canonical order.
    """
    flat = flat_variables(variables)
    if len(keys) != len(flat):
        raise ValueError(f"Got {len(keys)} keys for {len(flat)} variables.")
    if len(set(keys)) == 1:
        return sources[keys[0]]

    out = {}
    for group in GROUPS:
        if group not in variables:
            continue
        rows = [(j, k) for (g, j, _), k in zip(flat, keys) if g == group]
        out[group] = torch.stack([sources[k][group][j] for j, k in rows], dim=0)
    return TensorDict(out, batch_size=[])
