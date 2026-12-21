"""Category profiles (config/category_profiles.yaml) merged over their defaults. Profile keys equal category_l1 values."""

from functools import lru_cache

from backend.app import config
from backend.app.retrieve.plan import QueryPlan


@lru_cache(maxsize=None)
def _profiles() -> tuple[dict, dict]:
    raw = config.category_profiles()
    return raw.get("defaults") or {}, raw.get("profiles") or {}


def get_profile(name: str | None) -> dict:
    """The named profile over the defaults; None or an unknown name gives the defaults only.
    Dicts merge one level deep (rank), lists are joined (hard_by_default)."""
    defaults, profiles = _profiles()
    out = {"key": None}
    for src in (defaults, profiles.get(name) or {}):
        for k, v in src.items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = {**out[k], **v}
            elif isinstance(v, list) and isinstance(out.get(k), list):
                out[k] = list(dict.fromkeys(out[k] + v))
            else:
                out[k] = v
    if name in profiles:
        out["key"] = name
    return out


def profile_for_group(category_l1: str | None) -> dict:
    """Profile of a product's group, for per-candidate rules when a page mixes groups."""
    return get_profile(category_l1)


def weights_for(plan: QueryPlan, presets: dict) -> dict:
    """Fusion weights {"img", "txt", "sparse"}: the plan's, else the profile's, else the default preset."""
    prof = get_profile(plan.profile)
    if plan.weights is not None:
        w = plan.weights.model_dump()
    elif prof.get("weights"):
        w = dict(prof["weights"])
    else:
        w = dict(presets["default"])
    if prof.get("image_role") == "minimal":
        w["img"] = 0.0        # the image list never runs for these groups
    return w
