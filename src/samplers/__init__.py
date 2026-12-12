from .global_rad import GlobalRADSampler
from .subdomain_quota_rad import SubdomainQuotaRADSampler
from .uniform import UniformSampler


def build_sampler(cfg, subdomain_bounds):
    keys = ("resample_every", "warmup_steps", "candidate_pool_size", "k", "c", "grad_alpha")
    options = {key: cfg[key] for key in keys}
    match cfg["name"]:
        case "uniform":
            return UniformSampler(resample_every=cfg["resample_every"])
        case "global_rad":
            return GlobalRADSampler(**options)
        case "subdomain_quota_rad":
            return SubdomainQuotaRADSampler(subdomain_bounds, cfg["min_quota_ratio"], **options)
        case name:
            raise ValueError(f"Unknown sampler: {name}")
