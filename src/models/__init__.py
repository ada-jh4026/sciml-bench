from .fbpinn import FBPINN
from .single_pinn import SinglePINN


def build_model(cfg, domain):
    options = {
        key: cfg[key] for key in ("hidden_dim", "num_layers", "activation", "num_subdomains")
    }
    match cfg["name"]:
        case "single_pinn":
            return SinglePINN(domain, **options)
        case "fbpinn":
            return FBPINN(domain, overlap_ratio=cfg["overlap_ratio"], **options)
        case name:
            raise ValueError(f"Unknown model: {name}")
