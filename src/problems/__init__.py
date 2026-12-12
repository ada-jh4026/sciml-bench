from .burgers import Burgers1D
from .multiscale import Multiscale1D
from .poisson import Poisson1D


def build_problem(cfg):
    mode = cfg["bc_mode"]
    match cfg["name"]:
        case "poisson_1d":
            return Poisson1D(bc_mode=mode)
        case "multiscale_1d":
            return Multiscale1D(cfg["omega1"], cfg["omega2"], bc_mode=mode)
        case "burgers_1d":
            return Burgers1D(cfg["nu"], bc_mode=mode)
        case name:
            raise ValueError(f"Unknown problem: {name}")
