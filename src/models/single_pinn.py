from .base import BaseModel, make_mlp


class SinglePINN(BaseModel):
    def __init__(
        self, domain=(-1.0, 1.0), hidden_dim=16, num_layers=2, activation="tanh", num_subdomains=4
    ):
        super().__init__(domain, num_subdomains)
        self.net = make_mlp(hidden_dim, num_layers, activation)

    def forward(self, x):
        return self.net(x)
