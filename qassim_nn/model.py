"""The network: a multi-layer perceptron that returns logits."""

from torch import nn


def make_mlp(n_in: int, n_classes: int, hidden: list[int],
             dropout: float = 0.0) -> nn.Sequential:

    layers, d = [], n_in

    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]

        if dropout:
            layers.append(nn.Dropout(dropout))

        d = h

    layers.append(nn.Linear(d, n_classes))

    return nn.Sequential(*layers)