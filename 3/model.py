import math
import torch
import torch.nn as nn


def init_weights(module: nn.Module, init_type: str = "he"):
    # Initialize weights of Linear layers
    if isinstance(module, nn.Linear):
        fan_in = module.weight.shape[1]

        if init_type == "uniform":
            bound = 1.0 / math.sqrt(fan_in)
            nn.init.uniform_(module.weight, -bound, bound)

        elif init_type == "normal":
            nn.init.normal_(module.weight, mean=0.0, std=0.01)

        elif init_type == "he":
            nn.init.kaiming_normal_(module.weight, nonlinearity="relu")

        else:
            raise ValueError(f"Unknown init_type: {init_type}")

        if module.bias is not None:
            nn.init.zeros_(module.bias)


class MLP(nn.Module):
   # 2 hidden layers: 784->256 and 256->128 
    def __init__(self, input_dim=784, hidden_dims=(256, 128), num_classes=10, init_type="he", dropout_p=0.0):
        super().__init__()
        layers = []
        prev = input_dim

        for h in hidden_dims:
            layers.append(nn.Linear(prev, h)) # a fully connected layer
            layers.append(nn.ReLU()) # activation function
            if dropout_p > 0:
                layers.append(nn.Dropout(p=dropout_p)) # dropout layer
            prev = h

        layers.append(nn.Linear(prev, num_classes)) # output layer (logits)
        self.net = nn.Sequential(*layers)

        # Apply initialization
        self.apply(lambda m: init_weights(m, init_type=init_type))

    def forward(self, x):
        return self.net(x)
