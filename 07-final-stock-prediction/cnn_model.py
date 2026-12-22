"""Small causal CNN used in the C001 development experiment.

The output unit is percent return; callers divide by TARGET_MULTIPLIER before
reporting errors. Weights are never saved or loaded here: every fit happens in
the notebook run.
"""

import torch
from torch import nn
from torch.nn import functional as F


TARGET_MULTIPLIER = 100.0
CNN_CHANNELS = 10
CNN_KERNEL_SIZE = 3
CNN_DILATIONS = (1, 2, 4, 8, 16)
CNN_RECEPTIVE_FIELD = 1 + (CNN_KERNEL_SIZE - 1) * sum(CNN_DILATIONS)
CNN_DROPOUT = 0.1
CNN_VARIANTS = ("full", "without_continuous_volume")


class CausalCNNReturnModel(nn.Module):
    """Five left-padded causal filters and a last-time linear readout.

    The nominal receptive field is 63 rows. Development inputs supply only
    60 feature rows, so earlier positions are zero-padded, never read from
    extra history. Each layer uses ReLU; only the final readout uses dropout.
    initial_mean is a fitted intercept in raw return units, not a scaler.
    """

    def __init__(self, input_size=22, channels=10, kernel_size=3,
                 dilations=(1, 2, 4, 8, 16), dropout=0.1, initial_mean=0.0):
        super().__init__()
        self.input_size = int(input_size)
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.dilations = tuple(int(value) for value in dilations)
        self.dropout_probability = float(dropout)
        if (min(self.input_size, self.channels, self.kernel_size) < 1
                or not self.dilations or min(self.dilations) < 1):
            raise ValueError("CNN dimensions and dilations must be positive")
        self.receptive_field = 1 + (self.kernel_size - 1) * sum(self.dilations)
        self.convs = nn.ModuleList([
            nn.Conv1d(self.input_size if index == 0 else self.channels,
                      self.channels, kernel_size=self.kernel_size,
                      dilation=dilation, padding=0)
            for index, dilation in enumerate(self.dilations)
        ])
        self.dropout = nn.Dropout(self.dropout_probability)
        self.head = nn.Linear(self.channels, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, float(initial_mean) * TARGET_MULTIPLIER)

    def forward_features(self, inputs):
        """Return (batch, time, channel) states without looking right in time."""
        if inputs.ndim != 3 or inputs.shape[-1] != self.input_size or inputs.shape[1] == 0:
            raise ValueError("CNN inputs must have shape (batch, nonempty time, feature)")
        hidden = inputs.transpose(1, 2)
        for convolution, dilation in zip(self.convs, self.dilations):
            hidden = F.relu(convolution(F.pad(hidden, ((self.kernel_size - 1) * dilation, 0))))
        return hidden.transpose(1, 2)

    def forward(self, inputs):
        hidden = self.forward_features(inputs)
        return self.head(self.dropout(hidden[:, -1, :])).squeeze(-1)
