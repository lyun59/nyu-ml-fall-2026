"""Small CPU LSTM used in L001, the final refit and the O1 follow-up.

The output unit is percent return; callers divide by TARGET_MULTIPLIER before
reporting errors or returning a next-day simple-return prediction. Saving and
loading the final weights is handled by frozen_lstm.py.
"""

import torch
from torch import nn


TARGET_MULTIPLIER = 100.0
LSTM_HIDDEN_SIZE = 13
LSTM_DROPOUT = 0.1
LSTM_VARIANTS = ("full", "without_continuous_volume")


class LSTMReturnModel(nn.Module):
    """One unidirectional LSTM layer followed by dropout and a linear readout.

    initial_mean is in raw return units. It initializes a fitted intercept,
    not a feature scaler; all initial readout weights are zero, so predictions
    initially equal the supplied fitting-period mean regardless of inputs.
    """

    def __init__(self, input_size=22, hidden_size=13, dropout=0.1, initial_mean=0.0):
        super().__init__()
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.dropout_probability = float(dropout)
        self.lstm = nn.LSTM(self.input_size, self.hidden_size, num_layers=1,
                          batch_first=True, bidirectional=False)
        self.dropout = nn.Dropout(self.dropout_probability)
        self.head = nn.Linear(self.hidden_size, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, float(initial_mean) * TARGET_MULTIPLIER)

    def forward(self, inputs):
        if inputs.ndim != 3 or inputs.shape[-1] != self.input_size or inputs.shape[1] == 0:
            raise ValueError("LSTM inputs must have shape (batch, nonempty time, feature)")
        _, (hidden, _) = self.lstm(inputs)
        return self.head(self.dropout(hidden[-1])).squeeze(-1)
