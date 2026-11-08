
"""
CNN-LSTM architecture for electricity theft detection.

Input:
    X: [batch_size, sequence_length]

Output:
    logits: [batch_size]

Use BCEWithLogitsLoss or a compatible focal loss for training.
Apply torch.sigmoid(logits) only for probability inference.
"""

import torch
from torch import nn


class CNNLSTM(nn.Module):
    def __init__(
        self,
        conv1_channels: int = 32,
        conv2_channels: int = 64,
        lstm_hidden_size: int = 64,
        lstm_layers: int = 1,
        dense_units: int = 32,
        dropout: float = 0.3,
    ):
        super().__init__()

        if lstm_layers < 1:
            raise ValueError("lstm_layers must be at least 1.")

        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1).")

        self.features = nn.Sequential(
            nn.Conv1d(
                in_channels=1,
                out_channels=conv1_channels,
                kernel_size=7,
                padding=3,
            ),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(
                in_channels=conv1_channels,
                out_channels=conv2_channels,
                kernel_size=5,
                padding=2,
            ),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
        )

        self.lstm = nn.LSTM(
            input_size=conv2_channels,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden_size, dense_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dense_units, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept [B, T] or [B, 1, T].
        if x.ndim == 2:
            x = x.unsqueeze(1)

        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError(
                "Expected input shape [B, T] or [B, 1, T], "
                f"received {tuple(x.shape)}."
            )

        if x.shape[-1] < 4:
            raise ValueError(
                "Sequence length must be at least 4."
            )

        # CNN: [B, 1, T] -> [B, C, T_reduced]
        x = self.features(x)

        # LSTM: [B, C, T_reduced] -> [B, T_reduced, C]
        x = x.transpose(1, 2).contiguous()

        # output: [B, T_reduced, hidden_size]
        # h_n: [num_layers, B, hidden_size]
        _, (h_n, _) = self.lstm(x)

        # Last layer's final hidden state: [B, hidden_size]
        x = h_n[-1]

        # One logit per consumer: [B]
        logits = self.classifier(x).squeeze(-1)

        return logits

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return theft-class probabilities."""
        was_training = self.training
        try:
            self.eval()
            logits = self.forward(x)
            return torch.sigmoid(logits)
        finally:
            self.train(was_training)


if __name__ == "__main__":
    model = CNNLSTM()
    dummy_input = torch.randn(4, 1035)

    output = model(dummy_input)

    print(model)
    print("\nInput shape:", tuple(dummy_input.shape))
    print("Output shape:", tuple(output.shape))
    print("Probabilities:", torch.sigmoid(output))
    print(
        "Trainable parameters:",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
