
from pathlib import Path
import sys

import torch
from opacus.validators import ModuleValidator

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from models.cnn_lstm import CNNLSTM


def main():
    model = CNNLSTM()

    print("Checking original architecture...")

    errors = ModuleValidator.validate(
        model, strict=False
    )

    for error in errors:
        print("Compatibility issue:", error)

    # Convert incompatible modules to DP-compatible ones.
    dp_model = ModuleValidator.fix(model)

    # Fail if any incompatible layers remain.
    ModuleValidator.validate(
        dp_model, strict=True
    )

    print("\nConverted recurrent layer:")
    print(type(dp_model.lstm).__name__)

    # Verify forward propagation.
    x = torch.randn(2, 1035)
    logits = dp_model(x)

    assert logits.shape == (2,)
    assert torch.isfinite(logits).all()

    original_params = dict(model.named_parameters())
    private_params = dict(dp_model.named_parameters())

    assert original_params.keys() == private_params.keys()

    for name in original_params:
        assert (
            original_params[name].shape
            == private_params[name].shape
        ), f"Parameter shape mismatch: {name}"

    print("\nDP COMPATIBILITY TEST PASSED")


if __name__ == "__main__":
    main()
