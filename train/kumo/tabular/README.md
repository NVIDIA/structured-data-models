# Minimal Kumo tabular training

From the repository root:

```sh
python -m train.kumo.tabular.train --task classification --output runs/random-cls
python -m train.kumo.tabular.train --task regression --output runs/random-reg
```

The script trains a small model from scratch for 20 AdamW updates on independent random features and targets. It uses 64 context rows, 32 query rows, learning rate `1e-4`, and CUDA when available. These initial settings are fixed in the script. Random targets exercise the loop; loss convergence is not expected. Features and regression targets are standardized using context statistics. The output directory must be new.

Load the checkpoint with the public model API:

```python
import torch
import sdm

checkpoint = torch.load("runs/random-cls/model.pt", weights_only=True)
model = sdm.models.KumoTabular(
    task=checkpoint["task"], size="small", pretrained=False
)
model.load_state_dict(checkpoint["model"])
```
