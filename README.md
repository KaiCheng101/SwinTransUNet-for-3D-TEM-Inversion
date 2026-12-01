# SwinTransUNet for 3D TEM Inversion

This repository accompanies the manuscript “Three-Dimensional Transient Electromagnetic Inversion Using SwinTransUNet” submitted to Geophysics. It contains the neural-network implementation and a trained checkpoint for investigating data-driven reconstruction of three-dimensional (3D) subsurface resistivity models from transient electromagnetic (TEM) responses.

## Repository contents

| File | Description |
| --- | --- |
| `3D_inv_net_TUnet.ipynb` | Jupyter notebook containing the network architecture, training and validation steps, loss functions, optimizer configuration, and training-history plotting. |
| `best_model.ckpt` | PyTorch Lightning checkpoint provided with this release. |
| `test_results/` | Inversion results for 200 test examples. |

The notebook in this release defines a PyTorch Lightning module named `TransformerUNet` (the implementation used for the SwinTransUNet study). It combines convolutional encoder–decoder components, residual blocks, channel attention, and a window-based Transformer block.

## Model configuration

The default model constructor in the supplied notebook specifies:

| Parameter | Value |
| --- | --- |
| Input channels (TEM time channels) | 40 |
| Output channels (resistivity depth channels) | 10 |
| Embedding dimension | 128 |
| Transformer depth | 8 |
| Dropout rate | 0.1 |
| Optimizer | Adam |
| Initial learning rate | 0.005 |
| Exponential learning-rate factor | 0.996 |
| Maximum training epochs configured | 600 (subject to early stopping) |

These are configuration values read from the supplied notebook, not independently verified settings of every experiment reported in the manuscript.

## Software environment

The notebook imports Python packages including `torch`, `pytorch_lightning`, `lightning`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, and `torchmetrics`. Jupyter Notebook or JupyterLab is needed to open the `.ipynb` file. The provided training configuration requests one GPU.


## Using the notebook and checkpoint

1. Install the documented and compatible Python environment, including PyTorch Lightning and the other imported dependencies.
2. Open `3D_inv_net_TUnet.ipynb` in Jupyter.
3. Run the imports and model-definition cells to make `TransformerUNet` available.
4. To load the provided checkpoint for inference, use the following example, adjusting the checkpoint path as required:

```python
import torch

model = TransformerUNet.load_from_checkpoint(
    "best_model.ckpt",
    map_location="cpu",
)
model.eval()

# Provide TEM input tensor with shape [batch_size, 40, 11, 11].
# with torch.no_grad():
#     prediction = model(input_tensor)
```

## Generation of synthetic training data

The synthetic training dataset was generated through a combination of stochastic medium modeling and three-dimensional transient electromagnetic (TEM) forward simulation. Specifically, the subsurface resistivity models were constructed using a stochastic medium modeling approach based on the methodology described by Li et al. (2014), while the corresponding TEM responses were calculated using the 3D finite-difference forward modeling method described by Li and Cheng (2023). These references provide the methodological basis for generating the synthetic training data used in this study.

References
Li, J., Zeng, Z., Chen, L., et al., 2014. Estimation of mixed soil water content by impedance inversion of GPR data. 15th International Conference on Ground Penetrating Radar (GPR), Brussels, Belgium.
Li, F., and Cheng, J., 2023. 3D finite-difference transient electromagnetic modeling with a whole-space initial field. Geophysics, 88(3), F15–F27.

## Citation

If you use this implementation, please cite the associated manuscript once its final bibliographic details are available:

Three-Dimensional Transient Electromagnetic Inversion Using SwinTransUNet, Geophysics.

## License

The source code and trained model weights provided in this repository are made available for non-commercial academic and scientific research purposes only. Users are permitted to use, reproduce, and modify the materials for research and educational activities, provided that appropriate acknowledgment is given and the associated publication is cited.

Commercial use, distribution for commercial purposes, or incorporation into commercial products or services requires prior written permission from the copyright holder.

The accompanying datasets are provided under the Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0) license.

