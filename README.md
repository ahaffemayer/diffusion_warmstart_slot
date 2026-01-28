# Diffusion Warmstart Slot

[![Paper](https://img.shields.io/badge/Paper-IEEE%20RA--L-blue)](https://ahaffemayer.github.io/diffusion_warmstart_slot/)
[![Dataset](https://img.shields.io/badge/Dataset-OSF-green)](https://osf.io/jsr7u/?view_only=92190681e4134f6798f1105ff63f7b56)

Official implementation of **"Warm-Starting Collision-Free Model Predictive Control With Object-Centric Diffusion"** published in IEEE Robotics and Automation Letters (2026).

## Overview

This repository provides a method for generating collision-free robot trajectories using:
- **Slot Attention** for object-centric scene understanding
- **Diffusion Models** for trajectory generation
- **Model Predictive Control (MPC)** for trajectory refinement

The approach warm-starts MPC with trajectories predicted by a diffusion model conditioned on visual scene representations, significantly improving convergence speed and success rates in cluttered environments.

## 📦 Installation

### Quick Start with UV (Recommended)

```bash
# Install uv if you haven't already
pip install uv

# Clone the repository
git clone https://github.com/yourusername/diffusion_warmstart_slot.git
cd diffusion_warmstart_slot

# Install dependencies (handled automatically by uv)
```

### Alternative: Standard Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Docker Installation

```bash
docker build -t diffusion_warmstart_slot .
docker run -p 7000:7000 --rm -it diffusion_warmstart_slot
```

## 📥 Download Resources

### Pretrained Models and Example Data

Download the example resources needed to run the demo:

```bash
curl -L "https://osf.io/download/jyvfa/?view_only=92190681e4134f6798f1105ff63f7b56" -o resources.zip
unzip resources.zip
```

This includes:
- Pretrained Slot Attention model
- Pretrained Diffusion Transformer model
- Example trajectories and scenes
- Configuration files

### Training Data (Optional)

For retraining models with our dataset:

```bash
curl -L "https://osf.io/download/jyvfa/?view_only=92190681e4134f6798f1105ff63f7b56" -o training_resources.zip
unzip training_resources.zip
```

**Note:** The training data download URL appears to be the same as resources. Please verify the correct link.

## 🚀 Quick Start

### Running the Example

1. **Start the visualization server** (in a separate terminal):
   ```bash
   uv run meshcat-server
   ```
   
   Open the printed URL (typically `http://127.0.0.1:7000`) in your browser.

2. **Run the example**:
   ```bash
   uv run examples/main_shelf_slot_attention.py
   ```

3. **Interact with the visualization**: The script will display predicted and refined trajectories interactively in the MeshCat viewer.

### What to Expect

The example demonstrates:
- Scene setup with shelves and random obstacles
- Visual scene encoding using Slot Attention
- Trajectory prediction using the Diffusion Transformer
- Trajectory refinement using Optimal Control Problem (OCP)
- Interactive 3D visualization of the robot motion

## 🏗️ Project Structure

```
diffusion_warmstart_slot/
├── diffusion_warmstart_slot/
│   ├── slot_attention/          # Slot Attention implementation
│   ├── diffusion_transformer/    # Diffusion model for trajectories
│   └── utils/
│       └── panda/                # Robot utilities and environments
├── examples/
│   └── main_shelf_slot_attention.py  # Main example script
├── scripts/
│   ├── train_slot.sh             # Training script for Slot Attention
│   ├── train_diffusion.sh        # Training script for Diffusion model
│   └── config/
│       └── diffusion_params.yml  # Configuration for training
├── resources/                     # Downloaded pretrained models and data
└── README.md
```

## 🎓 Training Your Own Models

### Training Slot Attention

```bash
# Generate image dataset for your scene
# (You'll need to create images following the data format)

# Train the model
bash scripts/train_slot.sh
```

### Training Diffusion Model

1. **Prepare your data**: Update `scripts/config/diffusion_params.yml` with paths to your trajectories and scene data.

2. **Run training**:
   ```bash
   bash scripts/train_diffusion.sh
   ```

The training uses PyTorch Lightning for easy experimentation and checkpointing.

## 🔧 Configuration

Key configuration files:
- `resources/shelf_example/config/scenes.yaml`: Scene setup and obstacle configuration
- `scripts/config/diffusion_params.yml`: Diffusion model hyperparameters and data paths

Modify these to adapt the system to your own environments and tasks.

## 📊 Reproducing Paper Results

To reproduce the results from our paper:

1. Download the full training dataset (see [Download Resources](#-download-resources))
2. Use the provided training scripts with default configurations
3. Evaluate on the test scenes included in the dataset

Detailed evaluation scripts and benchmarks will be added in future releases.

## 🛠️ Requirements

Core dependencies:
- Python ≥ 3.8
- PyTorch ≥ 1.12
- Pinocchio (robot dynamics)
- MeshCat (visualization)
- PyTorch Lightning (training)
- See `requirements.txt` for full list

## 📖 Citation

If you find this work useful in your research, please cite:

```bibtex
@article{haffemayer_warmstarting_2026,
  title   = {Warm-Starting Collision-Free Model Predictive Control With Object-Centric Diffusion},
  author  = {Haffemayer, Arthur and Chapin, Alexandre and Jordana, Armand and
             Wojciechowski, Krzysztof and Lamiraux, Florent and
             Mansard, Nicolas and Petrik, Vladimir},
  journal = {IEEE Robotics and Automation Letters},
  year    = {2026}
}
```

## 📝 License

[Add your license information here]

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

## 📧 Contact

For questions or issues, please:
- Open an issue on GitHub
- Contact the authors (see paper for email addresses)
- Visit the [project website](https://ahaffemayer.github.io/diffusion_warmstart_slot/)

## 🙏 Acknowledgments

[Add acknowledgments for funding, collaborators, or resources used]

## 📚 Additional Resources

- **Paper**: [Project Website](https://ahaffemayer.github.io/diffusion_warmstart_slot/)
- **Dataset**: [OSF Repository](https://osf.io/jsr7u/?view_only=92190681e4134f6798f1105ff63f7b56)
- **Issues**: [GitHub Issues](https://github.com/yourusername/diffusion_warmstart_slot/issues)

---

**Note**: This is research code. While we strive for clarity and reproducibility, some rough edges may remain. Please report any issues you encounter!
