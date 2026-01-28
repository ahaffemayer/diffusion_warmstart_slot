import torch
from pytorch_lightning.cli import LightningCLI
from src.diffusion_warmstart_slot.diffusion_transformer.datasets.data_module import SlotDataModule
from diffusion_warmstart_slot.diffusion_transformer.models.wrapper_models.model_slot_attention import ModelSlotAttention


if __name__ == "__main__":
    cli = LightningCLI(
        ModelSlotAttention,
        datamodule_class=SlotDataModule,
        trainer_defaults={
            "log_every_n_steps": 1,
            "max_epochs": 3,
            "accelerator": "gpu" if torch.cuda.is_available() else "cpu",
            "devices": 1,
        },
    )
    
    
    