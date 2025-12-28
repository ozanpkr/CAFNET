import torch

from src.dataset import CustomDataset
from src.model import ResNet18Attention
from src.trainer import Trainer


def main():
    custom_dataset = CustomDataset(root_dir="dataset")
    exp_id = f"ResNet18Attention-{str(52)}"
    model = ResNet18Attention(num_classes=custom_dataset.num_classes)
    trainer = Trainer(
        model=model,
        dataset=custom_dataset,
        exp_key=exp_id,
        epochs=30,
        use_doppnet=True
    )
    trainer.train()
    trainer.test(model_path="", test_loader=custom_dataset.test_loader)
    del trainer
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
