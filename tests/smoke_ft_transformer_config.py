import argparse
from pathlib import Path

import hydra
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from diffusion_policy.common.pytorch_util import dict_apply


def load_config(config_path: Path):
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    cfg = OmegaConf.load(config_path)
    task_path = (config_path.parent / cfg.task).resolve()
    cfg.task = OmegaConf.load(task_path)
    return cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()

    cfg = load_config(args.config.resolve())
    cfg.task.dataset.max_train_episodes = 1
    cfg.task.dataset.preload_images = False

    dataset = hydra.utils.instantiate(cfg.task.dataset)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    batch = None
    batch_index = None
    for index, candidate in enumerate(dataloader):
        if candidate["obs"]["ft_mask"].any():
            batch = candidate
            batch_index = index
            break
    if batch is None:
        raise RuntimeError("No batch with any valid FT samples was found.")
    normalizer = dataset.get_normalizer()
    policy = hydra.utils.instantiate(cfg.policy)
    policy.set_normalizer(normalizer)

    device = torch.device(args.device)
    policy.to(device)
    batch = dict_apply(batch, lambda x: x.to(device))

    torch.cuda.reset_peak_memory_stats(device)
    policy.train()
    loss = policy.compute_loss(batch)
    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite loss: {loss.item()}")
    loss.backward()
    torch.cuda.synchronize(device)

    obs = batch["obs"]
    trainable_grad_count = sum(
        1
        for parameter in policy.parameters()
        if parameter.requires_grad and parameter.grad is not None
    )
    print(f"config={args.config.name}")
    print(f"batch_index={batch_index}")
    for key, value in obs.items():
        print(f"obs[{key}] shape={tuple(value.shape)} dtype={value.dtype}")
    print(f"action shape={tuple(batch['action'].shape)} dtype={batch['action'].dtype}")
    print(f"ft_mask_valid_ratio={obs['ft_mask'].float().mean().item():.6f}")
    print(f"encoder_output_shape={policy.obs_encoder.output_shape()}")
    print(f"action_dim={policy.action_dim}")
    print(f"loss={loss.item():.6f}")
    print(f"trainable_parameters_with_grad={trainable_grad_count}")
    print(
        "peak_cuda_memory_mib="
        f"{torch.cuda.max_memory_allocated(device) / (1024 ** 2):.1f}"
    )


if __name__ == "__main__":
    main()
