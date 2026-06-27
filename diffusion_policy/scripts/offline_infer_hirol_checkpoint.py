import argparse
import json
from pathlib import Path

import dill
import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.workspace.base_workspace import BaseWorkspace


OmegaConf.register_new_resolver("eval", eval, replace=True)


def _move_batch_to_device(batch, device):
    return dict_apply(batch, lambda x: x.to(device, non_blocking=True))


def _new_metric():
    return {"sse": 0.0, "count": 0}


def _update_metric(metric, pred, target):
    diff = pred - target
    metric["sse"] += float(torch.sum(diff * diff).detach().cpu())
    metric["count"] += int(diff.numel())


def _finish_metric(metric):
    if metric["count"] == 0:
        return None
    return metric["sse"] / metric["count"]


def _component_slices(cfg):
    components = OmegaConf.select(cfg, "shape_meta.action.components", default={})
    result = {}
    for name, bounds in components.items():
        start, end = int(bounds[0]), int(bounds[1])
        result[name] = slice(start, end)
    return result


def _make_dataloader(cfg, split, batch_size, num_workers, max_train_episodes, device):
    dataset_cfg = cfg.task.dataset
    dataset_cfg.preload_images = False
    if "load_result_add" in dataset_cfg:
        dataset_cfg.load_result_add = "ram"
    if max_train_episodes is not None:
        dataset_cfg.max_train_episodes = max_train_episodes

    dataset = hydra.utils.instantiate(dataset_cfg)
    if split == "val":
        dataset = dataset.get_validation_dataset()

    if len(dataset) == 0:
        raise RuntimeError(f"{split} dataset is empty; cannot run offline inference.")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available() and str(device).startswith("cuda"),
    )


def _load_policy(checkpoint, output_dir, device, use_ema):
    payload = torch.load(open(checkpoint, "rb"), pickle_module=dill)
    cfg = payload["cfg"]
    cls = hydra.utils.get_class(cfg._target_)
    workspace: BaseWorkspace = cls(cfg, output_dir=str(output_dir))
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)

    policy = workspace.ema_model if use_ema and cfg.training.use_ema else workspace.model
    policy.to(device)
    policy.eval()
    return cfg, policy


def main():
    parser = argparse.ArgumentParser(
        description="Run offline inference for a Hirol image+FT checkpoint on dataset samples."
    )
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--split", choices=["val", "train"], default="val")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=20)
    parser.add_argument("--max-train-episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--save-samples", type=int, default=4)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device)
    cfg, policy = _load_policy(
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        device=device,
        use_ema=not args.no_ema,
    )
    dataloader = _make_dataloader(
        cfg=cfg,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_train_episodes=args.max_train_episodes,
        device=device,
    )

    full_metrics = {"action_pred": _new_metric(), "action": _new_metric()}
    component_metrics = {
        "action_pred": {name: _new_metric() for name in _component_slices(cfg)},
        "action": {name: _new_metric() for name in _component_slices(cfg)},
    }
    saved = {"pred_action": [], "pred_action_pred": [], "gt_action": []}
    saved_count = 0
    evaluated_batches = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if batch_idx >= args.max_batches:
                break
            evaluated_batches += 1
            batch = _move_batch_to_device(batch, device)
            result = policy.predict_action(batch["obs"])

            pred_action_pred = result["action_pred"]
            gt_action_pred = batch["action"][:, : pred_action_pred.shape[1], :]
            _update_metric(full_metrics["action_pred"], pred_action_pred, gt_action_pred)

            start = policy.n_obs_steps - 1
            end = start + policy.n_action_steps
            pred_action = result["action"]
            gt_action = batch["action"][:, start:end, :]
            _update_metric(full_metrics["action"], pred_action, gt_action)

            for name, action_slice in _component_slices(cfg).items():
                _update_metric(
                    component_metrics["action_pred"][name],
                    pred_action_pred[..., action_slice],
                    gt_action_pred[..., action_slice],
                )
                _update_metric(
                    component_metrics["action"][name],
                    pred_action[..., action_slice],
                    gt_action[..., action_slice],
                )

            remaining = args.save_samples - saved_count
            if remaining > 0:
                take = min(remaining, pred_action.shape[0])
                saved["pred_action"].append(pred_action[:take].detach().cpu().numpy())
                saved["pred_action_pred"].append(
                    pred_action_pred[:take].detach().cpu().numpy()
                )
                saved["gt_action"].append(gt_action[:take].detach().cpu().numpy())
                saved_count += take

    metrics = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "seed": args.seed,
        "batches": evaluated_batches,
        "mse": {
            name: _finish_metric(metric) for name, metric in full_metrics.items()
        },
        "component_mse": {
            group: {
                name: _finish_metric(metric)
                for name, metric in metrics_by_name.items()
            }
            for group, metrics_by_name in component_metrics.items()
        },
    }

    metrics_path = args.output_dir / "offline_inference_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True))

    if saved["pred_action"]:
        np.savez_compressed(
            args.output_dir / "offline_inference_samples.npz",
            pred_action=np.concatenate(saved["pred_action"], axis=0),
            pred_action_pred=np.concatenate(saved["pred_action_pred"], axis=0),
            gt_action=np.concatenate(saved["gt_action"], axis=0),
        )

    print(json.dumps(metrics, indent=2, sort_keys=True))
    print(f"metrics_path={metrics_path}")


if __name__ == "__main__":
    main()
