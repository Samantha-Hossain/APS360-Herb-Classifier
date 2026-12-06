"""
train_resnet18.py  --  Baseline 2: ImageNet-pretrained ResNet-18, fine-tuned (transfer learning).

  input 224x224x3 -> ResNet-18 backbone (ImageNet weights) -> global avg pool -> 512-d feature
  -> new Linear(512, 5) -> class scores

  Phase 1 ("head"):      backbone frozen (BatchNorm statistics frozen too), only the new
                         5-way layer is trained.  AdamW lr 1e-3.
  Phase 2 ("fine-tune"): all layers trained at a lower learning rate (AdamW lr 1e-4,
                         cosine decay), early stopping on validation macro-F1.
  The weights of the epoch with the best validation macro-F1 (over both phases) are kept.

Protocol (--protocol, see herbs_common.py): "final" (default) trains on Roboflow + new-photo training
splits and selects on the mean of Roboflow-val and new-source-val macro-F1 -> results/resnet18_final*.
"progress" reproduces the progress-report model -> results/resnet18.*

Usage (from the Project folder):
    python models/train_resnet18.py                 # final protocol, seed 42
    python models/train_resnet18.py --seed 1        # -> results/resnet18_final_seed1.*
    python models/train_resnet18.py --freeze-early  # faster on CPU: conv1..layer2 stay frozen
Runs on GPU automatically if one is available (e.g. Google Colab).
"""
import argparse
import time

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

import herbs_common as hc


def freeze_bn(module):
    """Put BatchNorm layers whose parameters are frozen into eval mode (keep ImageNet statistics)."""
    for m in module.modules():
        if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head-epochs", type=int, default=3)
    ap.add_argument("--ft-epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-ft", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--freeze-early", action="store_true", help="keep conv1, layer1, layer2 frozen in phase 2")
    ap.add_argument("--seed", type=int, default=hc.SEED)
    ap.add_argument("--protocol", choices=hc.PROTOCOLS, default="final",
                    help="final = multi-source training + selection on Roboflow val and new-source val (adds "
                         "'_final' to the result names); progress = the progress-report setup")
    ap.add_argument("--data", default=str(hc.DATA))
    args = ap.parse_args()

    hc.set_seed(args.seed)
    device = hc.device_auto()
    print(f"Device: {device}   threads: {torch.get_num_threads()}")
    loaders = hc.make_loaders(args.batch, args.data, seed=args.seed, protocol=args.protocol)

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, len(hc.CLASSES))   # 512 -> 5
    model.to(device)
    criterion = nn.CrossEntropyLoss(weight=hc.class_weights(loaders["train"].dataset.labels).to(device))
    history, best = [], {"f1": -1.0, "epoch": 0, "state": None}

    def train_mode(m):
        m.train()
        freeze_bn(m)

    # ---- phase 1: new head only ----
    for p in model.parameters():
        p.requires_grad = False
    for p in model.fc.parameters():
        p.requires_grad = True
    print(f"\nPhase 1: training the new 5-way layer only ({hc.count_params(model, True):,} trainable parameters)")
    opt = torch.optim.AdamW(model.fc.parameters(), lr=args.lr_head, weight_decay=args.weight_decay)
    hc.fit(model, loaders, criterion, opt, args.head_epochs, device, history, best, "head",
           set_train_mode=train_mode)

    # ---- phase 2: fine-tune ----
    frozen = ("conv1", "bn1", "layer1", "layer2") if args.freeze_early else ()
    for name, p in model.named_parameters():
        p.requires_grad = not name.startswith(frozen)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"\nPhase 2: fine-tuning {'layer3, layer4, fc' if frozen else 'all layers'} "
          f"({hc.count_params(model, True):,} trainable parameters)")
    opt = torch.optim.AdamW(params, lr=args.lr_ft, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.ft_epochs)
    hc.fit(model, loaders, criterion, opt, args.ft_epochs, device, history, best, "fine-tune",
           scheduler=sched, patience=args.patience, set_train_mode=train_mode)

    settings = {k: v for k, v in vars(args).items() if k != "data"}
    settings.update(input="224x224x3 (random crop of 256 for training, centre crop for evaluation)",
                    pretrained="ImageNet (torchvision IMAGENET1K_V1)", feature_dim=512,
                    optimizer="AdamW", loss="class-weighted cross-entropy", device=str(device))
    name, label = "resnet18", "ResNet-18 (ImageNet, fine-tuned)"
    if args.protocol == "final":
        name += "_final"
        label += ", multi-source"
    if args.seed != hc.SEED:
        name += f"_seed{args.seed}"
        label += f" (seed {args.seed})"
    hc.finish(name, label, model, best, history, loaders, criterion, device,
              settings, extra={"n_params": hc.count_params(model)})


if __name__ == "__main__":
    t = time.time()
    main()
    print(f"Total time {(time.time() - t) / 60:.1f} min")
