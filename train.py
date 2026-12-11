"""Train BL3SS on on-the-fly Treble10 mixtures, then evaluate the best checkpoint on the test split.

    python train.py --config configs/bl3ss-1src.json
    python train.py --config configs/bl3ss-1src.json --only_eval [--ckpt path/to/ckpt.pkl]

Training (paper: Results > Training Details): Adam (lr 1e-4, no weight decay), batch size 16, cosine
learning-rate decay over `epoch` epochs, gradient clipping, and an exponential moving average (EMA) of
the weights. Validation (fixed held-out scenes) and checkpointing use the EMA weights; the checkpoint
with the lowest validation loss L_total is kept as <ckpt_path>/<nickname>_best.pkl and training stops
after `early_stopping_patience` epochs without improvement. The loss terms are logged as doa / dist /
det / total = L_DOA / L_dist / L_det / L_total (network/BL3SS.py).
"""
import argparse
import json
import os
import random
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset_multisrc import MultiSrcOnTheFlyDataset
from evaluate import evaluate
from network import BL3SS


def _read_json(path):
    """JSON config; a top-level "base" (path relative to this file) is loaded first and overridden
    key by key (nested dicts are merged)."""
    with open(path) as f:
        conf = json.load(f)
    base = conf.pop('base', None)
    if base is None:
        return conf

    def merge(a, b):
        out = dict(a)
        for k, v in b.items():
            out[k] = merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
        return out
    return merge(_read_json(os.path.join(os.path.dirname(path), base)), conf)


def load_config(path):
    """Flattened config: the keys of the dataset / network / training sections at top level."""
    conf = _read_json(path)
    flat = {}
    for section in ('dataset', 'network', 'training'):
        flat.update(conf[section])
    return flat


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ModelEMA:
    """EMA of all floating-point weights, decay min(ema_decay, (1 + n) / (10 + n)) at update n.
    BatchNorm running statistics and integer buffers are copied, not averaged."""
    def __init__(self, model, decay):
        self.decay, self.num_updates = decay, 0
        self.live = model.state_dict()                               # references to the live tensors
        self.shadow = {k: v.detach().clone().float() for k, v in self.live.items()}
        copied = lambda k, v: not v.dtype.is_floating_point or k.endswith(('running_mean', 'running_var'))
        self.avg_keys = [k for k, v in self.live.items() if not copied(k, v)]
        self.copy_keys = [k for k, v in self.live.items() if copied(k, v)]
        self.backup = None

    @torch.no_grad()
    def update(self):
        self.num_updates += 1
        d = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))
        for k in self.avg_keys:
            self.shadow[k].mul_(d).add_(self.live[k], alpha=1 - d)
        for k in self.copy_keys:
            self.shadow[k].copy_(self.live[k])

    def state_dict(self):
        return {k: self.shadow[k].clone().to(v.dtype) for k, v in self.live.items()}

    def swap_in(self, model):                                         # model <- EMA (keeps a backup)
        self.backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.state_dict())

    def swap_out(self, model):                                        # model <- backup
        model.load_state_dict(self.backup)
        self.backup = None


def to_device(batch, device):
    wave, y_doa = batch[0].to(device), batch[1].to(device)
    onoff = batch[2].to(device) if len(batch) > 2 else None
    return wave, y_doa, onoff


def run_epoch(conf, loader, net, device, epoch, optimizer=None, ema=None):
    """One pass over `loader`; trains when an optimizer is given. Returns the mean losses."""
    train = optimizer is not None
    net.train(train)
    sums = {}
    with torch.set_grad_enabled(train):
        for wave, y_doa, onoff in (to_device(b, device) for b in loader):
            losses = net.loss(net(wave), y_doa, onoff)
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + v.item() * conf['batch_size']
            if train:
                optimizer.zero_grad()
                losses['total'].backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), conf['grad_clip'])
                optimizer.step()
                ema.update()
    means = {k: v / len(loader.dataset) for k, v in sums.items()}
    print(f'[{datetime.now()}] epoch {epoch} {"train" if train else "val"} '
          + ' '.join(f'{k} {v:.4f}' for k, v in means.items()), flush=True)
    return means


def train(conf, net, device, ckpt_file):
    loaders = {}
    for split in ('train', 'val'):
        loaders[split] = DataLoader(MultiSrcOnTheFlyDataset(conf, split), batch_size=conf['batch_size'],
                                    shuffle=split == 'train', num_workers=conf['num_workers'],
                                    pin_memory=True, persistent_workers=conf['num_workers'] > 0)
    optimizer = torch.optim.Adam(net.parameters(), lr=conf['lr'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=conf['epoch'])
    ema = ModelEMA(net, conf['ema_decay'])
    best_loss, best_epoch, stale = float('inf'), -1, 0
    for epoch in range(conf['epoch']):
        run_epoch(conf, loaders['train'], net, device, epoch, optimizer, ema)
        ema.swap_in(net)
        val_loss = run_epoch(conf, loaders['val'], net, device, epoch)['total']
        ema.swap_out(net)
        if val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            torch.save({'epoch': epoch, 'best_loss': best_loss, 'state_dict': ema.state_dict(), 'conf': conf},
                       ckpt_file)
            print(f'[{datetime.now()}] new best val loss {best_loss:.6f} at epoch {epoch}', flush=True)
        else:
            stale += 1
            if stale >= conf['early_stopping_patience']:
                print(f'[{datetime.now()}] early stop: best val loss {best_loss:.6f} at epoch {best_epoch}')
                break
        scheduler.step()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--only_eval', action='store_true', help='skip training, evaluate the checkpoint')
    parser.add_argument('--ckpt', help='checkpoint to evaluate (default: <ckpt_path>/<nickname>_best.pkl)')
    args = parser.parse_args()

    conf = load_config(args.config)
    seed_everything(conf['seed'])
    device = torch.device('cuda')
    net = BL3SS(conf).to(device)
    print(f'[{datetime.now()}] BL3SS: {sum(p.numel() for p in net.parameters()):,} parameters')

    ckpt_file = args.ckpt or os.path.join(conf['ckpt_path'], conf['nickname'] + '_best.pkl')
    if not args.only_eval:
        if os.path.exists(ckpt_file):
            raise FileExistsError(f'{ckpt_file} exists; change `nickname` or remove it')
        os.makedirs(os.path.dirname(ckpt_file) or '.', exist_ok=True)
        train(conf, net, device, ckpt_file)

    state_dict = torch.load(ckpt_file, map_location='cpu', weights_only=False)['state_dict']
    net.load_state_dict({k.removeprefix('module.'): v for k, v in state_dict.items()})
    print(f'[{datetime.now()}] evaluating {ckpt_file}')
    evaluate(conf, net, device)
