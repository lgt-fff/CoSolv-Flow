"""Train CoSolvFlow using VBD's Waymax splits and optimizer."""
import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'VBD')]
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
import torch
import yaml
import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from lightning.pytorch.loggers import CSVLogger, WandbLogger
from torch.utils.data import DataLoader
from vbd.data.dataset import WaymaxDataset
from vbd.model.VBD import VBD
from cosolv.flow_model import CoSolvFlow


def read_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    cfg['anchor_path'] = str((ROOT / 'VBD' / cfg['anchor_path']).resolve())
    return cfg


def count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class Progress(pl.Callback):
    def on_train_batch_end(self, trainer, model, outputs, batch, batch_idx):
        if trainer.is_global_zero and (batch_idx + 1) % 10 == 0:
            print(f'epoch={trainer.current_epoch} step={trainer.global_step} loss={outputs["loss"].item():.6f}', flush=True)

    def on_train_epoch_end(self, trainer, model):
        if trainer.is_global_zero:
            keys = ('train/loss_epoch', 'val/loss', 'val/denoise_ADE')
            print(f'epoch={trainer.current_epoch}', {k: float(trainer.callback_metrics[k]) for k in keys}, flush=True)


def train(cfg):
    start = time.perf_counter()
    pl.seed_everything(cfg['seed'])
    torch.set_float32_matmul_precision('high')
    name = cfg['model_name'] + datetime.now().strftime('_%Y%m%d%H%M%S')
    path = Path(cfg['log_dir']) / name
    path.mkdir(parents=True, exist_ok=False)
    (path / 'config.yaml').write_text(yaml.safe_dump(cfg))
    loaders = []
    for split in ('train', 'val'):
        data = WaymaxDataset(cfg[split + '_data_path'], anchor_path=cfg['anchor_path'])
        if not len(data):
            raise ValueError('empty split: ' + split)
        loaders.append(DataLoader(data, batch_size=cfg['batch_size'], num_workers=cfg['num_workers'],
                                  pin_memory=True, shuffle=split == 'train'))
        print(split, len(data), 'scenes', len(loaders[-1]), 'batches')
    model = CoSolvFlow(cfg)
    params = count(model)
    base = count(VBD(dict(cfg, with_predictor=False, train_predictor=False)))
    print(f'run={path} CFM={params} VBD={base} precision={cfg.get("precision", "bf16-mixed")} GPU={torch.cuda.get_device_name()}')
    if cfg.get('use_wandb', False):
        logger = WandbLogger(name=name, project=cfg.get('project'), entity=cfg.get('username'), dir=str(path))
    else:
        logger = CSVLogger(str(path), name='CFM', version=1, flush_logs_every_n_steps=10)
    ckpt = ModelCheckpoint(dirpath=path, save_top_k=cfg.get('save_top_k', 2), save_last=True,
                           monitor='val/loss', mode='min', filename='epoch={epoch:02d}',
                           auto_insert_metric_name=False, save_on_train_epoch_end=False)
    trainer = pl.Trainer(max_epochs=cfg['epochs'], accelerator='gpu', devices=cfg['num_gpus'],
                         precision=cfg.get('precision', 'bf16-mixed'), gradient_clip_val=1.,
                         logger=logger, log_every_n_steps=10, num_sanity_val_steps=0,
                         callbacks=[Progress(), ckpt, LearningRateMonitor(logging_interval='step')],
                         enable_progress_bar=False)
    fit_start = time.perf_counter()
    trainer.fit(model, *loaders, ckpt_path=cfg.get('init_from'))
    torch.cuda.synchronize()
    end = time.perf_counter()
    print(f'best={ckpt.best_model_path} val_loss={float(ckpt.best_model_score):.8f}')
    print(f'last={ckpt.last_model_path}')
    print(f'fit_s={end-fit_start:.3f} total_s={end-start:.3f} steps={trainer.global_step} CFM={params} VBD={base}')
    print(f'peak_torch_allocated_MiB={torch.cuda.max_memory_allocated()/2**20:.2f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg', type=Path, required=True)
    for name in ('num_gpus', 'epochs', 'batch_size'):
        parser.add_argument('--' + name, type=int)
    opts = vars(parser.parse_args())
    cfg = read_config(opts.pop('cfg'))
    cfg.update({k: v for k, v in opts.items() if v is not None})
    train(cfg)
