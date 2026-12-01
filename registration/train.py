"""Train a coarse-to-fine Siamese matcher using known relative image transforms."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18
from torchvision.models.resnet import BasicBlock

from prepare import SIZE, transform, warp

COARSE, FINE = 16, 4


class ResNet32(nn.Module):
    """Narrow CIFAR-style stages with a stride-four stem for ROI matching."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = self._stage(16, 16, 1)
        self.layer2 = self._stage(16, 32, 2)
        self.layer3 = self._stage(32, 64, 2)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu')

    @staticmethod
    def _stage(in_channels, channels, stride):
        shortcut = None
        if stride != 1:
            shortcut = nn.Sequential(
                nn.Conv2d(in_channels, channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(channels),
            )
        return nn.Sequential(
            BasicBlock(in_channels, channels, stride, downsample=shortcut),
            *(BasicBlock(channels, channels) for _ in range(4)),
        )


BACKBONES = {
    'resnet18': (resnet18, (64, 128, 256)),
    'resnet32': (ResNet32, (16, 32, 64)),
}


def geometry(rng, amplitude=1):
    width, height = SIZE
    center = np.array([width/2, height/2])
    theta = rng.uniform(-5, 5) * np.pi/180 * amplitude
    scale = np.exp(rng.uniform(-0.10, 0.10) * amplitude)
    a, b = scale * np.array([np.cos(theta), np.sin(theta)])
    linear = np.array([[a, -b], [b, a]])
    shift = rng.uniform(-1, 1, 2) * [0.075*width, 0.11*height] * amplitude
    matrix = np.eye(3)
    matrix[:2, :2] = linear
    matrix[:2, 2] = center - linear @ center + shift
    return matrix


def appearance(image, source_mask, rng, strong):
    h, w = image.shape
    gain = rng.uniform(0.60, 1.36)
    result = image.astype(np.float32) * gain + rng.uniform(-24, 24)
    if rng.random() < 0.60:
        x, y = np.arange(w), np.arange(h)[:, None]
        stripe = np.exp(-((y - rng.uniform(0, h) - (x-w/2)*rng.uniform(-0.13, 0.13)) /
                          rng.uniform(7, 55))**2)
        taper = np.exp(-((x-rng.uniform(0, w))/rng.uniform(140, 550))**2)
        result += rng.uniform(-85, 118) * stripe * taper
    if rng.random() < 0.40:
        result = cv2.GaussianBlur(result, (0, 0), rng.uniform(0.35, 2.2))
    if rng.random() < 0.55:
        result += rng.normal(0, rng.uniform(1, 7), image.shape)
    valid = source_mask.copy()
    if strong and rng.random() < 0.22:
        x0, y0 = int(rng.integers(0, w)), int(rng.integers(15, h-15))
        x1, y1 = x0 + int(rng.integers(28, 160)), y0 + int(rng.integers(19, 100))
        result[y0:y1, x0:x1] = rng.uniform(8, 243)
        valid[y0:y1, x0:x1] = 0
    return np.clip(result, 0, 255).astype(np.uint8), valid


@lru_cache(maxsize=80)
def read_gray(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image


def visible(mask, points):
    xy = np.rint(points).astype(int)
    inside = ((xy >= 2) & (xy < np.array(SIZE)-2)).all(1)
    xy = np.clip(xy, 0, np.array(SIZE)-1)
    return inside & (mask[xy[:, 1], xy[:, 0]] == 255)


class Pairs(Dataset):
    def __init__(self, data, split, count, seed, template_ratio=0.20, amplitude=1.0, weak_ratio=0.0):
        self.data, self.split, self.count, self.seed = data, split, count, seed
        self.ratio, self.amplitude = template_ratio, amplitude
        self.manifest = json.loads((data/'manifest.json').read_text())
        self.crops = [r['crop'] for r in self.manifest['records']
                      if r['split'] == split and not r['partial'] and r['matched']]
        if not self.crops:
            raise ValueError(f'No detector-confirmed complete crops for {split}')
        self.weak_ratio = weak_ratio
        self.weak_pairs = (json.loads((data/'weak_pairs.json').read_text()) if weak_ratio else [])
        if weak_ratio and (split != 'train' or not self.weak_pairs):
            raise ValueError('Weak labels must exist and come from training groups')
        self.anchors = np.asarray(self.manifest['anchors'])

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        rng = np.random.default_rng(self.seed + index)
        if self.weak_pairs and rng.random() < self.weak_ratio:
            return self.weak_pair(rng)
        template = rng.random() < self.ratio
        if template:
            image = read_gray(self.data/'template.png')
            mask = read_gray(self.data/'template-mask.png')
        else:
            name = self.crops[int(rng.integers(len(self.crops)))]
            image = read_gray(self.data/'crops'/name)
            mask = read_gray(self.data/'mask'/(Path(name).stem+'.png'))
        w, h = SIZE
        points = np.vstack([rng.uniform([18, 18], [202, h-18], (4, 2)),
                            rng.uniform([w-204, 20], [w-20, h-20], (4, 2)),
                            rng.uniform([202, 20], [w-204, h-20], (4, 2))])
        if template:
            points[[0, 4, 5]] = self.anchors
        a = geometry(rng, 0.5*self.amplitude)
        b = geometry(rng, 0.8*self.amplitude)
        image_a, _ = appearance(warp(image, a, mode=cv2.BORDER_REFLECT_101), warp(mask, a), rng, False)
        image_b, mask_b = appearance(warp(image, b, mode=cv2.BORDER_REFLECT_101), warp(mask, b), rng, True)
        source = transform(a, points)
        target = transform(b @ np.linalg.inv(a), source)
        in_source = visible(warp(mask, a), source)
        in_target = visible(mask_b, target)
        return (image_a[None], image_b[None], source.astype('float32'), target.astype('float32'),
                in_source, in_source & in_target)


    def weak_pair(self, rng):
        row = self.weak_pairs[int(rng.integers(len(self.weak_pairs)))]
        image_a = read_gray(self.data/'template.png')
        image_b = read_gray(self.data/'crops'/row['crop'])
        mask_a = read_gray(self.data/'template-mask.png')
        mask_b = read_gray(self.data/'mask'/(Path(row['crop']).stem+'.png'))
        a = geometry(rng, 0.18)
        b = geometry(rng, 0.42)
        image_a, _ = appearance(warp(image_a, a), warp(mask_a, a), rng, False)
        image_b, mask_b = appearance(warp(image_b, b), warp(mask_b, b), rng, True)
        source = np.tile(transform(a, self.anchors), (4, 1))
        target = np.tile(transform(b, row['points']), (4, 1))
        in_source = visible(warp(mask_a, a), source)
        in_source[3:] = False  # Keep a common batch shape without duplicating anchor votes.
        return (image_a[None], image_b[None], source.astype('float32'), target.astype('float32'),
                in_source, in_source & visible(mask_b, target))


def sample(feature, points, stride):
    h, w = feature.shape[-2:]
    grid = points * points.new_tensor([2/((w-1)*stride), 2/((h-1)*stride)]) - 1
    return F.grid_sample(feature.float(), grid.float(), align_corners=True).permute(0, 2, 3, 1)


class Matcher(nn.Module):
    def __init__(self, weights=None, backbone='resnet18'):
        super().__init__()
        build, (fine_channels, middle_channels, coarse_channels) = BACKBONES[backbone]
        base = build()
        if weights:
            base.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool, base.layer1)
        self.middle, self.deep = base.layer2, base.layer3
        self.coarse = nn.Conv2d(coarse_channels, 64, 1)
        self.fine = nn.Sequential(nn.Conv2d(fine_channels + middle_channels, 48, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(48), nn.ReLU(), nn.Conv2d(48, 32, 1))
        steps = torch.arange(-5, 6, dtype=torch.float32)*FINE
        self.register_buffer('offsets', torch.cartesian_prod(steps, steps), persistent=False)

    def encode(self, image):
        normalized = (image.float()/255 - 0.45)/0.225
        fine = self.stem(normalized.expand(-1, 3, -1, -1))
        middle = self.middle(fine)
        coarse = self.coarse(self.deep(middle))
        fine = self.fine(torch.cat([fine, F.interpolate(
            middle, scale_factor=2, mode='nearest')], 1))
        return coarse, fine

    def correlation(self, source, target, points):
        source_descriptors = F.normalize(sample(source, points[:, :, None], COARSE).squeeze(2), dim=-1)
        target_descriptors = F.normalize(target.flatten(2).float(), dim=1)
        return (22 * (source_descriptors @ target_descriptors)).float()

    def refine(self, source, target, points, centers):
        source_descriptors = F.normalize(sample(source, points[:, :, None], FINE), dim=-1)
        positions = centers[:, :, None] + self.offsets
        target_descriptors = F.normalize(sample(target, positions, FINE), dim=-1)
        logits = (22 * (source_descriptors * target_descriptors).sum(-1)).float()
        inside = (positions >= 0).all(-1) & (positions < positions.new_tensor(SIZE)).all(-1)
        logits = logits.masked_fill(~inside, -40)
        distribution = logits.softmax(-1)
        refined = (positions * distribution[:, :, :, None]).sum(-2)
        return refined, logits, distribution.max(-1).values

    def candidates(self, source, target, points, k=4):
        coarse = self.correlation(source[0], target[0], points)
        w = target[0].shape[-1]
        n, q, _ = coarse.shape
        map_size = target[0].shape[-2:]
        # Isolate peaks so adjacent cells do not exhaust hypotheses.
        pooled = F.max_pool2d(coarse.reshape(n*q, 1, *map_size), 3, 1, 1).reshape_as(coarse)
        indices = torch.where(coarse == pooled, coarse, -100).topk(k, dim=-1).indices
        probabilities = coarse.softmax(-1).gather(-1, indices)
        xy = torch.stack((indices % w, indices // w), dim=-1) * COARSE
        refined, logits, concentration = self.refine(
            source[1], target[1], points.repeat_interleave(k, dim=1), xy.reshape(n, q*k, 2))
        maximum = logits.max(dim=-1).values.reshape(n, q, k) / 22
        return (refined.reshape(n, q, k, 2), probabilities,
                maximum, concentration.reshape(n, q, k))


def weighted_projection(source, target, valid):
    weight = valid.float()[..., None]
    count = weight.sum(1, keepdim=True).clamp_min(1)
    source_center = (source*weight).sum(1, keepdim=True)/count
    target_center = (target*weight).sum(1, keepdim=True)/count
    x, y = (source-source_center).unbind(-1)
    u, v = (target-target_center).unbind(-1)
    w = valid.float()
    denom = ((x*x + y*y)*w).sum(1).clamp_min(1)
    a = ((x*u+y*v)*w).sum(1)/denom
    b = ((x*v-y*u)*w).sum(1)/denom
    return torch.stack((a[:, None]*x-b[:, None]*y, b[:, None]*x+a[:, None]*y), -1) + target_center


def masked_mean(values, valid):
    return (values*valid).sum()/valid.sum().clamp_min(1)


def run_epoch(model, loader, device, optimizer):
    train = optimizer is not None
    model.train(train)
    totals = np.zeros(6)
    for batch in loader:
        image_a, image_b, src, dst, available, valid = [v.to(device, non_blocking=True) for v in batch]
        with torch.set_grad_enabled(train), torch.autocast(device_type=device.type, enabled=device.type=='cuda'):
            source, target = model.encode(image_a), model.encode(image_b)
            logits = model.correlation(source[0], target[0], src)
            w, h = target[0].shape[-1], target[0].shape[-2]
            xy = (dst/COARSE).round().long()
            yx = xy[..., 1].clamp(0, h-1)*w + xy[..., 0].clamp(0, w-1)
            coarse_loss = masked_mean(F.cross_entropy(logits.transpose(1, 2), yx, reduction='none'), valid)
            centers = xy.float()*COARSE
            if train:
                centers += torch.randint(-2, 3, centers.shape, device=device)*FINE
            pred, fine_logits, _ = model.refine(source[1], target[1], src, centers)
            offset_class = ((centers[:, :, None]+model.offsets-dst[:, :, None])**2).sum(-1).argmin(-1)
            fine_loss = masked_mean(F.cross_entropy(fine_logits.transpose(1, 2), offset_class,
                                                    reduction='none'), valid)
            pixel_loss = masked_mean(F.smooth_l1_loss(pred, dst, reduction='none', beta=3).sum(-1), valid)
            # Only score a fitted transform when surviving queries span a useful baseline.
            spread = (src[..., 0].masked_fill(~valid, -10000).amax(1) -
                      src[..., 0].masked_fill(~valid, 10000).amin(1))
            fitted = weighted_projection(src, pred, valid)
            geometry_loss = masked_mean(F.smooth_l1_loss(fitted, dst, reduction='none', beta=3).sum(-1),
                                        valid & (spread[:, None] > 180))
            visibility_loss = masked_mean(F.binary_cross_entropy_with_logits(
                (logits.amax(-1)-9)/2, valid.float(), reduction='none'), available)
            loss = coarse_loss + fine_loss + 0.13*pixel_loss + 0.09*geometry_loss + 0.08*visibility_loss
        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
        with torch.no_grad():
            index = logits.argmax(-1)
            top = torch.stack((index % w, index // w), dim=-1) * COARSE
            final, _, _ = model.refine(source[1], target[1], src, top)
            distance = (final-dst).norm(dim=-1)
            totals += [loss.item(), masked_mean(distance, valid).item(),
                       masked_mean((distance <= 4).float(), valid).item(),
                       masked_mean((distance <= 10).float(), valid).item(),
                       masked_mean((top-dst).norm(dim=-1), valid).item(), 1]
    return dict(zip(['loss', 'mean_px', 'within_4px', 'within_10px', 'coarse_mean_px'],
                    (totals[:5]/totals[5]).tolist()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pretrained', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--backbone', choices=BACKBONES, default='resnet18')
    parser.add_argument('--batch', type=int, default=12)
    parser.add_argument('--pairs', type=int, default=1536)
    parser.add_argument('--val-pairs', type=int, default=192)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--seed', type=int, default=15673)
    parser.add_argument('--lr', type=float, default=0.00025)
    parser.add_argument('--amplitude', type=float, default=1.0)
    parser.add_argument('--weak-ratio', type=float, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Matcher(args.pretrained, backbone=args.backbone).to(device)
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=device, weights_only=True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr/8)
    validation = Pairs(args.data, 'val', args.val_pairs, 19858327, template_ratio=0)
    loader_args = dict(batch_size=args.batch, num_workers=args.workers, pin_memory=device.type=='cuda')
    val_loader = DataLoader(validation, **loader_args)
    best = -1
    print(f'Device={device}, parameters={sum(p.numel() for p in model.parameters())}', flush=True)
    (args.out/'config.json').write_text(json.dumps({k: str(v) if isinstance(v, Path) else v
                                                   for k, v in vars(args).items()}, indent=2))
    for epoch in range(1, args.epochs+1):
        dataset = Pairs(args.data, 'train', args.pairs, args.seed+epoch*100000,
                        amplitude=args.amplitude, weak_ratio=args.weak_ratio)
        training = run_epoch(model, DataLoader(dataset, **loader_args), device, optimizer)
        val = run_epoch(model, val_loader, device, None)
        schedule.step()
        row = {'epoch': epoch, 'train': training, 'val': val}
        print(json.dumps(row), flush=True)
        with (args.out/'metrics.jsonl').open('a') as handle:
            handle.write(json.dumps(row)+'\n')
        # Publish checkpoints atomically for separate evaluation.
        torch.save(model.state_dict(), args.out/'last.tmp')
        (args.out/'last.tmp').replace(args.out/'last.pt')
        score = val['within_4px'] - 0.002*val['mean_px']
        if score > best:
            best = score
            torch.save(model.state_dict(), args.out/'best.tmp')
            (args.out/'best.tmp').replace(args.out/'best.pt')


if __name__ == '__main__':
    main()
