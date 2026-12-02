"""Export the HRNet-W18-Small stride-1 five-anchor matcher to ONNX."""
import argparse
import hashlib
from pathlib import Path

import onnx
import torch
from torch import nn

from prepare import SIZE
from train import Matcher


INPUTS = ('template', 'target', 'template_anchors')
OUTPUTS = ('points', 'coarse_probability', 'cosine', 'concentration')


class FiveAnchorMatcher(nn.Module):
    def __init__(self, matcher):
        super().__init__()
        self.matcher = matcher

    def forward(self, template, target, template_anchors):
        return self.matcher.candidates(self.matcher.encode(template), self.matcher.encode(target), template_anchors, k=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    matcher = Matcher(backbone='hrnet_w18_small_s1').eval()
    matcher.load_state_dict(torch.load(args.weights, map_location='cpu', weights_only=True))
    model = FiveAnchorMatcher(matcher).eval()
    width, height = SIZE
    image = torch.zeros(1, 1, height, width, dtype=torch.uint8)
    anchors = torch.zeros(1, 5, 2, dtype=torch.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(model, (image, image, anchors), args.output, input_names=list(INPUTS),
                          output_names=list(OUTPUTS), opset_version=17, dynamo=False)
    graph = onnx.load(args.output)
    weight_hash = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    onnx.helper.set_model_props(graph, {
        'model': 'HRNet-W18-Small stride 1 five-anchor optical-module registration matcher',
        'anchor_order': 'left_line,hole1,hole2,L_line1,R_line',
        'weights_sha256': weight_hash,
    })
    onnx.checker.check_model(graph, full_check=True)
    onnx.save(graph, args.output)
    print(hashlib.sha256(args.output.read_bytes()).hexdigest(), args.output.name)


if __name__ == '__main__':
    main()
