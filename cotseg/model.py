"""ResNet-50 encoders, CTM, OAST and ECAD from the supplied draft.

Inputs: a modality list of BCHW tensors and BMHW binary availability masks.
Missing input values are discarded before any learned operation.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50, ResNet50_Weights


def resize_mask(mask, size):
    return F.interpolate(mask.float(), size=size, mode="nearest").bool()


def apply_mask(features, mask):
    return torch.where(resize_mask(mask, features.shape[-2:]), features, 0.)


def masked_softmax(scores, valid, dim):
    """Finite zero weights for rows with no admissible evidence."""
    masked = scores.float().masked_fill(~valid, -torch.inf)
    masked = torch.where(valid.any(dim, keepdim=True), masked, 0.)
    return masked.softmax(dim) * valid


class MaskedResNet50(nn.Module):
    """Separate encoders; mask after each bottleneck convolution and shortcut."""
    def __init__(self, channels, dimension, pretrained=False):
        super().__init__()
        self.adapter = nn.Conv2d(channels, 3, 1, bias=False)
        with torch.no_grad():
            self.adapter.weight.zero_()
            if channels == 3:
                for channel in range(3):
                    self.adapter.weight[channel, channel] = 1.
            else:
                self.adapter.weight.fill_(1. / channels)
        network = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.conv1, self.bn1 = network.conv1, network.bn1
        self.relu, self.maxpool = network.relu, network.maxpool
        self.stages = nn.ModuleList([network.layer1, network.layer2, network.layer3, network.layer4])
        self.projections = nn.ModuleList([nn.Conv2d(width, dimension, 1)
                                          for width in (256, 512, 1024, 2048)])
        self.train(False)

    def train(self, mode=True):
        super().train(mode)
        # Fixed running statistics avoid mixing valid/missing pixels or samples.
        # Affine parameters and convolutions remain trainable.
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    @staticmethod
    def bottleneck(block, x, mask):
        identity = x
        x = apply_mask(block.relu(block.bn1(block.conv1(x))), mask)
        x = apply_mask(block.relu(block.bn2(block.conv2(x))), mask)
        x = apply_mask(block.bn3(block.conv3(x)), mask)
        if block.downsample is not None:
            identity = apply_mask(block.downsample(identity), mask)
        return apply_mask(block.relu(x + identity), mask)

    def forward(self, image, mask):
        image = torch.where(mask, image, 0.)
        x = apply_mask(self.adapter(image), mask)
        x = apply_mask(self.relu(self.bn1(self.conv1(x))), mask)
        x = apply_mask(self.maxpool(x), mask)
        outputs = []
        for stage, projection in zip(self.stages, self.projections):
            for block in stage:
                x = self.bottleneck(block, x, mask)
            outputs.append(apply_mask(projection(x), mask))
        return outputs


class TopologyAttention(nn.Module):
    """Eqs. 3-6: same-modality 3x3 neighbors + other modalities at the same pixel.

    Only scores are stacked. Shifted keys/values are views into padded tensors,
    avoiding a dense graph or a full D*9*H*W unfold tensor per modality.
    """
    def __init__(self, dimension, heads):
        super().__init__()
        if dimension % heads:
            raise ValueError("Feature dimension must be divisible by head count")
        self.heads, self.head_dimension = heads, dimension // heads
        self.qkv = nn.Conv2d(dimension, 3 * dimension, 1, bias=False)

    def forward(self, features, masks):
        batch, modalities, dimension, height, width = features.shape
        q, k, v = self.qkv(features.flatten(0, 1)).reshape(
            batch, modalities, 3, self.heads, self.head_dimension, height, width).unbind(2)
        padded_k, padded_v = F.pad(k, (1, 1, 1, 1)), F.pad(v, (1, 1, 1, 1))
        padded_masks = F.pad(masks, (1, 1, 1, 1), value=False)
        scores, validity = [], []
        offsets = [(y, x) for y in range(3) for x in range(3)]
        for y, x in offsets:
            neighbor = padded_k[..., y:y+height, x:x+width]
            scores.append((q * neighbor).sum(3) / math.sqrt(self.head_dimension))
            validity.append(masks & padded_masks[..., y:y+height, x:x+width])
        for shift in range(1, modalities):
            scores.append((q * k.roll(shift, 1)).sum(3) / math.sqrt(self.head_dimension))
            validity.append(masks & masks.roll(shift, 1))
        weights = masked_softmax(torch.stack(scores, 3), torch.stack(validity, 2).unsqueeze(2), 3)
        combined = torch.zeros_like(v)
        for index, (y, x) in enumerate(offsets):
            combined = combined + weights[:, :, :, index].unsqueeze(3) * padded_v[..., y:y+height, x:x+width]
        for shift in range(1, modalities):
            combined = combined + weights[:, :, :, len(offsets)+shift-1].unsqueeze(3) * v.roll(shift, 1)
        return (features + combined.reshape_as(features)) * masks[:, :, None]


class SemanticTransfer(nn.Module):
    """OAST, Eqs. 7-14; anchors are estimated independently for each sample."""
    def __init__(self, dimension, classes, tau, agreement_scale, temperature):
        super().__init__()
        self.semantic = nn.Conv2d(dimension, classes, 1, bias=False)
        self.query = nn.Conv2d(dimension, dimension, 1, bias=False)
        self.anchor_key = nn.Linear(dimension, dimension, bias=False)
        self.prior = nn.Parameter(torch.randn(classes, dimension) * .02)
        self.tau, self.agreement_scale, self.temperature = tau, agreement_scale, temperature

    def forward(self, features, masks):
        batch, modalities, dimension, height, width = features.shape
        semantic = self.semantic(features.flatten(0, 1)).reshape(batch, modalities, -1, height, width)
        q = semantic.softmax(2)
        count = masks.sum(1)
        denominator = count.clamp_min(1)[:, None]
        mean = (features * masks[:, :, None]).sum(1) / denominator
        q_mean = (q * masks[:, :, None]).sum(1) / denominator
        disagreement = ((q - q_mean[:, None]).square().sum(2) * masks).sum(1) / count.clamp_min(1)
        agreement = torch.exp(-self.agreement_scale * disagreement)
        reliability = agreement * q_mean.amax(1) * (count >= 2)
        anchor_weights = q_mean * reliability[:, None]
        mass = anchor_weights.sum((-2, -1))
        anchors = (self.tau * self.prior[None] + torch.einsum("bkhw,bdhw->bkd", anchor_weights, mean))
        anchors = anchors / (self.tau + mass[:, :, None])
        scores = torch.einsum("bdhw,bkd->bkhw", self.query(mean), self.anchor_key(anchors)) / math.sqrt(dimension)
        pi = scores.softmax(1)
        single = count == 1
        transferred = torch.einsum("bkhw,bkd->bdhw", pi, anchors) * single[:, None]
        support = (pi * (mass / (mass + self.tau))[:, :, None, None]).sum(1) * single
        anchor_logits = torch.einsum("bdhw,bkd->bkhw", F.normalize(mean, dim=1),
                                     F.normalize(anchors, dim=2)) / self.temperature
        return {"semantic_logits": semantic, "mean": mean, "transfer": transferred,
                "transfer_logits": self.semantic(transferred), "support": support, "single": single,
                "anchor_logits": anchor_logits, "anchor_mass": mass, "anchors": anchors}


class EvidenceDecoder(nn.Module):
    """ECAD, Eqs. 15-18: normalize only over valid direct/transfer sources."""
    def __init__(self, dimension, uncertainty_weight, support_weight):
        super().__init__()
        self.direct_confidence = nn.Conv2d(dimension, 1, 1)
        self.transfer_confidence = nn.Sequential(nn.Conv2d(2 * dimension, dimension // 4, 1), nn.ReLU(),
                                                nn.Conv2d(dimension // 4, 1, 1))
        self.uncertainty_weight, self.support_weight = uncertainty_weight, support_weight

    def forward(self, features, masks, transfer):
        batch, modalities, dimension, height, width = features.shape
        source_logits = torch.cat((transfer["semantic_logits"], transfer["transfer_logits"][:, None]), 1)
        probabilities = source_logits.softmax(2)
        entropy = -(probabilities * probabilities.clamp_min(1e-8).log()).sum(2)
        direct = self.direct_confidence(features.flatten(0, 1)).reshape(batch, modalities, height, width)
        confidence = self.transfer_confidence(torch.cat((transfer["transfer"], transfer["mean"]), 1))[:, 0]
        confidence = confidence + self.support_weight * transfer["support"]
        scores = torch.cat((direct, confidence[:, None]), 1) - self.uncertainty_weight * entropy
        admissible = torch.cat((masks, transfer["single"][:, None]), 1)
        weights = masked_softmax(scores, admissible, 1)
        fused = (weights[:, :modalities, None] * features).sum(1)
        fused = fused + weights[:, modalities, None] * transfer["transfer"]
        auxiliary = {"semantic_logits": transfer["semantic_logits"], "anchor_logits": transfer["anchor_logits"],
                     "source_logits": source_logits, "weights": weights, "admissible": admissible,
                     "masks": masks, "support": transfer["support"], "anchor_mass": transfer["anchor_mass"]}
        return fused, auxiliary


class COTSeg(nn.Module):
    def __init__(self, in_channels, num_classes, dimension=256, heads=8, topology_layers=2,
                 pretrained=False, tau=1., agreement_scale=1., uncertainty_weight=1.,
                 support_weight=1., anchor_temperature=.1):
        super().__init__()
        if not in_channels or min(in_channels) < 1 or num_classes < 2:
            raise ValueError("Specify input channels for every modality and at least two classes")
        if dimension < 8 or dimension % 8 or heads < 1 or dimension % heads or topology_layers < 1:
            raise ValueError("Invalid feature dimension/head/layer settings")
        if min(tau, agreement_scale, uncertainty_weight, support_weight, anchor_temperature) <= 0:
            raise ValueError("Regularization/reliability parameters must be positive")
        self.in_channels = list(in_channels)
        self.encoders = nn.ModuleList([MaskedResNet50(channels, dimension, pretrained) for channels in in_channels])
        self.topology = nn.ModuleList([nn.Sequential(*[TopologyAttention(dimension, heads)
                                                      for _ in range(topology_layers)]) for _ in range(4)])
        self.transfer = nn.ModuleList([SemanticTransfer(dimension, num_classes, tau, agreement_scale, anchor_temperature)
                                       for _ in range(4)])
        self.evidence = nn.ModuleList([EvidenceDecoder(dimension, uncertainty_weight, support_weight) for _ in range(4)])
        self.decoder = nn.ModuleList([
            nn.Sequential(nn.Conv2d(4 * dimension, dimension, 3, padding=1), nn.GroupNorm(8, dimension), nn.ReLU()),
            nn.Sequential(nn.Conv2d(dimension, dimension, 3, padding=1), nn.GroupNorm(8, dimension), nn.ReLU())])
        self.classifier = nn.Conv2d(dimension, num_classes, 1)

    def forward(self, images, availability):
        if len(images) != len(self.encoders) or availability.ndim != 4 or availability.shape[1] != len(images):
            raise ValueError("Expected one BCHW tensor and one BMHW validity plane per modality")
        if not torch.all((availability == 0) | (availability == 1)):
            raise ValueError("Availability must be binary, not a confidence score")
        availability = availability.bool()
        batch, _, height, width = availability.shape
        encoded = []
        for m, (image, encoder, channels) in enumerate(zip(images, self.encoders, self.in_channels)):
            if image.shape != (batch, channels, height, width):
                raise ValueError("All modalities must be registered on the same spatial grid")
            valid = availability[:, m:m+1]
            if not torch.isfinite(torch.where(valid, image, 0.)).all():
                raise ValueError("Valid observations must be finite")
            encoded.append(encoder(image, valid))
        fused_scales, finest_auxiliary = [], None
        for scale in range(4):
            features = torch.stack([levels[scale] for levels in encoded], 1)
            masks = resize_mask(availability, features.shape[-2:])
            for layer in self.topology[scale]:
                features = layer(features, masks)
            transfer = self.transfer[scale](features, masks)
            fused, auxiliary = self.evidence[scale](features, masks, transfer)
            fused_scales.append(fused)
            if scale == 0:
                finest_auxiliary = auxiliary
        size = fused_scales[0].shape[-2:]
        x = torch.cat([F.interpolate(feature, size=size, mode="bilinear", align_corners=False)
                       for feature in fused_scales], 1)
        coarse_observed = finest_auxiliary["masks"].any(1, keepdim=True)
        for block in self.decoder:
            x = apply_mask(block(x), coarse_observed)
        logits = F.interpolate(self.classifier(x), size=(height, width), mode="bilinear", align_corners=False)
        observed = availability.any(1)
        return {"logits": torch.where(observed[:, None], logits, 0.), "observed": observed,
                "availability": availability, "aux": finest_auxiliary}
