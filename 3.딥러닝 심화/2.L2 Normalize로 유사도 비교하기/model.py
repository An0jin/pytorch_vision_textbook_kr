import torch.nn as nn
import torch.nn.functional as F
import timm
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torchvision.transforms.v2 import Normalize


class FeatureModel(nn.Module):
    def __init__(self, model_name, out_dim=128):
        super(FeatureModel, self).__init__()
        self.model = timm.create_model(model_name, pretrained=True, num_classes=out_dim)
        self.model.requires_grad_(False)
        self.model.get_classifier().requires_grad_(True)
        self.norm = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)

    def forward(self, x):
        feat = self.model(self.norm(x))
        return F.normalize(feat, p=2, dim=1)
