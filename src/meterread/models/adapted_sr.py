"""Trainable Real-ESRGAN reconstruction head."""
import copy
import torch
from torch import nn
from torch.nn import functional as F

HEAD_LAYERS=('conv_up1','conv_up2','conv_hr','conv_last')


class AdaptedHead(nn.Module):
    def __init__(self,model):
        super().__init__()
        for name in HEAD_LAYERS:setattr(self,name,copy.deepcopy(getattr(model,name)))
        for p in self.parameters():p.requires_grad_(True)

    def forward(self,x):
        x=F.leaky_relu(self.conv_up1(F.interpolate(x,scale_factor=2,mode='nearest')),.2)
        x=F.leaky_relu(self.conv_up2(F.interpolate(x,scale_factor=2,mode='nearest')),.2)
        return self.conv_last(F.leaky_relu(self.conv_hr(x),.2)).clamp(0,1)
