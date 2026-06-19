import torch 
import torch.nn as nn

from my_lib.nipq import QuantOps as Q
from models.MobileNetV2_nq import ConvBNActivation


norm_layer = nn.BatchNorm2d

layer = ConvBNActivation(320, 1280, kernel_size=1, norm_layer=norm_layer, act_func=Q.Sym())
classifier = Q.Linear(1280, 100, act_func=Q.ReLU())

Q.initialize(layer, act=True, weight=True, noise=True)
Q.initialize(classifier, act=True, weight=True, noise=True)

x = torch.rand(1, 320, 32, 32)


layer_ = torch.jit.trace(layer, x)

classifier_ = torch.jit.trace(classifier, torch.rand(1,1280))

breakpoint()