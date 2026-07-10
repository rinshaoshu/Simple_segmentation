"""
RTFNet —— RGB + Thermal 双编码器融合分割网络
Sun et al., 2019

用法: model = RTFNet(num_classes=2, num_resnet_layers=152)
"""

import torch
import torch.nn as nn
import torchvision.models as models


class RTFNet(nn.Module):

    __model_name__ = "rtfnet"

    def __init__(self, num_classes, num_resnet_layers=152, in_channels=4, thermal_channels=1):
        super().__init__()

        assert num_resnet_layers in (18, 34, 50, 101, 152), \
            f"num_resnet_layers 必须是 18/34/50/101/152，当前为 {num_resnet_layers}"
        self.num_resnet_layers = num_resnet_layers

        if num_resnet_layers == 18:
            resnet_raw_model1 = models.resnet18(weights=None)
            resnet_raw_model2 = models.resnet18(weights=None)
            self.inplanes = 512
        elif num_resnet_layers == 34:
            resnet_raw_model1 = models.resnet34(weights=None)
            resnet_raw_model2 = models.resnet34(weights=None)
            self.inplanes = 512
        elif num_resnet_layers == 50:
            resnet_raw_model1 = models.resnet50(weights=None)
            resnet_raw_model2 = models.resnet50(weights=None)
            self.inplanes = 2048
        elif num_resnet_layers == 101:
            resnet_raw_model1 = models.resnet101(weights=None)
            resnet_raw_model2 = models.resnet101(weights=None)
            self.inplanes = 2048
        elif num_resnet_layers == 152:
            resnet_raw_model1 = models.resnet152(weights=None)
            resnet_raw_model2 = models.resnet152(weights=None)
            self.inplanes = 2048

        ########  Thermal ENCODER  ########

        self.encoder_thermal_conv1 = nn.Conv2d(thermal_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.encoder_thermal_bn1 = nn.BatchNorm2d(64)
        self.encoder_thermal_relu = nn.ReLU(inplace=True)
        self.encoder_thermal_maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.encoder_thermal_layer1 = resnet_raw_model1.layer1
        self.encoder_thermal_layer2 = resnet_raw_model1.layer2
        self.encoder_thermal_layer3 = resnet_raw_model1.layer3
        self.encoder_thermal_layer4 = resnet_raw_model1.layer4

        ########  RGB (或主分支) ENCODER  ########

        rgb_ch = in_channels - thermal_channels
        if rgb_ch == 3:
            self.encoder_rgb_conv1 = resnet_raw_model2.conv1
        else:
            self.encoder_rgb_conv1 = nn.Conv2d(rgb_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)

        self.encoder_rgb_bn1 = nn.BatchNorm2d(64)
        self.encoder_rgb_relu = nn.ReLU(inplace=True)
        self.encoder_rgb_maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.encoder_rgb_layer1 = resnet_raw_model2.layer1
        self.encoder_rgb_layer2 = resnet_raw_model2.layer2
        self.encoder_rgb_layer3 = resnet_raw_model2.layer3
        self.encoder_rgb_layer4 = resnet_raw_model2.layer4

        ########  DECODER  ########

        self.deconv1 = self._make_transpose_layer(TransBottleneck, self.inplanes // 2, 2, stride=2)
        self.deconv2 = self._make_transpose_layer(TransBottleneck, self.inplanes // 2, 2, stride=2)
        self.deconv3 = self._make_transpose_layer(TransBottleneck, self.inplanes // 2, 2, stride=2)
        self.deconv4 = self._make_transpose_layer(TransBottleneck, self.inplanes // 2, 2, stride=2)
        self.deconv5 = self._make_transpose_layer(TransBottleneck, num_classes, 2, stride=2)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.ConvTranspose2d):
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_transpose_layer(self, block, planes, blocks, stride=1):
        upsample = None
        if stride != 1:
            upsample = nn.Sequential(
                nn.ConvTranspose2d(self.inplanes, planes, kernel_size=2, stride=stride, padding=0, bias=False),
                nn.BatchNorm2d(planes),
            )
        elif self.inplanes != planes:
            upsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, kernel_size=1, stride=stride, padding=0, bias=False),
                nn.BatchNorm2d(planes),
            )

        for m in upsample.modules():
            if isinstance(m, nn.ConvTranspose2d):
                nn.init.xavier_uniform_(m.weight.data)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

        layers = []
        for i in range(1, blocks):
            layers.append(block(self.inplanes, self.inplanes))

        layers.append(block(self.inplanes, planes, stride, upsample))
        self.inplanes = planes

        return nn.Sequential(*layers)

    def forward(self, input):
        thermal_channels = self.encoder_thermal_conv1.in_channels
        rgb = input[:, :-thermal_channels]
        thermal = input[:, -thermal_channels:]

        # ---- encoder ----

        rgb = self.encoder_rgb_conv1(rgb)
        rgb = self.encoder_rgb_bn1(rgb)
        rgb = self.encoder_rgb_relu(rgb)

        thermal = self.encoder_thermal_conv1(thermal)
        thermal = self.encoder_thermal_bn1(thermal)
        thermal = self.encoder_thermal_relu(thermal)

        rgb = rgb + thermal

        rgb = self.encoder_rgb_maxpool(rgb)
        thermal = self.encoder_thermal_maxpool(thermal)

        rgb = self.encoder_rgb_layer1(rgb)
        thermal = self.encoder_thermal_layer1(thermal)
        rgb = rgb + thermal

        rgb = self.encoder_rgb_layer2(rgb)
        thermal = self.encoder_thermal_layer2(thermal)
        rgb = rgb + thermal

        rgb = self.encoder_rgb_layer3(rgb)
        thermal = self.encoder_thermal_layer3(thermal)
        rgb = rgb + thermal

        rgb = self.encoder_rgb_layer4(rgb)
        thermal = self.encoder_thermal_layer4(thermal)

        fuse = rgb + thermal

        # ---- decoder ----

        fuse = self.deconv1(fuse)
        fuse = self.deconv2(fuse)
        fuse = self.deconv3(fuse)
        fuse = self.deconv4(fuse)
        fuse = self.deconv5(fuse)

        return fuse


class TransBottleneck(nn.Module):

    def __init__(self, inplanes, planes, stride=1, upsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        if upsample is not None and stride != 1:
            self.conv3 = nn.ConvTranspose2d(planes, planes, kernel_size=2, stride=stride, padding=0, bias=False)
        else:
            self.conv3 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)

        self.bn3 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.upsample = upsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.upsample is not None:
            residual = self.upsample(x)

        out += residual
        out = self.relu(out)

        return out
