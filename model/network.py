import numpy as np
import torch
import torch.nn as nn
from torch.nn import init
from .backbone.resnet import resnet50
from transformers import RobertaModel

from .idm_module import IDM
from utils_new import RoBERTa_path

class Normalize(nn.Module):
    def __init__(self, power=2):
        super(Normalize, self).__init__()
        self.power = power

    def forward(self, x):
        norm = x.pow(self.power).sum(1, keepdim=True).pow(1. / self.power)
        out = x.div(norm)
        return out


def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode="fan_in")
    elif classname.find("Linear") != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode="fan_out")
        init.zeros_(m.bias.data)
    elif classname.find("BatchNorm1d") != -1:
        init.normal_(m.weight.data, 1.0, 0.01)
        init.zeros_(m.bias.data)


def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find("Linear") != -1:
        init.normal_(m.weight.data, 0, 0.001)
        if m.bias is not None:
            init.zeros_(m.bias.data)


class gradientreverselayer(torch.autograd.Function):  # GRL
    @staticmethod
    def forward(ctx, coeff, input):
        ctx.coeff = coeff
        # this is necessary. if we just return "input", "backward" will not be called sometimes

        return input.view_as(input)

    @staticmethod
    def backward(ctx, grad_outputs):
        coeff = ctx.coeff
        return None, -coeff * grad_outputs


class AdversarialLayer(nn.Module): # 对抗层
    def __init__(self, per_add_iters, iter_num=0, alpha=10.0, low_value=0.0, high_value=1.0, max_iter=10000.0):
        super(AdversarialLayer, self).__init__()
        self.per_add_iters = per_add_iters
        self.iter_num = iter_num
        self.alpha = alpha
        self.low_value = low_value
        self.high_value = high_value
        self.max_iter = max_iter
        self.grl = gradientreverselayer.apply

    def forward(self, input, train_set=True):
        if train_set:
            self.iter_num += self.per_add_iters
        self.coeff = np.float(
            2.0 * (self.high_value - self.low_value) / (1.0 + np.exp(-self.alpha * self.iter_num / self.max_iter)) - (
                        self.high_value - self.low_value) + self.low_value)

        return self.grl(self.coeff, input)


class DiscriminateNet(nn.Module):
    def __init__(self, input_dim, class_num=1):
        super(DiscriminateNet, self).__init__()
        self.ad_layer1 = nn.Linear(input_dim, input_dim//2)
        self.ad_layer2 = nn.Linear(input_dim//2, input_dim//2)
        self.ad_layer3 = nn.Linear(input_dim//2, class_num)
        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.5)
        self.dropout2 = nn.Dropout(0.5)
        self.bn = nn.BatchNorm1d(class_num)
        self.bn2 = nn.BatchNorm1d(input_dim // 2)
        self.bn.bias.requires_grad_(False)
        self.bn2.bias.requires_grad_(False)
        self.sigmoid = nn.Sigmoid()

        self.ad_layer1.apply(weights_init_kaiming)
        self.ad_layer2.apply(weights_init_kaiming)
        self.ad_layer3.apply(weights_init_classifier)

    def forward(self, x):
        x = self.ad_layer1(x)
        x = self.relu1(x)
        x = self.dropout1(x)
        x = self.ad_layer2(x)
        x = self.relu2(x)
        x = self.dropout2(x)
        x = self.ad_layer3(x)
        x = self.bn(x)
        x = self.sigmoid(x)  # binary classification 二进制分类

        return x

class visible_module(nn.Module):
    def __init__(self, arch='resnet50'):
        super(visible_module, self).__init__()

        model_v = resnet50(pretrained=True,
                           last_conv_stride=1, last_conv_dilation=1)
        # avg pooling to global pooling
        self.visible = model_v

    def forward(self, x):
        x = self.visible.conv1(x)
        x = self.visible.bn1(x)
        x = self.visible.relu(x)
        x = self.visible.maxpool(x)
        return x


class thermal_module(nn.Module):
    def __init__(self, arch='resnet50'):
        super(thermal_module, self).__init__()

        model_t = resnet50(pretrained=True,
                           last_conv_stride=1, last_conv_dilation=1)
        # avg pooling to global pooling
        self.thermal = model_t

    def forward(self, x):
        x = self.thermal.conv1(x)
        x = self.thermal.bn1(x)
        x = self.thermal.relu(x)
        x = self.thermal.maxpool(x)
        return x

class FeatureResizer(nn.Module):
    def __init__(self, input_feat_size, output_feat_size, dropout, do_ln=True):
        super(FeatureResizer, self).__init__()
        self.do_ln = do_ln
        if self.do_ln:
            self.ln = nn.LayerNorm(input_feat_size)
        self.fc = nn.Linear(input_feat_size, output_feat_size)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, encoder_features):
        if self.do_ln:
            encoder_features = self.ln(encoder_features)
        resized_features = self.fc(encoder_features)
        resized_features = self.dropout(resized_features)
        return resized_features


class Visible2Text_module(nn.Module):
    def __init__(self, arch='resnet50', dataset='sysu'):
        super(Visible2Text_module, self).__init__()
        if arch == 'resnet50':
            network = resnet50(pretrained=True, last_conv_stride=1, last_conv_dilation=1)
        self.layer1 = network.layer1
        self.layer2 = network.layer2
        self.layer3 = network.layer3
        self.layer4 = network.layer4
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), x.size(1))
        return x


class visual_refinement_module(nn.Module):
    def __init__(self):
        super(visual_refinement_module, self).__init__()

    def forward(self, fv, ft, refine=True):
        """
        fv: visual feature, [B,C,H,W]
        ft: textual feature, [B,C]
        """
        B, C, H, W = fv.size()
        ft = ft.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)  # [B,C,H,W]
        
        if refine:

            attention = torch.sigmoid(fv * ft)  # [B,C,H,W]
            fv_refined = fv * attention
        else:
            fv_refined = fv
            
        return fv_refined


class textual_refinement_module(nn.Module):
    def __init__(self):
        super(textual_refinement_module, self).__init__()

    def forward(self, fv, ft, refine=True):
        """
        fv: visual feature, [B,C,H,W]
        ft: textual feature, [B,C]
        """
        B, C, H, W = fv.size()
        fv_pool = torch.mean(fv, dim=(2, 3))  # [B,C]
        
        if refine:

            attention = torch.sigmoid(ft * fv_pool)  # [B,C]
            ft_refined = ft * attention
        else:
            ft_refined = ft
            
        return ft_refined


class joint_embedding_module(nn.Module):
    def __init__(self, feat_dim):
        super(joint_embedding_module, self).__init__()
        self.feat_dim = feat_dim

    def forward(self, fv, ft, relation=True):
        """
        fv: visual feature, [B,C,H,W]
        ft: textual feature, [B,C]
        """
        B, C, H, W = fv.size()
        fv_pool = torch.mean(fv, dim=(2, 3))  # [B,C]
        
        if relation:

            fvt = torch.cat([fv_pool, ft], dim=1)  # [B,2C]
        else:
            fvt = fv_pool + ft  # [B,C]
            
        return fvt


class Joint_module(nn.Module):
    def __init__(self, feat_dim):
        super(Joint_module, self).__init__()
        # visual feature refinement
        self.visual_conv_1 = nn.Sequential(
            nn.Conv2d(3 * feat_dim, feat_dim, kernel_size=1),
            nn.BatchNorm2d(feat_dim),
            nn.ReLU(inplace=True),
        )
        self.textual_fc_1 = nn.Linear(feat_dim, feat_dim)
        self.visual_refinement = visual_refinement_module()

        # textual feature refinement
        self.visual_conv_2 = nn.Sequential(
            nn.Conv2d(3 * feat_dim, feat_dim//2, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(feat_dim//2, feat_dim, kernel_size=1),
        )
        self.textual_fc_2 = nn.Linear(feat_dim, feat_dim)
        self.textual_refinement = textual_refinement_module()

        # joint embedding
        self.joint_embedding = joint_embedding_module(feat_dim)

    def forward(self, fv, ft):
        """
        fv: visual feature, [B,3C,H,W]
        ft: textual feature, [B,C]
        """
        # visual feature refinement
        fv_1 = self.visual_conv_1(fv)  # [B,C,H,W]
        ft_1 = self.textual_fc_1(ft)  # [B,C]
        fv_refined = self.visual_refinement(fv_1, ft_1, refine=True)  # [B,C,H,W]

        # textual feature refinement
        fv_2 = self.visual_conv_2(fv)  # [B,C,H,W]
        ft_2 = self.textual_fc_2(ft)  # [B,C]
        ft_refined = self.textual_refinement(fv_2, ft_2, refine=True)  # [B,C]

        # joint embedding
        fvt = self.joint_embedding(fv_refined, ft_refined, relation=True)

        return fvt


class BaseResNet(nn.Module):
    def __init__(self, dataset, pool_dim, class_num, per_add_iters, arch="resnet50", text_mode='v2'):
        super(BaseResNet, self).__init__()

        if arch == "resnet50":
            network = resnet50(pretrained=True, last_conv_stride=1, last_conv_dilation=1)

        self.dataset = dataset
        self.text_mode = text_mode


        self.thermal_module = thermal_module(arch=arch)
        self.visible_module = visible_module(arch=arch)

        self.layer1 = network.layer1
        self.layer2 = network.layer2
        self.layer3 = network.layer3
        self.layer4 = network.layer4

        self.bottleneck_0 = nn.BatchNorm1d(64)
        self.bottleneck_0.bias.requires_grad_(False)  # no shift
        self.bottleneck_1 = nn.BatchNorm1d(256)
        self.bottleneck_1.bias.requires_grad_(False)  # no shift
        self.bottleneck_2 = nn.BatchNorm1d(512)
        self.bottleneck_2.bias.requires_grad_(False)  # no shift
        self.bottleneck_3 = nn.BatchNorm1d(1024)
        self.bottleneck_3.bias.requires_grad_(False)  # no shift
        self.bottleneck = nn.BatchNorm1d(pool_dim)
        self.bottleneck.bias.requires_grad_(False)  # no shift

        self.classifier = nn.Linear(pool_dim, class_num, bias=False)  # in_feature 2048; out_feature 395
        self.adnet = AdversarialLayer(per_add_iters=per_add_iters)
        self.disnet = DiscriminateNet(64 + 256 + 512 + 1024 + pool_dim, 1)

        self.bottleneck_0.apply(weights_init_kaiming)
        self.bottleneck_1.apply(weights_init_kaiming)
        self.bottleneck_2.apply(weights_init_kaiming)
        self.bottleneck_3.apply(weights_init_kaiming)
        self.bottleneck.apply(weights_init_kaiming)
        self.classifier.apply(weights_init_classifier)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.l2norm = Normalize(2)

        self.bottleneck1 = nn.BatchNorm1d(pool_dim)
        self.bottleneck1.bias.requires_grad_(False)  # no shift
        self.bottleneck1.apply(weights_init_kaiming)
        self.classifier1 = nn.Linear(pool_dim, class_num, bias=False)
        self.classifier1.apply(weights_init_classifier)

        self.bottleneck2 = nn.BatchNorm1d(pool_dim)
        self.bottleneck2.bias.requires_grad_(False)  # no shift
        self.bottleneck2.apply(weights_init_kaiming)
        self.classifier2 = nn.Linear(pool_dim, class_num, bias=False)
        self.classifier2.apply(weights_init_classifier)

        self.bottleneck3 = nn.BatchNorm1d(pool_dim)
        self.bottleneck3.bias.requires_grad_(False)  # no shift
        self.bottleneck3.apply(weights_init_kaiming)
        self.classifier3 = nn.Linear(pool_dim, class_num, bias=False)
        self.classifier3.apply(weights_init_classifier)

        self.idm = IDM(channel=1024)


        if self.text_mode in ('v1', 'v2'):
            self.text_encoder = RobertaModel.from_pretrained(RoBERTa_path, local_files_only=True)
            self.text_projection = FeatureResizer(
                input_feat_size=self.text_encoder.config.hidden_size,
                output_feat_size=pool_dim,
                dropout=True,
                do_ln=True,
            )
            self.visible_2_text = Visible2Text_module(arch=arch, dataset=dataset)
            self.visible_projection = FeatureResizer(
                input_feat_size=pool_dim,
                output_feat_size=pool_dim,
                dropout=True,
                do_ln=True,
            )

        if self.text_mode in ('v2',):
            self.joint_encoder = Joint_module(feat_dim=pool_dim)
            self.joint_bn = nn.BatchNorm1d(2 * pool_dim)
            self.joint_bn.bias.requires_grad_(False)  # no shift
            self.joint_bn.apply(weights_init_kaiming)
            self.joint_classifier = nn.Linear(2 * pool_dim, class_num, bias=False)
            self.joint_classifier.apply(weights_init_classifier)

    def forward(self, x_rgb, x_ir, modal=0, train_set=True):
        if modal == 0:
            x_rgb = self.visible_module(x_rgb)
            x_ir = self.thermal_module(x_ir)
            x = torch.cat((x_rgb, x_ir), 0)
        elif modal == 1:
            x = self.visible_module(x_rgb)
        elif modal == 2:
            x = self.thermal_module(x_ir)

        x_1 = self.layer1(x)
        x_2 = self.layer2(x_1)
        x_3 = self.layer3(x_2)
        if self.dataset == 'regdb':
            x_4 = x_3
        else:
            x_4 = self.layer4(x_3)


        x_pool_0 = self.avgpool(x)
        x_pool_0 = x_pool_0.view(x_pool_0.size(0), x_pool_0.size(1))
        x_pool_1 = self.avgpool(x_1)
        x_pool_1 = x_pool_1.view(x_pool_1.size(0), x_pool_1.size(1))
        x_pool_2 = self.avgpool(x_2)
        x_pool_2 = x_pool_2.view(x_pool_2.size(0), x_pool_2.size(1))
        x_pool_3 = self.avgpool(x_3)
        x_pool_3 = x_pool_3.view(x_pool_3.size(0), x_pool_3.size(1))

        x_pool_4 = self.avgpool(x_4)
        x_pool_4 = x_pool_4.view(x_pool_4.size(0), x_pool_4.size(1))

        x1, x2, x3 = torch.chunk(x_4, 3, 2)

        xp1 = self.avgpool(x1)
        xp1 = xp1.view(xp1.size(0), xp1.size(1))
        xp2 = self.avgpool(x2)
        xp2 = xp2.view(xp2.size(0), xp2.size(1))
        xp3 = self.avgpool(x3)
        xp3 = xp3.view(xp3.size(0), xp3.size(1))

        ft1 = self.bottleneck1(xp1)
        ft2 = self.bottleneck2(xp2)
        ft3 = self.bottleneck3(xp3)


        feat_0 = self.bottleneck_0(x_pool_0)
        feat_1 = self.bottleneck_1(x_pool_1)
        feat_2 = self.bottleneck_2(x_pool_2)
        feat_3 = self.bottleneck_3(x_pool_3)
        feat_4 = self.bottleneck(x_pool_4)


        if self.training:
            feat = torch.cat((feat_0, feat_1, feat_2, feat_3, feat_4), dim=1)
            x = self.adnet(feat, train_set=train_set)
            x_dis = self.disnet(x)
            p_4 = self.classifier(feat_4)
            if modal != 0:
                return x_pool_4, p_4, x_dis
            else:
                return x_pool_4, p_4, x_dis, xp1, xp2, xp3, self.classifier1(ft1), self.classifier2(ft2), self.classifier3(ft3)

        else:
            return self.l2norm(torch.cat((xp1, xp2, xp3, x_pool_4), 1)), self.l2norm(torch.cat((ft1, ft2, ft3, feat_4), 1))