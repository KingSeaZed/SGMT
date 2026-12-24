import numpy as np
import torch
import torch.nn as nn
from torch.nn import init
from .backbone.resnet import resnet50
from transformers import RobertaModel

from .idm_module import IDM
from utils_new import RoBERTa_path
import torch.nn.functional as F
from einops import rearrange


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
        self.coeff = np.float32(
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
    """
    This class takes as input a set of embeddings of dimension C1 and outputs a set of
    embedding of dimension C2, after a linear transformation, dropout and normalization (LN).
    ref: https://github.com/wudongming97/RMOT/blob/master/models/deformable_transformer_plus.py
    """

    def  __init__(self, input_feat_size, output_feat_size, dropout, do_ln=True):
        super().__init__()
        self.do_ln = do_ln
        self.fc = nn.Linear(input_feat_size, output_feat_size, bias=True)
        self.layer_norm = nn.LayerNorm(output_feat_size, eps=1e-12)
        self.dropout = nn.Dropout(dropout)

    def forward(self, encoder_features):
        x = self.fc(encoder_features)
        if self.do_ln:
            x = self.layer_norm(x)
        return x


class AttentionPooling(nn.Module):
    """
    自注意力池化模块，用于对文本token序列进行重要性加权池化
    """
    def __init__(self, hidden_size, dropout=0.1):
        super(AttentionPooling, self).__init__()
        self.attention = nn.Linear(hidden_size, 1)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, text_features, attention_mask=None):
        """
        Args:
            text_features: [B, L, C] - 文本特征序列
            attention_mask: [B, L] - 注意力掩码，1表示有效token，0表示padding
        Returns:
            pooled_output: [B, C] - 池化后的文本特征
        """

        attention_weights = self.attention(text_features)
        attention_weights = attention_weights.squeeze(-1)
        

        if attention_mask is not None:
            attention_weights = attention_weights.masked_fill(
                attention_mask == 0, float('-inf')
            )
        

        attention_weights = torch.softmax(attention_weights, dim=1)
        

        pooled_output = torch.sum(
            text_features * attention_weights.unsqueeze(-1), dim=1
        )
        
        return self.dropout(pooled_output)

class Visible2Text_module(nn.Module):
    def __init__(self, arch='resnet50', dataset='sysu'):
        super(Visible2Text_module, self).__init__()
        assert arch == 'resnet50'
        model_base = resnet50(pretrained=True,
                              last_conv_stride=1, last_conv_dilation=1)
        self.dataset = dataset
        # avg pooling to global pooling
        model_base.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.base = model_base
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        if dataset == 'regdb':
            self.base.layer4 = None

    def forward(self, x):
        x = self.base.layer1(x)
        x = self.base.layer2(x)
        x = self.base.layer3(x)
        if self.dataset != 'regdb':
            x = self.base.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), x.size(1))
        return x


class visual_refinement_module(nn.Module):
    def __init__(self):
        super(visual_refinement_module, self).__init__()

    def forward(self, fv, ft, refine=True):
        """
        depthwise cross correlation
        ref: https://github.com/JudasDie/SOTS/blob/SOT/lib/models/sot/head.py#L227
        """
        if not refine:
            return fv

        # rearrange
        b, c, h, w = fv.size()
        x = rearrange(fv, 'b c h w -> b c (h w)')  # [B,C,HW]
        kernel = ft.unsqueeze(2)  # [B,C,1]

        # conv
        batch = kernel.size(0)
        channel = kernel.size(1)
        x = x.view(1, batch*channel, x.size(2))
        kernel = kernel.view(batch*channel, 1, kernel.size(2))
        out = F.conv1d(x, kernel, groups=batch*channel)
        out = out.view(batch, channel, out.size(2))

        # rearrange
        out = rearrange(out, 'b c (h w) -> b c h w', h=h)  # [B,C,H,W]
        out += fv
        return out


class textual_refinement_module(nn.Module):
    def __init__(self):
        super(textual_refinement_module, self).__init__()

    def forward(self, fv, ft, refine=True):
        """
        channel attention
        """
        if not refine:
            return ft

        b, c, h, w = fv.size()
        fv = F.adaptive_avg_pool2d(fv, 1).view(b, c)  # [B,C]
        fv = torch.sigmoid(fv)  # [B,C]
        out = ft + torch.mul(ft, fv)
        return out


class GatedRefinementUnit(nn.Module):
    def __init__(self, feat_dim=1024):
        super(GatedRefinementUnit, self).__init__()
        self.visual_gate_generator = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.Sigmoid()
        )
        self.textual_gate_generator = nn.Sequential(
            nn.Conv2d(feat_dim, feat_dim // 4, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(feat_dim // 4, feat_dim, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, fv, ft):
        b, c, h, w = fv.size()
        visual_gate = self.visual_gate_generator(ft)
        visual_gate = visual_gate.view(b, c, 1, 1)
        fv_refined = fv + fv * visual_gate
        textual_gate = self.textual_gate_generator(fv)
        ft_refined = ft + ft * textual_gate.view(b, c)
        return fv_refined, ft_refined


class joint_embedding_module(nn.Module):
    def __init__(self, input_dim):
        super(joint_embedding_module, self).__init__()
        

        self.conv_1x1 = nn.Conv2d(2 * input_dim, input_dim // 2, kernel_size=1)
        self.conv_3x3 = nn.Conv2d(2 * input_dim, input_dim // 2, kernel_size=3, padding=1)
        self.conv_5x5 = nn.Conv2d(2 * input_dim, input_dim // 2, kernel_size=5, padding=2)
        

        self.adaptive_weight = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(2 * input_dim, 3, kernel_size=1),
            nn.Softmax(dim=1)
        )
        

        self.final_conv = nn.Sequential(
            nn.Conv2d(input_dim // 2 * 3, 2 * input_dim, kernel_size=1),
            nn.BatchNorm2d(2 * input_dim),
            nn.ReLU(inplace=True)
        )
        

        self.residual_conv = nn.Sequential(
            nn.Conv2d(2 * input_dim, 2 * input_dim, kernel_size=1),
            nn.BatchNorm2d(2 * input_dim),
        )

    def forward(self, fv, ft, relation=True):
        b, c, h, w = fv.size()
        if relation:
            ft = ft.view(b, c, 1, 1)  # [B,C,1,1]
            ft = ft.repeat([1, 1, h, w])  # [B,C,H,W]
            fvt = torch.cat([fv, ft], dim=1)  # [B,2C,H,W]
            

            feat_1x1 = self.conv_1x1(fvt)
            feat_3x3 = self.conv_3x3(fvt)
            feat_5x5 = self.conv_5x5(fvt)
            

            weights = self.adaptive_weight(fvt)
            w1, w2, w3 = weights[:, 0:1], weights[:, 1:2], weights[:, 2:3]
            

            weighted_feat_1x1 = feat_1x1 * w1
            weighted_feat_3x3 = feat_3x3 * w2
            weighted_feat_5x5 = feat_5x5 * w3
            

            fused_feat = torch.cat([weighted_feat_1x1, weighted_feat_3x3, weighted_feat_5x5], dim=1)
            

            fused_feat = self.final_conv(fused_feat)
            

            fvt = fvt + self.residual_conv(fvt) + fused_feat
            fvt = F.adaptive_avg_pool2d(fvt, 1).view(b, 2 * c)
        else:
            fv = F.adaptive_avg_pool2d(fv, 1).view(b, c)
            fvt = torch.cat([fv, ft], dim=1)
        return fvt


class Joint_module(nn.Module):
    def __init__(self, feat_dim):
        super(Joint_module, self).__init__()
        # visual feature refinement
        self.visual_conv_1 = nn.Sequential(
            nn.Conv2d(feat_dim, feat_dim, kernel_size=1),
            nn.BatchNorm2d(feat_dim),
            nn.ReLU(inplace=True),
        )
        self.textual_fc_1 = nn.Linear(feat_dim, feat_dim)

        self.gated_refine = GatedRefinementUnit(feat_dim)

        # textual feature refinement








        # joint embedding
        self.joint_embedding = joint_embedding_module(feat_dim)

    def forward(self, fv, ft):
        """
        fv: visual feature, [B,3C,H,W]
        ft: textual feature, [B,C]
        """

        fv_1 = self.visual_conv_1(fv)  # [B,C,H,W]
        ft_1 = self.textual_fc_1(ft)  # [B,C]
        fv_refined, ft_refined = self.gated_refine(fv_1, ft_1)

        # joint embedding
        fvt = self.joint_embedding(fv_refined, ft_refined, relation=True)

        return fvt


class BaseResNetWithText(nn.Module):
    def __init__(self, dataset, pool_dim, class_num, per_add_iters, arch="resnet50", text_mode='v2'):
        super(BaseResNetWithText, self).__init__()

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
        self.bottleneck_0.bias.requires_grad_(False)
        self.bottleneck_1 = nn.BatchNorm1d(256)
        self.bottleneck_1.bias.requires_grad_(False)
        self.bottleneck_2 = nn.BatchNorm1d(512)
        self.bottleneck_2.bias.requires_grad_(False)
        self.bottleneck_3 = nn.BatchNorm1d(1024)
        self.bottleneck_3.bias.requires_grad_(False)
        self.bottleneck = nn.BatchNorm1d(pool_dim)
        self.bottleneck.bias.requires_grad_(False)


        self.bottleneck1 = nn.BatchNorm1d(pool_dim)
        self.bottleneck1.bias.requires_grad_(False)
        self.bottleneck2 = nn.BatchNorm1d(pool_dim)
        self.bottleneck2.bias.requires_grad_(False)
        self.bottleneck3 = nn.BatchNorm1d(pool_dim)
        self.bottleneck3.bias.requires_grad_(False)

        self.classifier = nn.Linear(pool_dim, class_num, bias=False)
        self.classifier1 = nn.Linear(pool_dim, class_num, bias=False)
        self.classifier2 = nn.Linear(pool_dim, class_num, bias=False)
        self.classifier3 = nn.Linear(pool_dim, class_num, bias=False)


        self.adnet = AdversarialLayer(per_add_iters=per_add_iters)
        self.disnet = DiscriminateNet(64 + 256 + 512 + 1024 + pool_dim, 1)


        self.idm = IDM(channel=1024)


        if self.text_mode in ('v1', 'v2'):

            text_encoder = RobertaModel.from_pretrained(RoBERTa_path, local_files_only=True)
            if isinstance(text_encoder, tuple):
                self.text_encoder = text_encoder[0]
            else:
                self.text_encoder = text_encoder

            if hasattr(self.text_encoder, 'config'):
                hidden_size = self.text_encoder.config.hidden_size
            else:
                hidden_size = 768
            self.text_projection = FeatureResizer(
                input_feat_size=hidden_size,
                output_feat_size=pool_dim,
                dropout=True,
                do_ln=True,
            )

            self.text_attention_pooling = AttentionPooling(pool_dim, dropout=0.1)
            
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


        self.bottleneck_0.apply(weights_init_kaiming)
        self.bottleneck_1.apply(weights_init_kaiming)
        self.bottleneck_2.apply(weights_init_kaiming)
        self.bottleneck_3.apply(weights_init_kaiming)
        self.bottleneck.apply(weights_init_kaiming)
        self.bottleneck1.apply(weights_init_kaiming)
        self.bottleneck2.apply(weights_init_kaiming)
        self.bottleneck3.apply(weights_init_kaiming)
        self.classifier.apply(weights_init_classifier)
        self.classifier1.apply(weights_init_classifier)
        self.classifier2.apply(weights_init_classifier)
        self.classifier3.apply(weights_init_classifier)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.l2norm = Normalize(2)

    def forward_text(self, input_ids, attention_mask):
        """文本编码器前向传播，使用注意力池化"""

        if self.text_encoder is not None and callable(self.text_encoder):
            try:

                with torch.no_grad():
                    encoded_text = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)

                text_features = getattr(encoded_text, 'last_hidden_state', None)
                if text_features is None and isinstance(encoded_text, dict):
                    text_features = encoded_text.get('last_hidden_state', None)
                if text_features is None:
                    raise ValueError('RobertaModel output does not contain last_hidden_state')
                

                text_features = self.text_projection(text_features)
                

                pooled_features = self.text_attention_pooling(text_features, attention_mask)
                
                return pooled_features
            except Exception as e:
                print(f"Warning: Failed to encode text: {e}")
                return None
        else:

            return None

    def forward(self, x_rgb, x_ir, input_ids=None, attention_mask=None, modal=0, train_set=True):

        if modal == 0:
            x_rgb = self.visible_module(x_rgb)
            x_ir = self.thermal_module(x_ir)
            x = torch.cat((x_rgb, x_ir), 0)
            batch_size = x_rgb.size(0)
        elif modal == 1:
            x = self.visible_module(x_rgb)
            batch_size = x.size(0)
        elif modal == 2:
            x = self.thermal_module(x_ir)
            batch_size = x.size(0)


        x_1 = self.layer1(x)
        x_2 = self.layer2(x_1)
        x_3 = self.layer3(x_2)
        

        attention_lam = None
        if modal == 0 and self.training:
            x_3, attention_lam = self.idm(x_3)
        
        if self.dataset == 'regdb':
            x_4 = x_3
        else:
            x_4 = self.layer4(x_3)


        x_pool_0 = self.avgpool(x)
        x_pool_0 = x_pool_0.view(x_pool_0.size(0), x_pool_0.size(1))
        

        if modal == 0 and self.training and attention_lam is not None:



            x_3_1, x_3_2, _ = torch.chunk(x_3, 3, 0)
            x_3 = torch.cat((x_3_1, x_3_2), 0)
            
            x_4_1, x_4_2, _ = torch.chunk(x_4, 3, 0)
            x_41 = torch.cat((x_4_1, x_4_2), 0)
            
            x_pool_41 = self.avgpool(x_41)
            x_pool_41 = x_pool_41.view(x_pool_41.size(0), x_pool_41.size(1))
        else:
            x_41 = x_4
            x_pool_41 = None
            x_3_rgb_ir = x_3


        x_pool_1 = self.avgpool(x_1)
        x_pool_1 = x_pool_1.view(x_pool_1.size(0), x_pool_1.size(1))
        x_pool_2 = self.avgpool(x_2)
        x_pool_2 = x_pool_2.view(x_pool_2.size(0), x_pool_2.size(1))
        x_pool_3 = self.avgpool(x_3)
        x_pool_3 = x_pool_3.view(x_pool_3.size(0), x_pool_3.size(1))

        x_pool_4 = self.avgpool(x_4)
        x_pool_4 = x_pool_4.view(x_pool_4.size(0), x_pool_4.size(1))


        if modal == 0:
            x1, x2, x3 = torch.chunk(x_41, 3, 2)
        else:
            x1, x2, x3 = torch.chunk(x_4, 3, 2)
        
        xp1 = self.avgpool(x1)
        xp1 = xp1.view(xp1.size(0), xp1.size(1))
        xp2 = self.avgpool(x2)
        xp2 = xp2.view(xp2.size(0), xp2.size(1))
        xp3 = self.avgpool(x3)
        xp3 = xp3.view(xp3.size(0), xp3.size(1))


        feat_0 = self.bottleneck_0(x_pool_0)
        feat_1 = self.bottleneck_1(x_pool_1)
        feat_2 = self.bottleneck_2(x_pool_2)
        feat_3 = self.bottleneck_3(x_pool_3)
        feat_4 = self.bottleneck(x_pool_4)
        

        if modal == 0 and self.training and attention_lam is not None:
            feat_41 = self.bottleneck(x_pool_41)
        else:
            feat_41 = self.bottleneck(x_pool_4)

        ft1 = self.bottleneck1(xp1)
        ft2 = self.bottleneck2(xp2)
        ft3 = self.bottleneck3(xp3)


        txt_feat, v2t_feat, joint_feat = None, None, None

        has_reference_text = input_ids is not None and attention_mask is not None
        use_semantic_features = has_reference_text or modal == 1
        if self.text_mode in ('v1', 'v2') and use_semantic_features:
            if modal in (0, 1):


                v2t_feat = self.visible_2_text(x[:batch_size])  # [B,C]
                v2t_feat = self.visible_projection(v2t_feat)  # [B,C]

            if modal in (0, 2):
                txt_feat = self.forward_text(input_ids, attention_mask)

        if self.text_mode == 'v2' and use_semantic_features:
            if modal == 0:

                batch_size = x_rgb.size(0)
                if self.training and attention_lam is not None:

                    rgb_feat = x_4[:batch_size]
                    ir_feat = x_4[batch_size:2*batch_size]
                else:

                    rgb_feat = x_4[:batch_size]
                    ir_feat = x_4[batch_size:]
            elif modal == 1:

                rgb_feat = x_4[:batch_size]
                ir_feat = None
            elif modal == 2:

                rgb_feat = x_4[:batch_size]
                ir_feat = x_4

            if modal in (0, 1) and rgb_feat is not None and v2t_feat is not None:

                rgb_v2t_feat = self.joint_encoder(rgb_feat.detach(), v2t_feat)  # [B,2C]
            if modal in (0, 2) and ir_feat is not None and txt_feat is not None:

                ir_txt_feat = self.joint_encoder(ir_feat.detach(), txt_feat)  # [B,2C]

            if modal == 0:
                joint_feat = torch.cat([rgb_v2t_feat, ir_txt_feat], dim=0)  # [2B,2C]
            elif modal == 1:
                joint_feat = rgb_v2t_feat  # [B,2C]
            elif modal == 2:
                joint_feat = ir_txt_feat  # [B,2C]

            if joint_feat is not None:
                joint_feat_bn = self.joint_bn(joint_feat)  # [B,2C]

        if self.training:

            feat = torch.cat((feat_0, feat_1, feat_2, feat_3, feat_41), dim=1)
            x = self.adnet(feat, train_set=train_set)
            x_dis = self.disnet(x)
            

            p_4 = self.classifier(feat_4)
            

            joint_logit = None
            if self.text_mode in ('v2',) and joint_feat is not None:
                joint_logit = self.joint_classifier(self.joint_bn(joint_feat))
            
            if modal != 0:

                if joint_logit is not None:
                    return self.l2norm(x_pool_4), p_4, x_dis, \
                            self.l2norm(txt_feat) if (txt_feat is not None) else txt_feat,\
                            self.l2norm(v2t_feat) if (v2t_feat is not None) else v2t_feat,\
                            self.l2norm(joint_feat) if (joint_feat is not None) else joint_feat,\
                            joint_logit
                else:
                    return self.l2norm(x_pool_4), p_4, x_dis, \
                            self.l2norm(txt_feat) if (txt_feat is not None) else txt_feat,\
                            self.l2norm(v2t_feat) if (v2t_feat is not None) else v2t_feat,\
                            self.l2norm(joint_feat) if (joint_feat is not None) else joint_feat,\
                            None
            else:

                return self.l2norm(x_pool_4), p_4, x_dis, attention_lam, self.l2norm(xp1), self.l2norm(xp2), self.l2norm(xp3), self.classifier1(ft1), self.classifier2(ft2), self.classifier3(ft3), \
                        self.l2norm(txt_feat) if (txt_feat is not None) else txt_feat,\
                        self.l2norm(v2t_feat) if (v2t_feat is not None) else v2t_feat,\
                        self.l2norm(joint_feat) if (joint_feat is not None) else joint_feat,\
                        joint_logit
        else:

            basic_feat = self.l2norm(torch.cat((xp1, xp2, xp3, x_pool_4), 1))
            bn_feat = self.l2norm(torch.cat((ft1, ft2, ft3, feat_4), 1))
            return basic_feat, bn_feat, \
                    self.l2norm(txt_feat) if (txt_feat is not None) else txt_feat,\
                    self.l2norm(v2t_feat) if (v2t_feat is not None) else v2t_feat,\
                    self.l2norm(joint_feat) if (joint_feat is not None) else joint_feat
