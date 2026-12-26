"""S15 CARD visual path, coordinates and branch layers, extracted without job dispatch."""
import torch
from torch import nn
import torch.nn.functional as F


def coordinates(device):
    axis = torch.arange(14, device=device, dtype=torch.float32) + 0.5
    j = torch.arange(128, device=device, dtype=torch.float32)
    phase = axis[:, None] * torch.pow(10000., -j / 128.)
    vector = torch.stack((phase.sin(), phase.cos()), dim=-1).reshape(14, 256)
    return 0.1 * torch.cat((vector.repeat_interleave(14, dim=0), vector.repeat(14, 1)), dim=1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(64,eps=1e-5)
        self.conv=nn.Conv2d(64,64,3,padding=1,bias=False)

    def forward(self,x,m):
        h=self.norm(x.permute(0,2,3,1)).permute(0,3,1,2)
        return (x+self.conv((F.silu(h)*m).contiguous()))*m


class Encoder(nn.Module):
    def __init__(self,k,arm):
        super().__init__()
        self.arm=arm
        self.stem=nn.Conv2d(k*4,64,1,bias=False)
        self.blocks=nn.ModuleList([Block(),Block()])
        self.out=nn.Conv2d(64,512,1,bias=False)

    def layers(self,x,mask):
        m=mask.view(-1,1,14,14)
        h=self.stem(x.transpose(1,2).contiguous().view(x.size(0),-1,14,14))*m
        yield h
        for block in self.blocks:
            h=block(h,m)
            yield h
        yield (self.out(h)*m).flatten(2).transpose(1,2).contiguous()


def contrastive(self,bef_common,aft_common):
    batch_size = len(bef_common)
    bef_cls_feat = F.normalize(bef_common, dim=-1)
    aft_cls_feat = F.normalize(aft_common, dim=-1)

    sim_b2a = bef_cls_feat @ aft_cls_feat.t() / self.temp
    sim_a2b = aft_cls_feat @ bef_cls_feat.t() / self.temp

    sim_targets = torch.zeros_like(sim_b2a)
    sim_targets[:, :] = torch.eye(batch_size, device=sim_targets.device)

    loss_b2a = -torch.sum(F.log_softmax(sim_b2a, dim=1) * sim_targets, dim=1).mean()
    loss_a2b = -torch.sum(F.log_softmax(sim_a2b, dim=1) * sim_targets, dim=1).mean()
    loss_con = (loss_b2a + loss_a2b) / 2
    return loss_con


def independence(self,bef_diff,aft_diff,loss_con):
    bef_diff_norm = F.normalize(bef_diff, dim=-1)
    aft_diff_norm = F.normalize(aft_diff, dim=-1)

    # HISC
    s_x = 1
    s_y = 1
    m, _, = bef_diff_norm.shape  # batch size
    self.loss_ind_applicable = m > 1
    if m == 1:
        loss_ind = loss_con.new_zeros(())
    else:
        K = self.GaussianKernelMatrix(bef_diff_norm, s_x)
        L = self.GaussianKernelMatrix(aft_diff_norm, s_y)
        hsic_center = torch.eye(m, device=bef_diff_norm.device) - 1.0 / m * torch.ones((m, m), device=bef_diff_norm.device)
        loss_ind = torch.trace(torch.mm(L, torch.mm(hsic_center, torch.mm(K, hsic_center)))) / ((m - 1) ** 2)
    if not torch.isfinite(torch.stack((loss_con, loss_ind))).all():
        raise FloatingPointError('Nonfinite auxiliary loss')
    return loss_ind


def visual(self, input_1, input_2):
    with torch.no_grad():
        self.temp.clamp_(0.001, 0.5)
    batch_size, C, H, W = input_1.size()

    input_1 = self.img(input_1)  # (128,196, 512)
    input_2 = self.img(input_2)

    input_1 = input_1.view(batch_size, self.att_dim, -1).permute(2, 0, 1) # (L, B, D)
    input_2 = input_2.view(batch_size, self.att_dim, -1).permute(2, 0, 1)

    bef_cls_token = self.bef_cls_token.repeat(1, batch_size, 1)
    aft_cls_token = self.aft_cls_token.repeat(1, batch_size, 1)

    input_1 = torch.cat([bef_cls_token, input_1], 0)
    input_2 = torch.cat([aft_cls_token, input_2], 0)

    positions = self.positions.unsqueeze(1).repeat(1, batch_size, 1)

    input_1 = input_1 + positions  # (batch, att_dim, h, w)
    input_2 = input_2 + positions

    input_1, _ = self.encoder(input_1, input_1)
    input_2, _ = self.encoder(input_2, input_2)

    ########################################
    ### common context feature decoupling and consistency constraint
    bef_common = self.common_proj(input_1[0, :, :])
    aft_common = self.common_proj(input_2[0, :, :])
    loss_con = contrastive(self,bef_common,aft_common)
    bef_diff = self.bef_diff(input_1[0, :, :])
    aft_diff = self.aft_diff(input_2[0, :, :])
    loss_ind = independence(self,bef_diff,aft_diff,loss_con)

    input_1_common = torch.cat([bef_common.unsqueeze(0).expand_as(input_1[1:, :, :]), input_1[1:, :, :]], dim=-1)
    input_1_common = self.common_trans(input_1_common)
    input_2_common = torch.cat([aft_common.unsqueeze(0).expand_as(input_2[1:, :, :]), input_2[1:, :, :]], dim=-1)
    input_2_common = self.common_trans(input_2_common)
    input_pre1 = input_1[1:, :, :]
    input_pre2 = input_2[1:, :, :]

    input_1_common, att1 = self.transformer(input_1_common, input_2_common)
    input_2_common, att2 = self.transformer(input_2_common, input_1_common)

    input_1_diff = input_pre1 - input_1_common

    input_1_diff = torch.cat([bef_diff.unsqueeze(0).expand_as(input_1[1:, :, :]), input_1_diff[:, :, :]], dim=-1)
    input_1_diff = self.diff_trans(input_1_diff)
    input_2_diff = input_pre2 - input_2_common
    input_2_diff = torch.cat([aft_diff.unsqueeze(0).expand_as(input_2[1:, :, :]), input_2_diff[:, :, :]], dim=-1)
    input_2_diff = self.diff_trans2(input_2_diff)
    input_1_diff = input_1_diff.permute(1, 0, 2)
    input_2_diff = input_2_diff.permute(1, 0, 2)

    output = torch.cat([input_1_diff, input_2_diff], -1)
    output = self.fc(output)
    return output, loss_con, loss_ind
