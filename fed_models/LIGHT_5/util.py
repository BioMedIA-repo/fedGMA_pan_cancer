import torch
import torch.nn.functional as F
import torch.nn as nn


class FeatureMemoryBank(nn.Module):
    def __init__(self, num_classes, feat_dim=256, memory_size=32):
        """
        Args:
            num_classes: 当前Client的类别数
            memory_size: 每个类别存储的历史特征数量
        """
        super().__init__()
        self.num_classes = num_classes
        self.memory_size = memory_size
        self.feat_dim = feat_dim

        self.ptr = [0] * num_classes

        # [K, M, D]
        self.register_buffer('memory', torch.zeros(num_classes, memory_size, feat_dim))
        self.register_buffer('is_full', torch.zeros(num_classes, dtype=torch.bool))

    def update(self, features, labels):
        """
        更新内存库
        features: [B, D] (B=1)
        labels: [B]
        """
        with torch.no_grad():
            batch_size = features.shape[0]
            for i in range(batch_size):
                idx = labels[i].item()
                ptr = self.ptr[idx]

                self.memory[idx, ptr] = F.normalize(features[i], dim=0)

                self.ptr[idx] = (ptr + 1) % self.memory_size
                if self.ptr[idx] == 0:
                    self.is_full[idx] = True


    def get_negatives(self, current_label):
        """
        获取当前样本的负例特征（来自历史数据的其他类别）
        Returns: [N_neg, D]
        """
        neg_features = []
        for c in range(self.num_classes):
            if c == current_label:
                continue

            if self.is_full[c]:
                neg_features.append(self.memory[c])
            else:
                curr_ptr = self.ptr[c]
                if curr_ptr > 0:
                    neg_features.append(self.memory[c, :curr_ptr])

        if len(neg_features) > 0:
            return torch.cat(neg_features, dim=0)
        else:
            return None



class AnchorContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, z, W, label, memory_negatives=None):
        """
        Args:
            z: [1, D] 当前预测特征
            W: [K, D] 所有Anchors
            label: [1] 真实标签
            memory_negatives: [N, D] 或 None
        """
        sim_z_W = torch.matmul(z, W.t()) / self.temperature # (1,2)

        label_idx = label.item()
        pos_logits = sim_z_W[0, label_idx]

        neg_list = []


        mask_z_W = torch.ones_like(sim_z_W, dtype=torch.bool)
        mask_z_W[0, label_idx] = False
        neg_list.append(sim_z_W[mask_z_W])

        sim_W_W = torch.matmul(W, W.t()) / self.temperature


        K = W.shape[0]
        mask_diag = torch.eye(K, device=W.device).bool()
        neg_anchor_sep = torch.masked_select(sim_W_W, ~mask_diag)
        neg_list.append(neg_anchor_sep)

        if memory_negatives is not None and memory_negatives.numel() > 0:
            # [1, D] @ [D, N] -> [1, N]
            sim_z_mem = torch.matmul(z, memory_negatives.t()) / self.temperature
            neg_list.append(sim_z_mem.squeeze(0))

        all_negatives = torch.cat(neg_list)

        loss = -pos_logits + torch.logsumexp(
            torch.cat([pos_logits.unsqueeze(0), all_negatives]),
            dim=0
        )

        return loss


