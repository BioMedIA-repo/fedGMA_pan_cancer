import torch
import torch.nn as nn
import torch.nn.functional as F
import pdb
from utils.utils import initialize_weights
import numpy as np


class Attn_Net(nn.Module):

    def __init__(self, L=1024, D=256, dropout=False, n_classes=1):
        super(Attn_Net, self).__init__()
        self.module = [
            nn.Linear(L, D),
            nn.Tanh()]

        if dropout:
            self.module.append(nn.Dropout(0.25))

        self.module.append(nn.Linear(D, n_classes))

        self.module = nn.Sequential(*self.module)

    def forward(self, x):
        return self.module(x), x  # N x n_classes


class Attn_Net_Gated(nn.Module):

    def __init__(self, L=1024, D=256, dropout=False, n_classes=1):
        super(Attn_Net_Gated, self).__init__()
        self.attention_a = [
            nn.Linear(L, D),
            nn.Tanh()]

        self.attention_b = [nn.Linear(L, D),
                            nn.Sigmoid()]
        if dropout:
            self.attention_a.append(nn.Dropout(0.25))
            self.attention_b.append(nn.Dropout(0.25))

        self.attention_a = nn.Sequential(*self.attention_a)
        self.attention_b = nn.Sequential(*self.attention_b)

        self.attention_c = nn.Linear(D, n_classes)

    def forward(self, x):
        a = self.attention_a(x)
        b = self.attention_b(x)
        A = a.mul(b)
        A = self.attention_c(A)  # N x n_classes
        return A, x


class Projector(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(Projector, self).__init__()
        self.projector = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.projector(x)


class Classifier(nn.Module):
    def __init__(self, input_dim, max_classes):
        super(Classifier, self).__init__()
        self.classifier = nn.Linear(input_dim, max_classes)

    def forward(self, x, n_classes):
        logits = self.classifier(x)
        return logits[:, :n_classes]


class MIL_Attention_fc(nn.Module):
    def __init__(self, gate=True, size_arg="small", dropout=False, n_classes=2,max_classes=3):
        super(MIL_Attention_fc, self).__init__()
        self.size_dict = {"small": [1024, 512, 256], "big": [1024, 512, 384]}
        size = self.size_dict[size_arg]

        fc = [nn.Linear(size[0], size[1]), nn.ReLU()]
        if dropout:
            fc.append(nn.Dropout(0.25))

        if gate:
            attention_net = Attn_Net_Gated(L=size[1], D=size[2], dropout=dropout, n_classes=1)

        else:
            attention_net = Attn_Net(L=size[1], D=size[2], dropout=dropout, n_classes=1)

        fc.append(attention_net)
        self.attention_net = nn.Sequential(*fc)

        self.projector = Projector(size[1],size[1],size[2])

        self.hypernet = nn.Sequential(
            nn.Linear(64, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, size[2])
        )

        self.max_classes = max_classes
        self.temperature = 0.07

        initialize_weights(self)
        self.len = 0
        self.n_classes = n_classes

        self.input_norm = nn.LayerNorm(size[0], elementwise_affine=False)


    def forward(self, h, client_anchors,return_features=False, attention_only=False, label_supervise = False):
        if h.dim() >2:
            h = h.squeeze(dim=0)

        h = self.input_norm(h)      # LN
        # h = F.normalize(h, p=2, dim=1)
        ###

        # print(h.shape)
        A, h = self.attention_net(h)
        A = torch.transpose(A, 1, 0)
        if attention_only:
            return A
        A_raw = A
        A = F.softmax(A, dim=1)
        try:
            M = torch.mm(A, h)
        except:
            print(A)
            print(A.shape)
            print(h)
            print(h.shape)

        project_f = self.projector(M)

        classifier_weights = self.hypernet(client_anchors)
        classifier_weights = F.normalize(classifier_weights, dim=1)
        logits = torch.matmul(project_f, classifier_weights.t())
        logits = logits / self.temperature

        if label_supervise:
            Y_hat = torch.topk(logits, 1, dim=1)[1]
            Y_prob = F.softmax(logits, dim=1)
            if return_features:
                return logits, project_f, classifier_weights, Y_prob, Y_hat
            return logits, Y_prob, Y_hat

        if return_features:
            return logits, project_f, classifier_weights
        return logits


    def relocate(self, device_id=None):
        device = 'cuda:{}'.format(device_id) if device_id is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.to(device)
        self.device = device


    def get_global_params_dict(self):
        global_state_dict = {}
        for name, param in self.named_parameters():
            if 'adapter' not in name and 'classifier' not in name:
                global_state_dict[name] = param
        return global_state_dict


    def get_private_params_list(self):
        private_params = []
        for name, param in self.named_parameters():
            if 'adapter' in name or 'classifier' in name:
                private_params.append(param)
        return private_params


    def get_adapter_params_list(self):
        private_params = []
        for name, param in self.named_parameters():
            if 'adapter' in name :
                private_params.append(param)
        return private_params

    def forward_features(self,h):
        if h.dim() >2:
            h = h.squeeze(dim=0)
        # print(h.shape)
        A, h = self.attention_net(h)
        A = torch.transpose(A, 1, 0)
        A = F.softmax(A, dim=1)
        try:
            M = torch.mm(A, h)
        except:
            print(A)
            print(A.shape)
            print(h)
            print(h.shape)

        project_f = self.projector(M)
        return project_f