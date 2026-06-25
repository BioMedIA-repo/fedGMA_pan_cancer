import copy
from itertools import chain

import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score, f1_score, roc_auc_score
from sklearn.cluster import KMeans

from torch import nn
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm

from fed_models.LIGHT_5.util import AnchorContrastiveLoss, FeatureMemoryBank


def get_val_loss(args, model, anchor, Val, result_dict=False, ARI_eval=False):
    if model.device is not None:
        model_device = model.device
    else:
        model_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()

    val_loss = []
    correct = 0
    total = 0
    all_labels = []
    all_preds = []
    all_probs = []

    all_slide_embeddings = []
    all_slide_labels_ari = []

    #####
    temperature = 0.07
    total_samples = 0
    #####

    with torch.no_grad():
        # i = 0
        for seq, label in Val:
            # i = i+1
            # if i >=2:
            #     break
            seq, label = seq.to(model_device), label.to(model_device).long()
            if label.dim() > 1: label = label.squeeze()

            logits, z, W, Y_prob, Y_hat = model(seq, anchor, label_supervise=True,
                                                                         return_features=True)
            logits = logits.float()
            loss = nn.CrossEntropyLoss()(logits, label)
            val_loss.append(loss.item())


            all_slide_embeddings.append(z.cpu().numpy())
            all_slide_labels_ari.append(label.cpu().numpy())

            _, predicted = torch.max(logits.data, 1)
            total += label.size(0)
            correct += (predicted == label).sum().item()

            if result_dict:
                all_labels.extend(label.cpu().numpy())
                all_preds.extend(Y_hat.cpu().numpy())
                all_probs.extend(Y_prob.cpu().numpy())



    if result_dict:
        all_labels = np.array(all_labels)
        all_preds = np.array(all_preds)
        all_probs = np.array(all_probs)
        f1 = f1_score(all_labels, all_preds, average='weighted') * 100
        if model.n_classes == 2:
            auc = roc_auc_score(all_labels, all_probs[:, 1]) * 100  # 取正类的概率
        else:
            auc = roc_auc_score(all_labels, all_probs, multi_class='ovr', average='weighted') * 100
        result_dict1 = {'loss':np.mean(val_loss) , 'F1':f1,'auc':auc,'acc':correct / total * 100}
        return result_dict1
    else:
        return np.mean(val_loss)



def train(args, model, anchor, c_dataloaders):

    model_device = model.device if model.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loaders = c_dataloaders['train']
    val_loaders = c_dataloaders['val']

    model.len = len(train_loaders)

    lr = args.lr
    if args.optimizer == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=lr,
                                     weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=lr,
                                    momentum=0.9, weight_decay=args.weight_decay)
    lr_step = StepLR(optimizer, step_size=args.lr_step_size, gamma=args.gamma)
    print('training...')

    accumulation_steps = 16
    num_classes = anchor.shape[0]
    loss_fn = AnchorContrastiveLoss(temperature=0.07)
    memory_bank = FeatureMemoryBank(num_classes=num_classes, feat_dim=256, memory_size=32).to(model_device)
    optimizer.zero_grad()

    for epoch in tqdm(range(args.E)):
        epoch_loss = []
        model.train()

        for i, (seq, label) in enumerate(train_loaders):
            # if i >= 5:
            #     break

            seq = seq.to(model_device).squeeze(0)
            if seq.dim() == 1: seq = seq.unsqueeze(0)
            label = label.to(model_device).long()

            logits, z, W = model(seq, anchor,return_features=True)
            mem_negs = memory_bank.get_negatives(label.item())
            loss = loss_fn(z, W, label, memory_negatives=mem_negs)
            loss = loss / accumulation_steps
            loss.backward()
            epoch_loss.append(loss.item() * accumulation_steps)

            if (i + 1) % accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()

            memory_bank.update(z.detach(), label)
            del seq, label, z, W, loss, mem_negs

        if len(train_loaders) % accumulation_steps != 0:
            optimizer.step()
            optimizer.zero_grad()

        lr_step.step()
        result_dict = get_val_loss(args, model, anchor, val_loaders, result_dict=True)
        tqdm.write(f'Epoch {epoch:03d} - Train Loss: {np.mean(epoch_loss):.6f} | LR: {optimizer.param_groups[0]["lr"]:.6f} | val_loss:{result_dict["loss"]:.6f} | val_acc:{result_dict["acc"]:.6f}')

        model.train()

    del optimizer

    return model




def get_server_val_loss(args, model, anchors, Val, result_dict=False):
    if model.device is not None:
        model_device = model.device
    else:
        model_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()

    val_loss = []
    correct = 0
    total = 0
    all_labels = []
    all_preds = []
    all_probs = []

    temperature = 0.07
    loss_function = nn.CrossEntropyLoss()

    with torch.no_grad():
        # i = 0
        for seq, label in Val:
            # i = i+1
            # if i >=2:
            #     break
            seq, label = seq.to(model_device), label.to(model_device).long()
            label = label.to(model_device).long()

            logits, z, W, Y_prob, Y_hat = model(seq, anchors, label_supervise=True, return_features=True)
            logits = logits.float()
            loss = loss_function(logits, label.view(-1))

            val_loss.append(loss.item())

            _, predicted = torch.max(logits.data, 1)
            total += label.size(0)
            correct += (predicted == label).sum().item()

            if result_dict:
                all_labels.extend(label.cpu().numpy())
                all_preds.extend(Y_hat.cpu().numpy())
                all_probs.extend(Y_prob.cpu().numpy())

    if result_dict:
        all_labels = np.array(all_labels)
        all_preds = np.array(all_preds)
        all_probs = np.array(all_probs)
        f1 = f1_score(all_labels, all_preds, average='weighted') * 100
        if model.n_classes == 2:
            auc = roc_auc_score(all_labels, all_probs[:, 1]) * 100
        else:
            auc = roc_auc_score(all_labels, all_probs, multi_class='ovr', average='weighted') * 100
        result_dict1 = {'loss':np.mean(val_loss) , 'F1':f1,'auc':auc,'acc':correct / total * 100}

        return result_dict1
    else:
        return np.mean(val_loss),correct / total * 100
