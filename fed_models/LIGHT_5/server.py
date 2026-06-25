import json
import os

import pandas as pd
import torch

from fed_models.LIGHT_5.client import *
from models.LIGHT_4_abmil import MIL_Attention_fc
import copy
import re
import torch.nn as nn
import numpy as np
from sklearn.metrics import  f1_score, roc_auc_score, confusion_matrix
from utils.train_utils import EarlyStopping

from torch import nn
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm

from fed_models.LIGHT_1.utils import _init_anchors, save_checkpoint


class LIGHT_5:
    def __init__(self, args):
        self.args = args
        self.class_dict_num = args.class_dict_num   # {0: 2, 1: 3, 2: 2, 3: 3, 4: 2, 5: 3, 6: 2}

        # define server
        max_classes = max(self.class_dict_num.values())
        model_dict = {"dropout": args.dropout, 'n_classes': args.n_classes,'max_classes':max_classes}
        self.nn = MIL_Attention_fc(**model_dict)
        param_keys = [k for k in self.nn.state_dict().keys()]
        self.ignore_keys = None # [k1 for k1 in param_keys if len(re.findall(r'classifier', k1)) != 0]

        # define clients
        self.nns = []
        self.anchors=[]
        save_anchor = os.path.join(args.results_dir_domain,'anchors_checkpoint')
        os.makedirs(save_anchor, exist_ok=True)

        # device relocate
        device_counts = torch.cuda.device_count()
        if device_counts > 1:
            device_ids = [idx % device_counts for idx in range(args.K)]
        else:
            device_ids = [0] * args.K
        self.nn.relocate(device_id=0)
        self.target_anchors = _init_anchors(args.n_classes).to(0)
        torch.save(self.target_anchors, os.path.join(save_anchor, f'target_anchor.pt'))
        print(f"Saved target anchor to {os.path.join(save_anchor, f'target_anchor.pt')}")

        for idx in range(args.K):
            device_client = 'cuda:{}'.format(device_ids[idx]) if device_ids[idx] is not None else torch.device(
                "cuda" if torch.cuda.is_available() else "cpu")
            # define clients
            model_dict.update({'n_classes': args.class_dict_num[idx]})
            self.nns.append(MIL_Attention_fc(**model_dict))

            # anchor = _init_anchors(args.class_dict_num[idx], call_id=idx,device_c=device_client)
            # anchor = _init_anchors(args.class_dict_num[idx], call_id=0, device_c=device_client)
            anchor = _init_anchors(args.class_dict_num[idx])

            self.anchors.append(anchor)
            torch.save(anchor, os.path.join(save_anchor, f'client_{idx}_anchor.pt'))
            print(f"Saved anchors for client {idx} to {os.path.join(save_anchor, f'client_{idx}_anchor.pt')}")
            # device relocate
            self.nns[idx].relocate(device_id=device_ids[idx])  # device_ids=2
            self.anchors[idx] = self.anchors[idx].to(device_client)

        if args.If_EarlyStopping:
            self.early_stopping = EarlyStopping(
                patience=args.patience,
                mode="min",
                verbose=True,
                path=args.checkpoint_dir
            )



    def server(self,client_dataloaders,global_train_loader, global_test_loader,writer):
        result = {}
        result_test = {}
        for t in range(self.args.r):
            print('round', t + 1, ':')
            ######## dispatch
            self.dispatch(ignore_keys=self.ignore_keys)
            # if t == 1:
            #     import pdb;pdb.set_trace()
            ####### val
            if self.args.If_EarlyStopping:
                result, stop_training = self.global_val(client_dataloaders,writer,t)
                if stop_training:
                    print("Stopping training due to early stopping.")
                    break
            else:
                result = self.global_val(client_dataloaders, writer, t)
            ######## local updating
            self.client_update(client_dataloaders,writer,t)
            ######## aggregation
            self.aggregation(writer,t,ignore_keys=self.ignore_keys)
            ######## test writer finetune
            result_t = self.global_test(global_train_loader, global_test_loader,writer,round=t)
            result_test[t] = result_t
            writer.add_scalar("round_finetune/ACC",result_t['acc'], t + 1)
            writer.add_scalar("round_finetune/AUC", result_t['auc'], t + 1)
            writer.add_scalar("round_finetune/F1", result_t['F1'], t + 1)
            writer.add_scalar("round_finetune/Loss", result_t['loss'], t + 1)

        df_finetune = pd.DataFrame.from_dict(result_test, orient='index')
        df_finetune.index.name = 'Round'
        df_finetune = df_finetune.reset_index()
        result_file = f'{self.args.checkpoint_dir}/rounds_finetune/finetune_target.csv'
        df_finetune.to_csv(result_file, index=False)
        print(f"每一round的finetune结果已保存到 {result_file}")
        ########

        save_checkpoint(self.nns,self.nn,self.args.checkpoint_dir)

        return self.nn,result


    def server_val(self,save_history_dir,client_dataloaders, global_train_loader, global_test_loader, writer):
        eval_every = 1
        history = {
            'round': [],
            'global_val_result': [],
            'domain_adapt_result': []
        }

        for t in range(self.args.r):
            print('round', t + 1, ':')
            ######## dispatch
            self.dispatch(ignore_keys=self.ignore_keys)
            ######## val
            if self.args.If_EarlyStopping:
                result, stop_training = self.global_val(client_dataloaders,writer,t)
                if stop_training:
                    print("Stopping training due to early stopping.")
                    break
            else:
                result = self.global_val(client_dataloaders, writer, t)
            ######## local updating
            self.client_update(client_dataloaders)
            ######## aggregation
            self.aggregation(ignore_keys=self.ignore_keys)

            ######## ================ eval target domain =================
            mean_acc = np.mean([v['acc'] for v in result.values()])
            mean_f1 = np.mean([v['F1'] for v in result.values()])
            mean_auc = np.mean([v['auc'] for v in result.values()])
            gloabl_val_mean_result = {'F1':mean_f1,'auc':mean_auc,'acc':mean_acc}

            if (t + 1) % eval_every == 0:
                current_domain_adapt = self.global_test(global_train_loader, global_test_loader,writer)
            else:
                current_domain_adapt = history['domain_adapt_result'] if history['domain_adapt_result'] else {}
            filtered = {k: v for k, v in current_domain_adapt.items() if k != 'loss'}   # except 'loss'

            history['round'].append(t + 1)
            # result = {'F1':f1,'auc':auc,'acc':correct / total * 100}
            history['global_val_result'].append(gloabl_val_mean_result)
            history['domain_adapt_result'].append(filtered)

        history_path = os.path.join(save_history_dir, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=2)

        return self.nn,result


    def aggregation(self,writer,t,ignore_keys=None):
        if ignore_keys is None:
            ignore_keys = []

        s = sum(self.nns[j].len for j in range(self.args.K))

        client_states = [self.nns[j].state_dict() for j in range(self.args.K)]
        server_state = self.nn.state_dict()
        aggregated_state = {}

        ### ================= fedavg 加权 =================
        for key in server_state.keys():
            if key in ignore_keys:
                # 如果该参数在忽略列表中，则跳过聚合，直接保留服务器的原始值
                aggregated_state[key] = server_state[key].clone()
            else:
                # 否则，对该参数进行加权平均聚合
                weighted_sum = None
                for j in range(self.args.K):
                    client_param = client_states[j][key]
                    weight = self.nns[j].len / s
                    if weighted_sum is None:
                        weighted_sum = client_param.data.clone() * weight
                    else:
                        weighted_sum += client_param.data * weight
                aggregated_state[key] = weighted_sum

        self.nn.load_state_dict(aggregated_state, strict=True)





    def dispatch(self,ignore_keys=None):
        ### ================= fedavg 加权 =================
        server_params = self.nn.state_dict()
        if ignore_keys:
            for key in ignore_keys:
                server_params.pop(key,None)
        # self.nns = [client_model.load_state_dict(server_params,strict=False) for client_model in self.nns]
        for i,client_model in enumerate(self.nns):
            client_model.load_state_dict(server_params, strict=False)
            # test_domain = 'RCC'
            # save_path = f'/root/autodl-tmp/MIL_project/FedPer-main/results1/cancer_subtype_personalize_GA_s1/LIGHT_1/fold_1/{test_domain}/dispatch_checkpoint'
            # torch.save(client_model,
            # os.path.join(save_path, f'client_{i}_test_r1_model.pt')




    def client_update(self, client_dataloaders,writer,t):
        # update nn
        # i = 0
        uncertainty_dict = {}
        for k in range(self.args.K):
            # i = i+1
            # if i >= 2:
            #     break
            print(f'-------- client_update dealing with No.{k} client ---------')
            anchor = self.anchors[k]
            self.nns[k] = train(self.args, self.nns[k], anchor,client_dataloaders[k])





    def global_val(self,client_dataloaders,writer,r):

        client_result = {}

        print(f'Covering global_val ...-')
        for j in range(self.args.K):
            model = self.nns[j]
            test_loader = client_dataloaders[j]['test']
            result_dict = get_val_loss(self.args, model, self.anchors[j], test_loader, result_dict=True)    ### ========== ARI_eval ==============
            client_result[j] = result_dict
            print(
                f"Client {j} -> Acc: {result_dict['acc']:.2f}%, F1: {result_dict['F1']:.2f}%, AUC: {result_dict['auc']:.2f}%")

        mean_loss = np.mean([v['loss'] for v in client_result.values()])

        if self.args.If_EarlyStopping:
            self.early_stopping(mean_loss, self.nns)
            if self.early_stopping.early_stop:
                print("Early stopping triggered!")
                return client_result, True
            else:
                return client_result, False
        else:
            return client_result



    def global_test(self,global_train_loader, global_test_loader,writer,round=None):

        model = copy.deepcopy(self.nn)
        if hasattr(self.nn, 'device'):
            model.to(self.nn.device)
        else:
            device = next(self.nn.parameters()).device
            model.to(device)

        args = self.args
        if model.device is not None:
            model_device = model.device
        else:
            model_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model.train()
        model.len = len(global_train_loader)

        lr = args.global_lr
        param_groups = [
            {'params': model.attention_net.parameters(), 'lr': lr * 0.1},
            {'params': model.projector.parameters(), 'lr': lr},
            {'params': model.hypernet.parameters(), 'lr': lr}
        ]

        if args.optimizer == 'adam':
            optimizer = torch.optim.Adam(model.parameters(), lr=lr,weight_decay=args.weight_decay)
        else:
            optimizer = torch.optim.SGD(param_groups,momentum=0.9, weight_decay=args.weight_decay)

        lr_step = StepLR(optimizer, step_size=args.lr_step_size, gamma=args.gamma)  # 早停策略

        print('training server ...')
        loss_function = AnchorContrastiveLoss(temperature=0.07).to(model_device)

        accumulation_steps = 16
        optimizer.zero_grad()

        for epoch in tqdm(range(args.global_epochs)):
            model.train()

            for module in model.modules():
                if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                    module.eval()

            train_loss = []
            train_correct = 0
            train_total = 0
            # i = 0

            for i, (seq, label) in enumerate(global_train_loader):
                # i = i+1
                # if i >= 5:  # 只训练前10个批次
                #     break

                seq = seq.to(model_device).squeeze()  # 1,2748,1024
                if seq.dim() == 1: seq = seq.unsqueeze(0)
                label = label.to(model_device).long()  # (1,)

                logits, z, W = model(seq,self.target_anchors,return_features=True)
                loss = loss_function(z, W, label, memory_negatives=None)
                loss = loss / accumulation_steps
                loss.backward()
                train_loss.append(loss.item() * accumulation_steps)

                _, predicted = torch.max(logits.data, 1)
                train_total += label.size(0)
                train_correct += (predicted == label).sum().item()

                if (i + 1) % accumulation_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad()

                del seq, label, z, W, loss, logits

            if len(global_train_loader) % accumulation_steps != 0:
                optimizer.step()
                optimizer.zero_grad()

            writer.add_scalar(f"round_{round}/Loss/global_finetune_train", np.mean(train_loss), epoch + 1)
            writer.add_scalar(f"round_{round}train_acc/global_finetune_train", 100*train_correct / train_total, epoch + 1)

            lr_step.step()

            train_accuracy = 100 * train_correct / train_total
            tqdm.write(f'epoch {epoch:03d} '
                       f'train_loss {np.mean(train_loss):.6f} '
                       f'train_acc {train_accuracy:.2f}% ')

        print("Evaluating on Target Test Set...")
        result_dict1 = get_server_val_loss(args, model, self.target_anchors, global_test_loader, result_dict=True)

        if round is not None:
            dir_ = f'{self.args.checkpoint_dir}/rounds_finetune'
            os.makedirs(dir_,exist_ok=True)
            save_d = os.path.join(self.args.checkpoint_dir,f'round_{round}')
            os.makedirs(save_d,exist_ok=True)
            torch.save(model.state_dict(), os.path.join(save_d, f'finetune_target_server_round{round}.pth'))

            for client_idx, client_dataloader in enumerate(self.nns):
                client_model = self.nns[client_idx]
                client_model.eval()
                with torch.no_grad():
                    torch.save(client_model.state_dict(), os.path.join(save_d, f'client_{client_idx}.pth'))
        else:
            torch.save(model.state_dict(), os.path.join(self.args.checkpoint_dir, f'finetune_target_server.pth'))

        return result_dict1

