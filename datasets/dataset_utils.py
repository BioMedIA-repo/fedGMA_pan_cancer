import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np

from datasets.dataset_wsi import MedicalSlideDataset


def create_data_loaders(metadata_df, batch_size=32, num_workers=0,
                        data_root_dir=None, split_sets=None, **kwargs):
    """
        split_sets (dict): {'train': 'hospital_A_train', 'val': 'hospital_A_val', ...}
    """
    dataloaders = {}

    if split_sets is None:
        split_sets = {
            'train': 'train',
            'val': 'val',
            'test': 'local_test',
            'global_test': 'global_test'
        }

    for name, split_set in split_sets.items():
        dataset = MedicalSlideDataset(
            metadata_df=metadata_df,
            data_root_dir=data_root_dir,
            split_set=split_set,
            **kwargs
        )
        shuffle = (name == 'train')  # 只在训练时shuffle
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=False
        )
        dataloaders[name] = dataloader
        print(f"{name} DataLoader 创建完成: {len(dataset)} 样本")

    return dataloaders


def create_federated_dataloaders(metadata_df, client_ids,data_root_dir, test_domain=None, global_train_ratio=0.1,batch_size=32,**kwargs):
    """
    为联邦学习创建每个客户端的DataLoader
    """
    global_test_loader = None
    if 'global_test' in metadata_df['split_set'].values:
        global_test_dataset = MedicalSlideDataset(
            metadata_df=metadata_df,
            split_set='global_test',
            data_root_dir = data_root_dir,
            **{k: v for k, v in kwargs.items() if k != 'split_sets'}
        )
        global_test_loader = DataLoader(
            global_test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers= 0,
            pin_memory=True
        )
        print(f"全局测试集 DataLoader 创建完成: {len(global_test_dataset)} 样本")

    if test_domain:
        # 挑选部分数据作为训练集
        global_test_df = metadata_df[metadata_df['type_label']==test_domain]

        unique_client_ids = global_test_df['client_id'].unique()
        if len(unique_client_ids) != 1:
            raise ValueError(
                f"Global test domain '{test_domain}' should belong to exactly one client, but found {len(unique_client_ids)} clients: {unique_client_ids}")
        client_id_test = unique_client_ids[0]  # 获取唯一的客户端ID

        if global_train_ratio == 0.1:
            train_df = global_test_df[global_test_df['split_set'] == f'{client_id_test}_val'].copy()
            train_dataset = MedicalSlideDataset(metadata_df=train_df,data_root_dir=data_root_dir,**kwargs)
            global_train_loader = DataLoader(train_dataset,batch_size=batch_size,shuffle=True,num_workers=0,pin_memory=False)
            print(f"全局测试的训练集 DataLoader 创建完成: {len(train_dataset)} 样本")

            test_df = global_test_df[global_test_df['split_set'] != f'{client_id_test}_val'].copy()
            test_dataset = MedicalSlideDataset(metadata_df=test_df,data_root_dir=data_root_dir,**kwargs)
            global_t_loader = DataLoader(test_dataset,batch_size=batch_size,num_workers=0,pin_memory=False)
            print(f"全局测试集 DataLoader 创建完成: {len(test_dataset)} 样本")


    client_dataloaders = {}

    flag = 0
    for client_id in client_ids:
        if test_domain and client_id == client_id_test:
            flag += 1
            continue
        print(f"\n为客户端 {client_id} 创建DataLoader...")
        # 为每个客户端创建train, val, test的dataloader
        client_loaders = create_data_loaders(
            metadata_df=metadata_df,
            batch_size=batch_size,
            split_sets={
                'train': f'{client_id}_train',
                'val': f'{client_id}_val',
                'test': f'{client_id}_local_test'
            },
            data_root_dir = data_root_dir,
            **kwargs
        )
        id = client_id - flag
        client_dataloaders[id] = client_loaders


    if global_test_loader:
        return client_dataloaders,global_test_loader   #  EG.client_dataloaders[0]['train']
    else:
        return client_dataloaders, global_t_loader,global_train_loader
