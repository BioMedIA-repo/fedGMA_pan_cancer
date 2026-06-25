import os

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from PIL import Image


class MedicalSlideDataset(Dataset):
    def __init__(self, metadata_df, data_root_dir=None, split_set=None, client_id=None):
        """
        医学WSI数据集的Dataset类

        Args:
            metadata_df (DataFrame): 包含所有元数据的DataFrame
            transform: 图像预处理变换
            target_transform: 标签变换
            data_root_dir (str): 图像数据的根目录路径
            split_set (str): 筛选特定的数据集 split，如 'global_test', 'hospital_A_train' 等
            client_id (str): 筛选特定的客户端
        """
        self.metadata_df = metadata_df.copy()
        self.data_root_dir = data_root_dir

        # 根据条件筛选数据
        if split_set is not None:
            self.metadata_df = self.metadata_df[self.metadata_df['split_set'] == split_set]
        if client_id is not None:
            self.metadata_df = self.metadata_df[self.metadata_df['client_id'] == client_id]

        # 重置索引
        self.metadata_df = self.metadata_df.reset_index(drop=True)

        print(f"数据集初始化完成，共 {len(self.metadata_df)} 个样本")
        if 'split_set' in self.metadata_df.columns:
            print(f"集合分布: {self.metadata_df['split_set'].value_counts().to_dict()}")
        if 'client_id' in self.metadata_df.columns:
            print(f"客户端分布: {self.metadata_df['client_id'].value_counts().to_dict()}")

    def __len__(self):
        return len(self.metadata_df)

    def __getitem__(self, idx):
        # 获取元数据
        row = self.metadata_df.iloc[idx]
        slide_id = row['slide_id']
        case_id = row['case_id']
        client_id = row['client_id']
        if row['split_set'] != 'global_test':
            label = row['diagnsis_subtype_label']
        else:
            label = row['diagnosis_original_label'].split('_')[-1]  # global test的标签是针对19类的

        # 加载图像数据
        cancer_type, file_name = slide_id.split('/')
        file_n = file_name.split('.svs')[0]
        full_path = os.path.join(self.data_root_dir, cancer_type, 'pt_files', '{}.pt'.format(file_n))
        features = torch.load(full_path)

        label = torch.tensor(label)

        info = {
            'slide_id': slide_id,
            'case_id': case_id,
            'client_id': client_id,
            'index': idx
        }

        return features, label

    def get_class_distribution(self):
        """获取类别分布"""
        return self.metadata_df['label'].value_counts().sort_index()

    def get_client_distribution(self):
        """获取客户端分布"""
        return self.metadata_df['client_id'].value_counts()

    def get_split_info(self):
        """获取数据集划分信息"""
        info = {
            'total_samples': len(self),
            'class_distribution': self.get_class_distribution().to_dict(),
            'client_distribution': self.get_client_distribution().to_dict()
        }
        if 'split_set' in self.metadata_df.columns:
            info['split_set_distribution'] = self.metadata_df['split_set'].value_counts().to_dict()
        return info