from __future__ import print_function, division
import os
import torch
import numpy as np
import pandas as pd
import math
import re
import pdb
import pickle
from scipy import stats

from torch.utils.data import Dataset
import h5py

from utils.utils import generate_split, nth, random_point_sample


def save_splits(split_datasets, column_keys, filename, boolean_style=False):
    splits = [split_datasets[i].slide_data['slide_id'] for i in range(len(split_datasets))]
    if not boolean_style:
        df = pd.concat(splits, ignore_index=True, axis=1)
        df.columns = column_keys
    else:
        df = pd.concat(splits, ignore_index=True, axis=0)
        index = df.values.tolist()
        one_hot = np.eye(len(split_datasets)).astype(bool)
        bool_array = np.repeat(one_hot, [len(dset) for dset in split_datasets], axis=0)
        df = pd.DataFrame(bool_array, index=index, columns=['train', 'val', 'test'])

    df.to_csv(filename)
    print()


class Generic_WSI_Classification_Dataset(Dataset):
    def __init__(self,
                 csv_path='dataset_csv/ccrcc_clean.csv',
                 shuffle=False,
                 seed=7,
                 print_info=True,
                 label_dict={},
                 ignore=[],
                 patient_strat=False,
                 label_col=None,
                 inst=None,
                 patient_voting='max',
                 site_col='institute',
                 multi_site=True,
                 filter_dict={},
                 ):
        """
        Args:
            csv_file (string): Path to the csv file with annotations.
            shuffle (boolean): Whether to shuffle
            seed (int): random seed for shuffling the data
            print_info (boolean): Whether to print a summary of the dataset
            label_dict (dict): Dictionary with key, value pairs for converting str labels to int
            ignore (list): List containing class labels to ignore
            patient_voting (string): Rule for deciding the patient-level label
        """
        self.multi_site_ratio_dict = None
        self.custom_test_ids = None
        self.seed = seed
        self.print_info = print_info
        self.patient_strat = patient_strat
        self.train_ids, self.val_ids, self.test_ids = (None, None, None)
        self.data_dir = None
        self.inst = inst
        if not label_col:
            label_col = 'label'

        self.label_col = label_col
        self.site_col = site_col

        slide_data = pd.read_csv(csv_path)

        self.label_dict = label_dict
        self.num_classes = len(set(self.label_dict.values()))
        self.institutes = slide_data[site_col].unique()

        slide_data = self.df_prep(slide_data, self.label_dict, ignore, self.label_col, multi_site, self.site_col,
                                  filter_dict)

        if multi_site:
            # label_dict = self.init_multi_site_label_dict(slide_data, label_dict, site_col)
            multi_site_label_dict = self.init_multi_site_label_dict(slide_data, label_dict, site_col)
            self.multi_site_label_dict = multi_site_label_dict

        ###shuffle data
        if shuffle:
            np.random.seed(seed)
            np.random.shuffle(slide_data)

        self.slide_data = slide_data

        self.patient_data_prep(patient_voting)
        self.cls_ids_prep()

        if print_info:
            self.summarize()

    def cls_ids_prep(self):
        # store ids corresponding each class at the patient or case level
        self.patient_cls_ids = [[] for i in range(self.num_classes)]
        for i in range(self.num_classes):
            self.patient_cls_ids[i] = np.where(self.patient_data['label'] == i)[0]

        # store ids corresponding each class at the slide level
        self.slide_cls_ids = [[] for i in range(self.num_classes)]
        for i in range(self.num_classes):
            self.slide_cls_ids[i] = np.where(self.slide_data['label'] == i)[0]

    def patient_data_prep(self, patient_voting='max'):
        patients = np.unique(np.array(self.slide_data['case_id']))  # get unique patients
        patient_labels = []

        for p in patients:
            locations = self.slide_data[self.slide_data['case_id'] == p].index.tolist()
            assert len(locations) > 0
            label = self.slide_data['label'][locations].values
            if patient_voting == 'max':
                label = label.max()  # get patient label (MIL convention)
            elif patient_voting == 'maj':
                label = stats.mode(label)[0]
            else:
                raise NotImplementedError
            patient_labels.append(label)

        self.patient_data = {'case_id': patients, 'label': np.array(patient_labels)}

    # @staticmethod	# 静态函数 不依赖实例而存在 调用用类名调用Dataset.xxx 这里更改为实例调用函数
    def init_multi_site_label_dict(self, slide_data, label_dict, site_col='site'):
        print('initiating multi-source label dictionary')
        sites = slide_data[site_col].unique()
        sites = sites[sites != 'non_site']  # 因为site的这个multi_site_label_dict用于训练 去掉non-site对应的val/test情况
        multi_site_dict = {}
        multi_site_ratio_dict = {}
        num_classes = len(label_dict)
        for key, val in label_dict.items():
            for idx, site in enumerate(sites):
                site_key = (key, site)  # (类别, 中心)
                site_num = (slide_data[site_col] == site).sum()
                site_val = ((slide_data[site_col] == site) & (slide_data[self.label_col] == key)).sum()
                multi_site_dict.update({site_key: site_val})
                multi_site_ratio_dict.update({site_key: site_val / site_num})  # # 记录类别占比（当前中心下，该类别数量 / 中心总数据量）
                print('{} : {}'.format(site_key, site_val))
        self.multi_site_ratio_dict = multi_site_ratio_dict
        return multi_site_dict

    # @staticmethod
    # def init_multi_site_label_dict(slide_data, label_dict, site_col='site'):
    # 	print('initiating multi-source label dictionary')
    # 	sites = slide_data[site_col].unique()
    # 	multi_site_dict = {}
    # 	num_classes = len(label_dict)
    # 	for key, val in label_dict.items():
    # 		for idx, site in enumerate(sites):
    # 			site_key = (key, site)
    # 			site_val = val+idx*num_classes
    # 			multi_site_dict.update({site_key:site_val})
    # 			print('{} : {}'.format(site_key, site_val))
    # 	return multi_site_dict

    @staticmethod
    def df_prep(data, label_dict, ignore, label_col, multi_site=False, site_col=None, filter_dict={}):
        if label_col != 'label':
            data['label'] = data[label_col].copy()

        mask = data['label'].isin(ignore)
        data = data[~mask]
        data.reset_index(drop=True, inplace=True)
        for i in data.index:
            key = data.loc[i, 'label']
            # if multi_site:
            # 	site = data.loc[i, site_col]
            # 	key = (key, site)
            data.at[i, 'label'] = label_dict[key]

        if len(filter_dict) > 0:
            filter_mask = np.full(len(data), True, bool)
            assert 'label' not in filter_dict.keys()
            for key, val in filter_dict.items():
                mask = data[key].isin(val)
                filter_mask = np.logical_and(filter_mask, mask)
            data = data[filter_mask]
        return data

    def __len__(self):
        if self.patient_strat:
            return len(self.patient_data['case_id'])

        else:
            return len(self.slide_data)

    def summarize(self):
        print("label column: {}".format(self.label_col))
        print("label dictionary: {}".format(self.label_dict))
        print("number of classes: {}".format(self.num_classes))
        print("slide-level counts: ", '\n', self.slide_data['label'].value_counts(sort=False))
        for i in range(self.num_classes):
            print('Patient-LVL; Number of samples registered in class %d: %d' % (i, self.patient_cls_ids[i].shape[0]))
            print('Slide-LVL; Number of samples registered in class %d: %d' % (i, self.slide_cls_ids[i].shape[0]))

    def create_splits(self, k=3, val_num=(25, 25), test_num=(40, 40), label_frac=1.0, custom_test_ids=None):
        settings = {
            'n_splits': k,
            'val_num': val_num,
            'test_num': test_num,
            'label_frac': label_frac,
            'seed': self.seed,
            'custom_test_ids': self.custom_test_ids
        }

        if self.patient_strat:
            settings.update({'cls_ids': self.patient_cls_ids, 'samples': len(self.patient_data['case_id'])})
        else:
            settings.update({'cls_ids': self.slide_cls_ids, 'samples': len(self.slide_data)})

        self.split_gen = generate_split(**settings)

    def set_splits(self, start_from=None):
        if start_from:
            ids = nth(self.split_gen, start_from)

        else:
            ids = next(self.split_gen)

        if self.patient_strat:
            slide_ids = [[] for i in range(len(ids))]

            for split in range(len(ids)):
                for idx in ids[split]:
                    case_id = self.patient_data['case_id'][idx]
                    slide_indices = self.slide_data[self.slide_data['case_id'] == case_id].index.tolist()
                    slide_ids[split].extend(slide_indices)

            self.train_ids, self.val_ids, self.test_ids = slide_ids[0], slide_ids[1], slide_ids[2]

        else:
            self.train_ids, self.val_ids, self.test_ids = ids

    def get_split_from_df(self, split):
        split = split.dropna().reset_index(drop=True)
        if len(split) > 0:
            if '/' in self.slide_data['slide_id'][0]:
                # 表明slide_id记录的是路径 需要手动剥离出slide_name
                slide_id = self.slide_data['slide_id'].str.split('/').str[-1]
            mask = slide_id.isin(split.tolist())  # slide_id 是当前 cancer_type csv下所有slide
            df_slice = self.slide_data[mask].dropna().reset_index(drop=True)
            split = Generic_Split(df_slice, data_dir=self.data_dir, num_classes=self.num_classes)
        else:
            split = None

        return split

    def get_merged_split_from_df(self, all_splits, split_keys=['train']):
        merged_split = []
        for split_key in split_keys:
            split = all_splits[split_key]
            split = split.dropna().reset_index(drop=True).tolist()
            merged_split.extend(split)

        if len(split) > 0:
            mask = self.slide_data['slide_id'].isin(merged_split)
            df_slice = self.slide_data[mask].dropna().reset_index(drop=True)
            split = Generic_Split(df_slice, data_dir=self.data_dir, num_classes=self.num_classes)
        else:
            split = None

        return split

    def return_splits(self, from_id=True, csv_path=None, no_fl=False):

        if from_id:
            if len(self.train_ids) > 0:
                train_data = self.slide_data.loc[self.train_ids].reset_index(drop=True)
                train_split = Generic_Split(train_data, data_dir=self.data_dir, num_classes=self.num_classes)

            else:
                train_split = None

            if len(self.val_ids) > 0:
                val_data = self.slide_data.loc[self.val_ids].reset_index(drop=True)
                val_split = Generic_Split(val_data, data_dir=self.data_dir, num_classes=self.num_classes)

            else:
                val_split = None

            if len(self.test_ids) > 0:
                test_data = self.slide_data.loc[self.test_ids].reset_index(drop=True)
                test_split = Generic_Split(test_data, data_dir=self.data_dir, num_classes=self.num_classes)

            else:
                test_split = None

            return train_split, val_split, test_split

        else:
            assert csv_path
            all_splits = pd.read_csv(csv_path)
            # train_split = self.get_split_from_df(all_splits, 'train')
            val_split = self.get_split_from_df(all_splits['val'])
            test_split = self.get_split_from_df(all_splits['test'])

            train_splits = []
            if no_fl:
                train_split = all_splits['train']
                train_splits.append(self.get_split_from_df(train_split))
            elif self.inst is not None:
                mask = all_splits['train'].isin(self.slide_data[self.slide_data['institute'] == self.inst].slide_id)
                train_split = all_splits.loc[mask, 'train']
                train_splits.append(self.get_split_from_df(train_split))
            else:
                # IF ： split的信息都是放一起的
                # if len(self.institutes) > 1:
                # 	for inst in self.institutes:
                # 		mask = all_splits['train'].isin(self.slide_data[self.slide_data['institute']==inst].slide_id)
                # 		train_split = all_splits.loc[mask, 'train']
                # 		train_splits.append(self.get_split_from_df(train_split))
                # else:
                # 	assert self.institutes==1
                # 	train_split = all_splits['train']
                # 	train_splits.append(self.get_split_from_df(train_split))

                for inst in self.institutes:
                    # though 'inst'取值有9种 包含一个'non-site' 但是最后确认额s依然要和train split对比 所以'non-site'的mask全是flase train_splits=0
                    if inst == 'non_site':
                        # 针对没有分配site的数据集 test/val
                        continue
                    inst_df = self.slide_data[self.slide_data['institute'] == inst]
                    if '/' in self.slide_data['slide_id'][0]:
                        # 表明slide_id记录的是路径 需要手动剥离出slide_name
                        slide_id = inst_df['slide_id'].str.split('/').str[-1]
                        mask = all_splits['train'].isin(slide_id)  # 把路径去掉只保留filename
                    else:
                        mask = all_splits['train'].isin(inst_df.slide_id)
                    train_split = all_splits.loc[mask, 'train']
                    train_splits.append(self.get_split_from_df(train_split))

            return train_splits, val_split, test_split

    def get_list(self, ids):
        return self.slide_data['slide_id'][ids]

    def getlabel(self, ids):
        return self.slide_data['label'][ids]

    def __getitem__(self, idx):
        return None

    def test_split_gen(self, return_descriptor=False):
        if return_descriptor:
            index = [list(self.label_dict.keys())[list(self.label_dict.values()).index(i)] for i in
                     range(self.num_classes)]
            columns = ['train', 'val', 'test']
            df = pd.DataFrame(np.full((len(index), len(columns)), 0, dtype=np.int32), index=index,
                              columns=columns)
        count = len(self.train_ids)
        print('\nnumber of training samples: {}'.format(count))
        labels = self.getlabel(self.train_ids)
        unique, counts = np.unique(labels, return_counts=True)
        missing_classes = np.setdiff1d(np.arange(self.num_classes), unique)
        unique = np.append(unique, missing_classes)
        counts = np.append(counts, np.full(len(missing_classes), 0))
        inds = unique.argsort()
        counts = counts[inds]
        for u in range(len(unique)):
            print('number of samples in cls {}: {}'.format(unique[u], counts[u]))
            if return_descriptor:
                df.loc[index[u], 'train'] = counts[u]

        count = len(self.val_ids)
        print('\nnumber of val samples: {}'.format(count))
        labels = self.getlabel(self.val_ids)
        unique, counts = np.unique(labels, return_counts=True)
        missing_classes = np.setdiff1d(np.arange(self.num_classes), unique)
        unique = np.append(unique, missing_classes)
        counts = np.append(counts, np.full(len(missing_classes), 0))
        inds = unique.argsort()
        counts = counts[inds]
        for u in range(len(unique)):
            print('number of samples in cls {}: {}'.format(unique[u], counts[u]))
            if return_descriptor:
                df.loc[index[u], 'val'] = counts[u]

        count = len(self.test_ids)
        print('\nnumber of test samples: {}'.format(count))
        labels = self.getlabel(self.test_ids)
        unique, counts = np.unique(labels, return_counts=True)
        missing_classes = np.setdiff1d(np.arange(self.num_classes), unique)
        unique = np.append(unique, missing_classes)
        counts = np.append(counts, np.full(len(missing_classes), 0))
        inds = unique.argsort()
        counts = counts[inds]
        for u in range(len(unique)):
            print('number of samples in cls {}: {}'.format(unique[u], counts[u]))
            if return_descriptor:
                df.loc[index[u], 'test'] = counts[u]

        assert len(np.intersect1d(self.train_ids, self.test_ids)) == 0
        assert len(np.intersect1d(self.train_ids, self.val_ids)) == 0
        assert len(np.intersect1d(self.val_ids, self.test_ids)) == 0

        if return_descriptor:
            return df

    def save_split(self, filename):
        train_split = self.get_list(self.train_ids)
        val_split = self.get_list(self.val_ids)
        test_split = self.get_list(self.test_ids)
        df_tr = pd.DataFrame({'train': train_split})
        df_v = pd.DataFrame({'val': val_split})
        df_t = pd.DataFrame({'test': test_split})
        df = pd.concat([df_tr, df_v, df_t], axis=1)
        df.to_csv(filename, index=False)


class Generic_MIL_Dataset(Generic_WSI_Classification_Dataset):
    def __init__(self,
                 data_dir,
                 **kwargs):
        super(Generic_MIL_Dataset, self).__init__(**kwargs)
        self.data_dir = data_dir
        self.use_h5 = False


    def load_from_h5(self, toggle):
        self.use_h5 = toggle

    def __getitem__(self, idx):
        slide_id = self.slide_data['slide_id'][idx]
        try:
            if self.hierachy:
                cancer_type_str = self.slide_data['type_label'][idx]
                assert cancer_type_str in self.type_map, f"未知的癌种: {cancer_type_str}"  # 检查癌种是否存在于映射

                subtype_str = self.slide_data['original_label'][idx]
                assert cancer_type_str in self.subtype_maps, f"癌种 {cancer_type_str} 没有亚型映射"  # 检查亚型是否存在于对应癌种的映射中
                assert subtype_str in self.subtype_maps[cancer_type_str], \
                    f"亚型 {subtype_str} 不属于癌种 {cancer_type_str}！"

                type_label_idx = self.type_map[cancer_type_str]
                subtype_label_idx = self.subtype_maps[cancer_type_str][subtype_str]
            else:
                label = self.slide_data['label'][idx]
        except Exception as e:
            print(f"!!!!!!!!!! 在索引 {idx} 处发生致命错误 !!!!!!!!!!")
            print(f"数据信息: \n{cancer_type_str}+{subtype_str}")
            print(f"错误信息: {e}")
            # 重新抛出异常，让DataLoader捕获
            raise e

        if type(self.data_dir) == dict:
            source = self.slide_data['data_source'][idx]
            data_dir = self.data_dir[source]
        else:
            data_dir = self.data_dir

        if not self.use_h5:
            if self.data_dir:
                ###
                # 若slide_id 并非与文件夹内部对齐 这里做调整
                ###
                cancer_type, file_name = slide_id.split('/')
                file_n = file_name.split('.svs')[0]
                full_path = os.path.join(data_dir, cancer_type, 'pt_files', '{}.pt'.format(file_n))
                features = torch.load(full_path)
                feature_sample = random_point_sample(features, self.npoint)  ### 模仿DDA中随机采样 1024个点

                if self.hierachy:
                    return feature_sample, (type_label_idx, subtype_label_idx, cancer_type_str)
                else:
                    return feature_sample, label

            else:
                return slide_id, label

        else:
            full_path = os.path.join(data_dir, 'h5_files', '{}.h5'.format(slide_id))
            with h5py.File(full_path, 'r') as hdf5_file:
                features = hdf5_file['features'][:]
                coords = hdf5_file['coords'][:]

            features = torch.from_numpy(features)
            return features, label, coords


class Generic_Split(Generic_MIL_Dataset):
    def __init__(self, slide_data, data_dir=None, num_classes=2):
        self.use_h5 = False
        self.slide_data = slide_data
        self.data_dir = data_dir
        self.npoint = 1024  ###
        self.num_classes = num_classes
        self.slide_cls_ids = [[] for i in range(self.num_classes)]
        for i in range(self.num_classes):
            self.slide_cls_ids[i] = np.where(self.slide_data['label'] == i)[0]

        ### hierachy分类需要两级标签
        ### 1. type
        self.hierachy = 1
        self.unique_cancer_types = sorted(self.slide_data[
                                              'type_label'].unique())  # 癌种 (大类) 标签映射:['BLCA', 'BRCA', 'ESCA', 'NSCLC', 'RCC', 'TGCT', 'THCA', 'UCEC']
        # self.type_map = {label: i for i, label in enumerate(self.unique_cancer_types)}	#
        self.type_map = {'BLCA': 0, 'BRCA': 1, 'ESCA': 2, 'NSCLC': 3, 'RCC': 4, 'TGCT': 5, 'THCA': 6, 'UCEC': 7}
        self.inverse_type_map = {i: label for label, i in
                                 self.type_map.items()}  # {0: 'BLCA', 1: 'BRCA', 2: 'ESCA', 3: 'NSCLC', 4: 'RCC', 5: 'TGCT', 6: 'THCA', 7: 'UCEC'}

        # 2. subtype
        unique_subtype = self.slide_data[['original_label', 'label']].drop_duplicates()  # dataframe

        # 这一步目的是每一个site读入slide_data时候，自动读入类的信息；但是由于split中存在少一类/多一类的情况，需要固定指定
        # self.subtype_map_own = dict(zip(self.slide_data['original_label'],self.slide_data['label']))
        # {'BLCA_Adenomas and Adenocarcinomas_18': 8, 'TCGA_ IDC_pan_can_atlas_2018_clinical_data': 0, 'TCGA_ ILC_pan_can_atlas_2018_clinical_data': 1, 'ESCA_Adenomas and Adenocarcinomas_18': 18, 'Squamous Cell Neoplasms_18': 17, 'LUAD': 2, 'LUSC': 3, 'KIRP': 9, 'KIRC': 10, 'KICH': 11, 'mixed germ cell tumor': 4, 'Non-seminoma': 5, 'Seminoma': 6, 'Papillary Adenocarcinoma': 16, 'Papillary Carcinoma Follicular Variant': 15, 'Papillary Carcinoma Columnar Cell': 14, 'ade': 12, 'cystic': 13}
        # self.subtype_maps = {}  # 亚型 (小类) 标签映射 (为每个癌种内部创建独立的映射)
        # for cancer_type in self.unique_cancer_types:
        # 	sub_df = self.slide_data[self.slide_data['type_label'] == cancer_type]
        # 	unique_subtypes = sorted(sub_df['original_label'].unique())
        # 	self.subtype_maps[cancer_type] = {label: i for i, label in enumerate(unique_subtypes)}
        self.subtype_map_own = {'BLCA_Adenomas and Adenocarcinomas_18': 8,
                                'Papillary Transitional Cell Carcinoma_18': 7,
                                'TCGA_ IDC_pan_can_atlas_2018_clinical_data': 0,
                                'TCGA_ ILC_pan_can_atlas_2018_clinical_data': 1,
                                'ESCA_Adenomas and Adenocarcinomas_18': 18, 'Squamous Cell Neoplasms_18': 17, 'LUAD': 2,
                                'LUSC': 3, 'KIRP': 9, 'KIRC': 10, 'KICH': 11, 'mixed germ cell tumor': 4,
                                'Non-seminoma': 5, 'Seminoma': 6, 'Papillary Adenocarcinoma': 16,
                                'Papillary Carcinoma Follicular Variant': 15, 'Papillary Carcinoma Columnar Cell': 14,
                                'ade': 12, 'cystic': 13}
        self.subtype_maps = {
            'BLCA': {'Papillary Transitional Cell Carcinoma_18': 0, 'BLCA_Adenomas and Adenocarcinomas_18': 1},
            'BRCA': {'TCGA_ IDC_pan_can_atlas_2018_clinical_data': 0, 'TCGA_ ILC_pan_can_atlas_2018_clinical_data': 1},
            'ESCA': {'ESCA_Adenomas and Adenocarcinomas_18': 0, 'Squamous Cell Neoplasms_18': 1},
            'NSCLC': {'LUAD': 0, 'LUSC': 1}, 'RCC': {'KICH': 0, 'KIRC': 1, 'KIRP': 2},
            'TGCT': {'Non-seminoma': 0, 'Seminoma': 1, 'mixed germ cell tumor': 2},
            'THCA': {'Papillary Adenocarcinoma': 0, 'Papillary Carcinoma Columnar Cell': 1,
                     'Papillary Carcinoma Follicular Variant': 2}, 'UCEC': {'ade': 0, 'cystic': 1}}

    ###

    def __len__(self):
        return len(self.slide_data)

