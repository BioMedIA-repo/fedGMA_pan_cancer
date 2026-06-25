import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from collections import defaultdict


def split_data_patient_wise(metadata_df, client_id_column='client_id',
                            case_id_column='case_id', label_column='label',
                            test_global_ratio=0.2, seed=42):
    """
    以病人为单位进行严格的数据划分，确保同一病人的所有数据都在同一集合中。

    Args:
        metadata_df (DataFrame): 包含metadata的DataFrame，必须包含列：
                                - case_id_column: 病人ID
                                - client_id_column: 客户端ID
                                - label_column: 标签
        test_global_ratio (float): 用于全局测试集的病人比例。
        seed (int): 随机种子。

    Returns:
        global_test_cases (Dict): 每个客户端贡献给全局测试集的病人ID {client_id: [case_ids]}
        client_data_dict (Dict): 每个客户端的本地数据划分 {client_id: {'train': [case_ids], 'val': [case_ids], 'local_test': [case_ids]}}
        split_mapping (DataFrame): 每个病人被划分到哪个集合的详细映射
    """

    # 初始化返回字典
    global_test_cases = defaultdict(list)
    client_data_dict = defaultdict(lambda: defaultdict(list))
    split_mapping = []

    # 获取所有唯一的客户端ID
    unique_clients = metadata_df[client_id_column].unique()

    # 第一步：为每个客户端找出所有的唯一病人
    client_patients = {}
    for client in unique_clients:
        client_data = metadata_df[metadata_df[client_id_column] == client]
        unique_patients = client_data[case_id_column].unique()
        client_patients[client] = unique_patients
        print(f"客户端 {client} 有 {len(unique_patients)} 个病人")

    # 第二步：在每个客户端内部，以病人为单位进行分层抽样
    for client, patient_list in client_patients.items():
        # 获取这些病人的标签（取每个病人的第一个样本的标签作为代表）
        patient_labels = []
        for patient in patient_list:
            patient_label = metadata_df[
                (metadata_df[case_id_column] == patient) &
                (metadata_df[client_id_column] == client)
                ][label_column].iloc[0]
            patient_labels.append(patient_label)

        if len(patient_list) == 0:
            continue

        # 在当前客户端内部进行分层抽样，分出全局测试集的病人
        patients_remaining, patients_global = train_test_split(
            patient_list,
            test_size=test_global_ratio,
            random_state=seed,
            shuffle=True,
            stratify=patient_labels  # 按病人标签分层
        )

        # 存储该客户端贡献的全局测试集病人
        global_test_cases[client].extend(patients_global)

        for patient in patients_global:
            # 获取这个病人的所有slide_id
            patient_slides = metadata_df[
                (metadata_df[case_id_column] == patient) &
                (metadata_df[client_id_column] == client)
                ]['slide_id'].unique()

            for slide_id in patient_slides:
                split_mapping.append({
                    'case_id': patient,
                    'slide_id': slide_id,  # 新增slide_id记录
                    'client_id': client,
                    'split_set': 'global_test'
                })

        # 第三步：将该客户端的剩余病人划分为本地训练集、验证集和测试集
        remaining_labels = []
        for patient in patients_remaining:
            patient_label = metadata_df[
                (metadata_df[case_id_column] == patient) &
                (metadata_df[client_id_column] == client)
                ][label_column].iloc[0]
            remaining_labels.append(patient_label)

        # 先分出一个本地测试集（病人级别）
        patients_train_val, patients_local_test = train_test_split(
            patients_remaining,
            test_size=0.2,  # 剩余病人的20%作为本地测试集
            random_state=seed,
            shuffle=True,
            stratify=remaining_labels
        )

        # 获取训练验证集病人的标签
        train_val_labels = []
        for patient in patients_train_val:
            patient_label = metadata_df[
                (metadata_df[case_id_column] == patient) &
                (metadata_df[client_id_column] == client)
                ][label_column].iloc[0]
            train_val_labels.append(patient_label)

        # 再将剩余病人划分为训练集和验证集
        patients_train, patients_val = train_test_split(
            patients_train_val,
            test_size=0.125,  # 占剩余病人的12.5%
            random_state=seed,
            shuffle=True,
            stratify=train_val_labels
        )

        # 存储该客户端的本地数据划分
        client_data_dict[client]['train'] = patients_train.tolist()
        client_data_dict[client]['val'] = patients_val.tolist()
        client_data_dict[client]['local_test'] = patients_local_test.tolist()


        for patient in patients_train:
            patient_slides = metadata_df[
                (metadata_df[case_id_column] == patient) &
                (metadata_df[client_id_column] == client)
                ]['slide_id'].unique()

            for slide_id in patient_slides:
                split_mapping.append({
                    'case_id': patient,
                    'slide_id': slide_id,
                    'client_id': client,
                    'split_set': f'{client}_train'
                })
        for patient in patients_val:
            patient_slides = metadata_df[
                (metadata_df[case_id_column] == patient) &
                (metadata_df[client_id_column] == client)
                ]['slide_id'].unique()

            for slide_id in patient_slides:
                split_mapping.append({
                    'case_id': patient,
                    'slide_id': slide_id,
                    'client_id': client,
                    'split_set': f'{client}_val'
                })
        for patient in patients_local_test:
            patient_slides = metadata_df[
                (metadata_df[case_id_column] == patient) &
                (metadata_df[client_id_column] == client)
                ]['slide_id'].unique()

            for slide_id in patient_slides:
                split_mapping.append({
                    'case_id': patient,
                    'slide_id': slide_id,
                    'client_id': client,
                    'split_set': f'{client}_local_test'
                })

    # 创建划分映射的DataFrame
    split_df = pd.DataFrame(split_mapping)

    return global_test_cases, client_data_dict, split_df


def create_data_splits_from_mapping(metadata_df, split_df):
    """
    根据划分映射创建最终的数据索引列表
    """
    # 合并元数据和划分信息（现在需要基于case_id和slide_id合并）
    merged_df = metadata_df.merge(
        split_df,
        on=['case_id', 'slide_id', 'client_id']  # 增加slide_id
    )
    ### 保存
    merged_df.to_csv(
        '/dataset_csv/pre-cancer_pre-client_setting/split/split_dummy_2.csv')

    global_test_indices = merged_df[merged_df['split_set'] == 'global_test'].index.tolist()

    client_indices_dict = defaultdict(dict)
    unique_clients = merged_df['client_id'].unique()

    for client in unique_clients:
        client_data = merged_df[merged_df['client_id'] == client]

        client_indices_dict[client]['train'] = client_data[
            client_data['split_set'] == f'{client}_train'].index.tolist()
        client_indices_dict[client]['val'] = client_data[
            client_data['split_set'] == f'{client}_val'].index.tolist()
        client_indices_dict[client]['local_test'] = client_data[
            client_data['split_set'] == f'{client}_local_test'].index.tolist()

    return global_test_indices, client_indices_dict

# --- test ---
if __name__ == "__main__":
    np.random.seed(44)  # 42/43/44

    data_file = '/data/qgking/syf/MIL_project/HistoFL-master/dataset_csv/pre-cancer_pre-client_setting/splits_0_fl_dummy_dataset.csv'
    metadata_df = pd.read_csv(data_file)

    # 执行病人级别的划分
    global_test_cases, client_data_dict, split_df = split_data_patient_wise(
        metadata_df,
        client_id_column='client_id',
        case_id_column='case_id',
        label_column='original_label',
        test_global_ratio=0.2,
        seed=44 # 42/43/44
    )

    # 创建最终的样本索引划分
    global_test_indices, client_indices_dict = create_data_splits_from_mapping(metadata_df, split_df)

    # 打印统计信息
    print("=== 划分结果统计 ===")
    print(f"全局测试集样本数: {len(global_test_indices)}")
    print(f"全局测试集病人数: {split_df[split_df['split_set'] == 'global_test']['case_id'].nunique()}")
    print()

    for client in client_data_dict.keys():
        print(f"客户端 {client}:")
        print(f"  训练集: {len(client_indices_dict[client]['train'])} 样本, "
              f"{len(client_data_dict[client]['train'])} 病人")
        print(f"  验证集: {len(client_indices_dict[client]['val'])} 样本, "
              f"{len(client_data_dict[client]['val'])} 病人")
        print(f"  本地测试集: {len(client_indices_dict[client]['local_test'])} 样本, "
              f"{len(client_data_dict[client]['local_test'])} 病人")
        print()

    print("=== 验证划分完整性 ===")
    for case_id in metadata_df['case_id'].unique():
        splits = split_df[split_df['case_id'] == case_id]['split_set'].unique()
        if len(splits) > 1:
            print(f"错误: 病人 {case_id} 被分到了多个集合: {splits}")
        else:
            print(f"病人 {case_id}  correctly assigned to: {splits[0]}")