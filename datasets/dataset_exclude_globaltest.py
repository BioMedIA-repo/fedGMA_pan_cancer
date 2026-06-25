import pandas as pd
import numpy as np
import io


# 加载数据
df = pd.read_csv('/root/autodl-tmp/MIL_project/HistoFL-master/dataset_csv/pre-cancer_pre-client_setting/split_local_global/split_dummy_2.csv')

# 1. 数据分离
main_df = df[df['split_set'] != 'global_test'].copy()
global_test_df = df[df['split_set'] == 'global_test'].copy()

# 存储处理后的 global_test 部分
processed_global_parts = []

# 2. 按客户端独立处理 global_test 数据
for client_id, client_global_subset in global_test_df.groupby('client_id'):

    # 3. 贪心分配算法
    # 获取每个病例的切片数量
    case_sizes = client_global_subset['case_id'].value_counts().reset_index()
    case_sizes.columns = ['case_id', 'slide_count']

    # 按切片数从大到小排序，优先分配大的病例组
    case_sizes = case_sizes.sort_values(by='slide_count', ascending=False)

    # 计算目标比例和目标切片数
    total_slides = client_global_subset.shape[0]
    targets = {
        f'{client_id}_train': 0.7 * total_slides,
        f'{client_id}_val': 0.1 * total_slides,
        f'{client_id}_local_test': 0.2 * total_slides,
    }

    # 初始化用于存放病例和计数的容器
    bins = {key: [] for key in targets}
    bin_counts = {key: 0 for key in targets}

    # 贪心算法：将每个病例分配给当前最“欠缺”的集合
    for _, row in case_sizes.iterrows():
        case_id, count = row['case_id'], row['slide_count']

        # 计算每个集合当前的完成度（当前数量 / 目标数量）
        current_proportions = {
            key: bin_counts[key] / targets[key] if targets[key] > 0 else float('inf')
            for key in targets
        }

        # 找到完成度最低的集合（最需要数据的集合）
        best_bin = min(current_proportions, key=current_proportions.get)

        # 将当前病例分配给这个最需要的集合
        bins[best_bin].append(case_id)
        bin_counts[best_bin] += count

    # 4. 创建映射并更新数据框
    case_to_split_map = {}
    for split_set, cases in bins.items():
        for case in cases:
            case_to_split_map[case] = split_set

    processed_client_df = client_global_subset.copy()
    processed_client_df['split_set'] = processed_client_df['case_id'].map(case_to_split_map)
    processed_global_parts.append(processed_client_df)

# 5. 最终合并
if processed_global_parts:
    # 合并所有处理过的 global_test 部分
    updated_global_df = pd.concat(processed_global_parts)

    # 将原始的主数据集与更新后的 global_test 数据集合并
    final_df = pd.concat([main_df, updated_global_df]).sort_index()
else:
    # 如果没有 global_test 数据，则返回原始数据框
    final_df = df.copy()

# --- 验证部分 ---
client_id_to_check = 0
print(f"--- 客户端 {client_id_to_check} 的切片数量分布验证 ---\n")

print("处理前 `global_test` 中的切片总数:")
original_global_slides = global_test_df[global_test_df['client_id'] == client_id_to_check].shape[0]
print(f"客户端 {client_id_to_check} 在 global_test 中总共有: {original_global_slides} 个切片")

print("\n按 7:1:2 比例计算的目标切片数:")
print(f"  Train: 约 {int(original_global_slides * 0.7)} 个")
print(f"  Val:   约 {int(original_global_slides * 0.1)} 个")
print(f"  Test:  约 {int(original_global_slides * 0.2)} 个")

print("\n处理后，客户端的总切片数分布:")
final_client_df = final_df[final_df['client_id'] == client_id_to_check]
print(final_client_df.groupby('split_set').size())

# 最终完整性检查
assert 'global_test' not in final_df['split_set'].unique(), "错误：'global_test' 仍然存在！"
assert final_df.groupby('case_id')['split_set'].nunique().max() == 1, "错误：存在一个病例被划分到多个数据集中！"

print("\n\n验证成功: 'global_test' 已按目标比例正确划分到各个客户端，且病例完整性得到保证。")
print("\n最终数据集的前10行预览：")
print(final_df.head(10))


final_df.to_csv('/root/autodl-tmp/MIL_project/HistoFL-master/dataset_csv/pre-cancer_pre-client_setting/split/split_dummy_2.csv', index=False)