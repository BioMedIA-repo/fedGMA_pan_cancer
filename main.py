import pandas as pd

from args import args_parser
import os
import numpy as np
import torch
from datasets.dataset_utils import create_federated_dataloaders
from torch.utils.tensorboard import SummaryWriter

def seed_torch(seed=7):
    import random
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        print("I'm using GPU!!!")
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def generic_result_csv(result_file,dict2,client_results):
    df_global = pd.DataFrame([dict2])
    df_global['Client'] = 'Global'

    if client_results:
        df_clients = pd.DataFrame.from_dict(client_results, orient='index')
        df_clients.index.name = 'Client'
        df_clients = df_clients.reset_index()
        df_final = pd.concat([df_clients, df_global], ignore_index=True)
    else:
        df_final = df_global

    df_final.to_csv(result_file, index=False)
    print(f"结果已保存到 {result_file}")


def init_fl_model(args):
    if args.fl_model_name == 'fedavg':
        from fed_models.fedavg.server import FedPer
        fl_model = FedPer(args)
    elif args.fl_model_name == 'LIGHT_5':
        from fed_models.LIGHT_5.server import LIGHT_5
        fl_model = LIGHT_5(args)
    else:
        print('# To do fl_model.')
    return fl_model



def main():
    args = args_parser()

    class_dict = {'BRCA':2,'NSCLC':2,'TGCT':3,'BLCA':2,'RCC':3,'UCEC':2,'THCA':3,'ESCA':2}

    filtered_dict = [item for item in class_dict.items() if item[0] != args.test_domain] # 过滤一下test domain
    class_dict_num = {i:values for i,(_,values) in enumerate(filtered_dict)}
    args.class_dict_num = class_dict_num    # 仅包含要train的domain

    seed_torch(args.seed)
    if not os.path.isdir(args.results_dir):
        os.mkdir(args.results_dir)
    args.results_dir = os.path.join(args.results_dir, str(args.exp_code) + '_s{}'.format(args.seed),args.fl_model_name)
    if not os.path.isdir(args.results_dir):
        os.makedirs(args.results_dir, exist_ok=True)

    feature_Ex = '/root/autodl-tmp/data/111classification_features_dir'
    data_split_dir = '/root/autodl-tmp/MIL_project/HistoFL-master/dataset_csv/pre-cancer_pre-client_setting/split'

    subtype_maps = {
        'BLCA': {'Papillary Transitional Cell Carcinoma_18': 0, 'BLCA_Adenomas and Adenocarcinomas_18': 1},
        'BRCA': {'TCGA_ IDC_pan_can_atlas_2018_clinical_data': 0, 'TCGA_ ILC_pan_can_atlas_2018_clinical_data': 1},
        'ESCA': {'ESCA_Adenomas and Adenocarcinomas_18': 0, 'Squamous Cell Neoplasms_18': 1},
        'NSCLC': {'LUAD': 0, 'LUSC': 1}, 'RCC': {'KICH': 0, 'KIRC': 1, 'KIRP': 2},
        'TGCT': {'Non-seminoma': 0, 'Seminoma': 1, 'mixed germ cell tumor': 2},
        'THCA': {'Papillary Adenocarcinoma': 0, 'Papillary Carcinoma Columnar Cell': 1,
                 'Papillary Carcinoma Follicular Variant': 2}, 'UCEC': {'ade': 0, 'cystic': 1}}

    if args.k_start == -1:
        start = 0
    else:
        start = args.k_start
    if args.k_end == -1:
        end = args.k
    else:
        end = args.k_end
    folds = np.arange(start, end)

    for i in folds:
        args.results_dir_domain = os.path.join(args.results_dir, f'fold_{i}',args.test_domain)
        writer_path = os.path.join(args.results_dir_domain, 'logs')
        args.checkpoint_dir = os.path.join(args.results_dir_domain, 'checkpoint')
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        os.makedirs(writer_path, exist_ok=True)
        writer = SummaryWriter(writer_path)

        merged_file = os.path.join(data_split_dir,f'split_dummy_{i}.csv')
        merged_df = pd.read_csv(merged_file)

        for key, values in subtype_maps.items():
            for key_s, values_s in values.items():
                mask = (merged_df['type_label'] == key) & (merged_df['original_label'] == key_s)
                if merged_df[mask].shape[0] > 0:
                    merged_df.loc[mask, 'diagnsis_subtype_label'] = values_s

        all_client_ids = merged_df['client_id'].unique()
        client_dataloaders,global_test_loader,global_train_loader = create_federated_dataloaders(
            metadata_df=merged_df,
            client_ids=all_client_ids,
            data_root_dir=feature_Ex,
            test_domain = args.test_domain,
            global_train_ratio=args.global_train_ratio,
            batch_size=args.B
        )

        fl_model = init_fl_model(args)
        if args.eval_global_val:
            print('------------------------- Use eval_global_val !!! ---------------------------')
            save_history_dir = os.path.join(args.results_dir,'figures')
            os.makedirs(save_history_dir, exist_ok=True)
            nn, clients_test_result = fl_model.server_val(save_history_dir,client_dataloaders, global_train_loader, global_test_loader, writer)
        else:
            print('------------------------- Not use eval_global_val !!! ------------------------- ')
            nn, clients_test_result = fl_model.server(client_dataloaders,global_train_loader, global_test_loader,writer)

        result = fl_model.global_test(global_train_loader, global_test_loader,writer)

        result_file = f'{args.results_dir_domain}/summary_{i}.csv'
        result_dir = os.path.dirname(result_file)
        os.makedirs(result_dir, exist_ok=True)
        generic_result_csv(result_file,result,clients_test_result)

        writer.close()

if __name__ == '__main__':

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    main()
