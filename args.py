import argparse
import torch



def args_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument('--E', type=int, default=20, help='number of rounds of training')
    parser.add_argument('--r', type=int, default=20, help='number of communication rounds')
    parser.add_argument('--K', type=int, default=7, help='number of total train clients') # GA 8-1
    parser.add_argument('--input_dim', type=int, default=24 * 5, help='input dimension')
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
    parser.add_argument('--C', type=float, default=1.0, help='sampling rate')
    parser.add_argument('--B', type=int, default=1, help='local batch size')
    parser.add_argument('--Kp', type=int, default=2, help='number of personalized layers')
    parser.add_argument('--total', type=int, default=4, help='number of total layers')
    parser.add_argument('--optimizer', type=str, default='sgd', help='type of optimizer')
    parser.add_argument('--device', default=torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument('--weight_decay', type=float, default=5e-3, help='weight decay')
    parser.add_argument('--lr_step_size', type=int, default=10, help='weight decay')
    parser.add_argument('--gamma', type=float, default=0.1, help='weight decay')

    parser.add_argument('--seed', type=int, default=1,
                        help='random seed for reproducible experiment (default: 1)')
    parser.add_argument('--exp_code', type=str, default='cancer_subtype_personalize_GA',
                        help='experiment code for saving results')
    parser.add_argument('--results_dir', default='./results', help='results directory (default: ./results)')

    parser.add_argument('--k', type=int, default=3, help='number of folds (default: 3)')
    parser.add_argument('--k_start', type=int, default=1, help='start fold (default: -1, last fold)')
    parser.add_argument('--k_end', type=int, default=2, help='end fold (default: -1, first fold)')
    parser.add_argument('--dropout', type=bool, default=True, help='for abmil model setting')

    ###GA
    parser.add_argument("--test_domain", type=str, default='BLCA', help='the domain name for testing')
    parser.add_argument("--global_train_ratio", type=int, default=0.1, help='the ratio of test demain num for global train')
    parser.add_argument("--patience", type=int, default=5, help='earlystopping')
    parser.add_argument("--checkpoint_dir", type=str, default='')
    parser.add_argument('--n_classes', type=int, default=2,help='test domain subtypes ')
    ### global_finetune
    parser.add_argument("--global_epochs", type=int, default=10, help='global train use part of test domain data')   # 10
    parser.add_argument("--global_lr", type=int, default=0.001)
    parser.add_argument("--eval_global_val", action='store_true', default=False, help='compare pre round global val & target domain test')
    parser.add_argument('--If_EarlyStopping', action='store_true', default=False, help='during communication rounds wether needs earlystopping')

    ### choose model
    parser.add_argument("--fl_model_name", type=str, default='LIGHT_5',choices=["only_finetune","fedavg", "fedprox","fedDG_DA","RSC","MOON","LIGHT_1","FedAdapterProto","LIGHT_5"],help="fl model choice")

    parser.add_argument('--lambda_neg', type=float, default=0.2, help='weight for neg loss')
    parser.add_argument('--lambda_orth', type=float, default=0.2, help='weight for orth loss')
    parser.add_argument('--neg_loss_margin', type=float, default=0.1)
    parser.add_argument('--projector_norm', action='store_true', help='enable projector norm in neg loss')  # add in console then do

    clients = ['Task1_W_Zone' + str(i) for i in range(1, 11)]
    parser.add_argument('--clients', default=clients)

    args = parser.parse_args()

    return args

