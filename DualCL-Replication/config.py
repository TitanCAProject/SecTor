import os
import sys
import time
import torch
import random
import logging
import argparse
from datetime import datetime


def get_config():
    parser = argparse.ArgumentParser()
    num_classes = {'sst2': 2, 'subj': 2, 'trec': 6, 'pc': 2, 'cr': 2, 'Git':2, 'NVD':2, 'Combined':2, 'Combined_SimNeg':2}
    ''' Base '''
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--dataset', type=str, default='sst2')
    parser.add_argument('--model_name', type=str, default='bert', choices=['bert', 'roberta', 'codebert'])
    parser.add_argument('--code_model_name', type=str, default='codebert', choices=['bert', 'roberta', 'codebert'])
    parser.add_argument('--method', type=str, default='dualcl', choices=['ce', 'scl', 'dualcl'])
    parser.add_argument('--model_path', type=str, default='model/')

    ''' Optimization '''
    parser.add_argument('--train_batch_size', type=int, default=16)
    parser.add_argument('--test_batch_size', type=int, default=64)
    parser.add_argument('--num_epoch', type=int, default=100)
    parser.add_argument('--early_stop', type=int, default=5)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--decay', type=float, default=0.01)
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--temp', type=float, default=0.1)
    ''' Environment '''
    parser.add_argument('--backend', default=False, action='store_true')
    parser.add_argument('--timestamp', type=int, default='{:.0f}{:03}'.format(time.time(), random.randint(0, 999)))
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output_test_file', type=str, default='output/result.txt')

    '''Test'''
    parser.add_argument('--test_data', type=str, default='')
    parser.add_argument('--train_data', type=str, default='')
    parser.add_argument('--valid_data', type=str, default='')
    parser.add_argument('--test_output', type=str, default='')

    args = parser.parse_args()
    args.num_classes = num_classes.get(args.dataset, 2)
    args.device = torch.device(args.device)
    args.log_name = '{}_{}_{}_{}_{}.log'.format(args.dataset, args.model_name, args.model_path.split('/')[-1], args.method, datetime.now().strftime('%Y-%m-%d_%H-%M-%S')[2:])
    if not os.path.exists('logs'):
        os.mkdir('logs')
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.addHandler(logging.FileHandler(os.path.join('logs', args.log_name)))
    return args, logger
