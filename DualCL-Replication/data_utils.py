import os
import json
import torch
from functools import partial
from torch.utils.data import Dataset, DataLoader
from icecream import ic


class MyDataset(Dataset):

    def __init__(self, raw_data, label_dict, tokenizer, model_name, method):
        label_list = list(label_dict.keys()) if method not in ['ce', 'scl'] else []
        sep_token = ['[SEP]'] if model_name == 'bert' else ['</s>']
        dataset = list()
        for data in raw_data:
            # tokens = data['text'].lower().split(' ')
            tokens = data['text'].split('[/MSG]')[0].replace('[MSG]', '').lower().split(' ') #commit msg
            diff = data['text'].split('[DIFF]')[-1].replace('[/DIFF]', '').lower().split(' ') #commit diff

            label_id = label_dict[data['label']]
            commit_url = data['commit_url']

            dataset.append((label_list + sep_token + tokens, label_list + sep_token + diff, label_id, commit_url))
        self._dataset = dataset

    def __getitem__(self, index):
        return self._dataset[index]

    def __len__(self):
        return len(self._dataset)


def my_collate(batch, tokenizer, method, num_classes, code_tokenizer=None):
    tokens, diff, label_ids, commit_url = map(list, zip(*batch))

    text_ids = tokenizer(tokens,
                         padding=True,
                         truncation=True,
                         max_length=512,
                         is_split_into_words=True,
                         add_special_tokens=True,
                         return_tensors='pt')

    if code_tokenizer:
        text_ids_2 = code_tokenizer(diff,
                         padding=True,
                         truncation=True,
                         max_length=512,
                         is_split_into_words=True,
                         add_special_tokens=True,
                         return_tensors='pt')
    else:                             
        text_ids_2 = tokenizer(diff,
                         padding=True,
                         truncation=True,
                         max_length=512,
                         is_split_into_words=True,
                         add_special_tokens=True,
                         return_tensors='pt')

    # text_ids['input_ids'] = torch.cat((text_ids['input_ids'], text2_ids['input_ids']), dim=1)
    # text_ids['attention_mask'] = torch.cat((text_ids['attention_mask'], text2_ids['attention_mask']), dim=1)
    # text_ids['attention_mask'] = torch.cat((text_ids['attention_mask'], text2_ids['attention_mask']), dim=1)

    if method not in ['ce', 'scl']:
        positions = torch.zeros_like(text_ids['input_ids'])
        positions[:, num_classes:] = torch.arange(0, text_ids['input_ids'].size(1)-num_classes)
        text_ids['position_ids'] = positions

        positions_2 = torch.zeros_like(text_ids_2['input_ids'])
        positions_2[:, num_classes:] = torch.arange(0, text_ids_2['input_ids'].size(1)-num_classes)
        text_ids_2['position_ids'] = positions_2

    return text_ids, text_ids_2, torch.tensor(label_ids), commit_url


def load_data(dataset, data_dir, tokenizer, train_batch_size, test_batch_size, model_name, method, workers, code_tokenizer=None, train_data=None, valid_data=None, test_data=None):
    if train_data and valid_data and test_data:
        train_data = json.load(open(train_data, 'r', encoding='utf-8'))
        valid_data = json.load(open(valid_data, 'r', encoding='utf-8'))
        test_data = json.load(open(test_data, 'r', encoding='utf-8'))
        label_dict = {'positive': 0, 'negative': 1}
        ic(len(train_data), len(valid_data), len(test_data))
    elif dataset == 'sst2':
        train_data = json.load(open(os.path.join(data_dir, 'SST2_Train.json'), 'r', encoding='utf-8'))
        test_data = json.load(open(os.path.join(data_dir, 'SST2_Test.json'), 'r', encoding='utf-8'))
        label_dict = {'positive': 0, 'negative': 1}
    elif dataset == 'trec':
        train_data = json.load(open(os.path.join(data_dir, 'TREC_Train.json'), 'r', encoding='utf-8'))
        test_data = json.load(open(os.path.join(data_dir, 'TREC_Test.json'), 'r', encoding='utf-8'))
        label_dict = {'description': 0, 'entity': 1, 'abbreviation': 2, 'human': 3, 'location': 4, 'numeric': 5}
    elif dataset == 'cr':
        train_data = json.load(open(os.path.join(data_dir, 'CR_Train.json'), 'r', encoding='utf-8'))
        test_data = json.load(open(os.path.join(data_dir, 'CR_Test.json'), 'r', encoding='utf-8'))
        label_dict = {'positive': 0, 'negative': 1}
    elif dataset == 'subj':
        train_data = json.load(open(os.path.join(data_dir, 'SUBJ_Train.json'), 'r', encoding='utf-8'))
        test_data = json.load(open(os.path.join(data_dir, 'SUBJ_Test.json'), 'r', encoding='utf-8'))
        label_dict = {'subjective': 0, 'objective': 1}
    elif dataset == 'pc':
        train_data = json.load(open(os.path.join(data_dir, 'procon_Train.json'), 'r', encoding='utf-8'))
        test_data = json.load(open(os.path.join(data_dir, 'procon_Test.json'), 'r', encoding='utf-8'))
        label_dict = {'positive': 0, 'negative': 1}
    elif dataset == 'Git' or dataset.startswith('Git'):
        train_data = json.load(open(os.path.join(data_dir, f'{dataset}_Train.json'), 'r', encoding='utf-8'))
        ic(len(train_data))
        if test_data:
            test_data = json.load(open(test_data, 'r', encoding='utf-8'))
            ic(len(test_data))
        else:
            test_data = json.load(open(os.path.join(data_dir, f'{dataset}_Valid.json'), 'r', encoding='utf-8'))
        label_dict = {'positive': 0, 'negative': 1}
    elif dataset.startswith('0'):
        train_data = json.load(open(os.path.join(data_dir, f'{dataset}_Train.json'), 'r', encoding='utf-8'))
        ic(len(train_data))
        if test_data:
            test_data = json.load(open(test_data, 'r', encoding='utf-8'))
            ic(len(test_data))
        else:
            test_data = json.load(open(os.path.join(data_dir, f'{dataset}_Valid.json'), 'r', encoding='utf-8'))
        label_dict = {'positive': 0, 'negative': 1}
    elif dataset.startswith('NVD') and dataset != 'NVD':
        train_data = json.load(open(os.path.join(data_dir, f'{dataset}_Train.json'), 'r', encoding='utf-8'))
        ic(len(train_data))
        if test_data:
            test_data = json.load(open(test_data, 'r', encoding='utf-8'))
            ic(len(test_data))
        else:
            test_data = json.load(open(os.path.join(data_dir, f'{dataset}_Valid.json'), 'r', encoding='utf-8'))
        label_dict = {'positive': 0, 'negative': 1}
    elif dataset == 'NVD' or dataset=='Combined' or dataset=='Combined_SimNeg':
        train_data = json.load(open(os.path.join(data_dir, f'{dataset}_Train.json'), 'r', encoding='utf-8'))
        ic(len(train_data))
        if test_data:
            test_data = json.load(open(test_data, 'r', encoding='utf-8'))
            ic(len(test_data))
        else:
            # test_data = json.load(open(os.path.join(data_dir, f'{dataset}_Valid.json'), 'r', encoding='utf-8'))
            if dataset=='Combined':
                test_data = json.load(open(os.path.join(data_dir, f'{dataset}_Valid.json'), 'r', encoding='utf-8'))
            else:
                test_data = json.load(open(os.path.join(data_dir, f'NVD_Valid.json'), 'r', encoding='utf-8'))
        label_dict = {'positive': 0, 'negative': 1}
    elif dataset == 'Additional' or dataset == 'Additional_Pruned' or dataset == 'Additional_Pruned_AL':
        train_data = json.load(open(os.path.join(data_dir, f'{dataset}_Train.json'), 'r', encoding='utf-8'))
        ic(len(train_data))
        if test_data:
            test_data = json.load(open(test_data, 'r', encoding='utf-8'))
            ic(len(test_data))
        else:
            if dataset == 'Additional':
                test_data = json.load(open(os.path.join(data_dir, f'Combined_Valid.json'), 'r', encoding='utf-8'))
            else:
                test_data = json.load(open(os.path.join(data_dir, f'NVD_Valid.json'), 'r', encoding='utf-8'))
        label_dict = {'positive': 0, 'negative': 1}
    # elif dataset.startswith('NVD_Keyword'):
    #     train_data = json.load(open(os.path.join(data_dir, f'{dataset}_Train.json'), 'r', encoding='utf-8'))
    #     ic(len(train_data))
    #     if test_data:
    #         test_data = json.load(open(test_data, 'r', encoding='utf-8'))
    #         ic(len(test_data))
    #     else:
    #         if 'Pruned' in dataset:
    #             test_data = json.load(open(os.path.join(data_dir, f'NVD_Keyword_Pruned_Valid.json'), 'r', encoding='utf-8'))    
    #         else:
    #             test_data = json.load(open(os.path.join(data_dir, f'NVD_Valid.json'), 'r', encoding='utf-8'))
    #     label_dict = {'positive': 0, 'negative': 1}
    else:
        raise ValueError('unknown dataset')

    trainset = MyDataset(train_data, label_dict, tokenizer, model_name, method)
    testset = MyDataset(test_data, label_dict, tokenizer, model_name, method)
    collate_fn = partial(my_collate, tokenizer=tokenizer, method=method, num_classes=len(label_dict), code_tokenizer=code_tokenizer)
    train_dataloader = DataLoader(trainset, train_batch_size, shuffle=True, num_workers=workers, collate_fn=collate_fn, pin_memory=True)
    test_dataloader = DataLoader(testset, test_batch_size, shuffle=False, num_workers=workers, collate_fn=collate_fn, pin_memory=True)
    return train_dataloader, test_dataloader
