import torch
from tqdm import tqdm
from model import Transformer
from config import get_config
from loss_func import CELoss, SupConLoss, DualLoss
from data_utils import load_data
from transformers import logging, AutoTokenizer, AutoModel
from icecream import ic
import wandb
from sklearn import metrics

wandb.init(project='Dual Contrastive Learning - Vulnerability Detection')

class Instructor:

    def __init__(self, args, logger):
        self.args = args
        self.logger = logger
        self.logger.info('> creating model {}'.format(args.model_name))
        if args.model_name == 'bert':
            self.tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
            base_model = AutoModel.from_pretrained('bert-base-uncased')
        elif args.model_name == 'roberta':
            self.tokenizer = AutoTokenizer.from_pretrained('roberta-base', add_prefix_space=True)
            base_model = AutoModel.from_pretrained('roberta-base')
        elif args.model_name == 'codebert':
            self.tokenizer = AutoTokenizer.from_pretrained('microsoft/codebert-base', add_prefix_space=True)
            base_model = AutoModel.from_pretrained("microsoft/codebert-base")
        else:
            raise ValueError('unknown model')

        if args.code_model_name == 'codebert':
            self.code_tokenizer = AutoTokenizer.from_pretrained('microsoft/codebert-base', add_prefix_space=True)
            code_model = AutoModel.from_pretrained("microsoft/codebert-base")
        else:
            code_model = base_model

        self.model = Transformer(base_model, args.num_classes, args.method, code_model=code_model)

        self.model.to(args.device)
        if args.device.type == 'cuda':
            self.logger.info('> cuda memory allocated: {}'.format(torch.cuda.memory_allocated(args.device.index)))
        self._print_args()

    def _print_args(self):
        self.logger.info('> training arguments:')
        for arg in vars(self.args):
            self.logger.info(f">>> {arg}: {getattr(self.args, arg)}")

    def _train(self, dataloader, criterion, optimizer):
        train_loss, n_correct, n_train, prediction_pos = 0, 0, 0, 0
        true_pos, true_neg, false_pos, false_neg = 0, 0, 0, 0

        predictions = []
        gold_labels = []

        self.model.train()
        for inputs, inputs2, targets, commit_urls in tqdm(dataloader, disable=self.args.backend, ascii=' >='):
            inputs = {k: v.to(self.args.device) for k, v in inputs.items()}
            inputs2 = {k: v.to(self.args.device) for k, v in inputs2.items()}
            targets = targets.to(self.args.device)
            outputs = self.model(inputs, inputs2)
            loss = criterion(outputs, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * targets.size(0)
            n_correct += (torch.argmax(outputs['predicts'], -1) == targets).sum().item()
            n_train += targets.size(0)

            # ic(outputs, targets)
            for idx in range(len(targets)):
                predictions.append(torch.argmax(outputs['predicts'][idx], -1).item())
                gold_labels.append(targets[idx].item())

                if targets[idx] == 0:
                    if torch.argmax(outputs['predicts'][idx], -1) == 0:
                        true_pos += 1
                    else:
                        false_neg += 1
                elif targets[idx] == 1:
                    if torch.argmax(outputs['predicts'][idx], -1) == 1:
                        true_neg += 1
                    else:
                        false_pos += 1

            prediction_pos += (torch.argmax(outputs['predicts'], -1) == 0).sum().item()

        auc = metrics.roc_auc_score(gold_labels, predictions)
        precision = 0
        if true_pos+false_pos > 0:
            precision = true_pos/(true_pos+false_pos)
        
        recall = 0
        if true_pos+false_neg > 0:
            recall = true_pos/(true_pos+false_neg)

        f1 = 0
        if precision+recall > 0:
            f1 = 2*precision*recall / (precision + recall)

        # if prediction_pos == 0:
            # return train_loss / n_test, n_correct / n_test, 0, auc
        return train_loss / n_train, n_correct / n_train, precision, recall, f1, auc

    def _test(self, dataloader, criterion):
        test_loss, n_correct, n_test, prediction_pos = 0, 0, 0, 0
        true_pos, false_pos, true_neg, false_neg = 0, 0, 0, 0

        predictions = []
        gold_labels = []
        self.model.eval()
        with torch.no_grad():
            for inputs, inputs2, targets, commit_urls in tqdm(dataloader, disable=self.args.backend, ascii=' >='):
                inputs = {k: v.to(self.args.device) for k, v in inputs.items()}
                inputs2 = {k: v.to(self.args.device) for k, v in inputs2.items()}
                targets = targets.to(self.args.device)
                outputs = self.model(inputs, inputs2)
                loss = criterion(outputs, targets)
                test_loss += loss.item() * targets.size(0)
                n_correct += (torch.argmax(outputs['predicts'], -1) == targets).sum().item()
                n_test += targets.size(0)

                for idx in range(len(targets)):
                    predictions.append(torch.argmax(outputs['predicts'][idx], -1).item())
                    gold_labels.append(targets[idx].item())

                    if targets[idx] == 0:
                        if torch.argmax(outputs['predicts'][idx], -1) == 0:
                            true_pos += 1
                        else:
                            false_neg += 1
                    elif targets[idx] == 1:
                        if torch.argmax(outputs['predicts'][idx], -1) == 1:
                            true_neg += 1
                        else:
                            false_pos += 1
                prediction_pos += (torch.argmax(outputs['predicts'], -1) == 0).sum().item()

        auc = metrics.roc_auc_score(gold_labels, predictions)
        precision = 0
        if true_pos + false_pos > 0:
            precision = true_pos/(true_pos+false_pos)
        
        recall = 0
        if true_pos+false_neg > 0:
            recall = true_pos/(true_pos+false_neg)

        f1 = 0
        if precision + recall > 0:
            f1 = 2*precision*recall/(precision + recall)

        return test_loss / n_test, n_correct / n_test, precision, recall, f1, auc

    def run(self):
        train_dataloader, test_dataloader = load_data(dataset=self.args.dataset,
                                                      data_dir=self.args.data_dir,
                                                      tokenizer=self.tokenizer,
                                                      train_batch_size=self.args.train_batch_size,
                                                      test_batch_size=self.args.test_batch_size,
                                                      model_name=self.args.model_name,
                                                      method=self.args.method,
                                                      workers=0,
                                                      test_data=self.args.test_data,
                                                      train_data = self.args.train_data,
                                                      valid_data = self.args.valid_data)
        _params = filter(lambda p: p.requires_grad, self.model.parameters())
        if self.args.method == 'ce':
            criterion = CELoss()
        elif self.args.method == 'scl':
            criterion = SupConLoss(self.args.alpha, self.args.temp)
        elif self.args.method == 'dualcl':
            criterion = DualLoss(self.args.alpha, self.args.temp)
        else:
            raise ValueError('unknown method')
        optimizer = torch.optim.AdamW(_params, lr=self.args.lr, weight_decay=self.args.decay)
        best_loss, best_acc, best_prec, best_recall, best_f1 = 0, 0, 0, 0, 0
        early_stop = 0
        
        for epoch in range(self.args.num_epoch):
            train_loss, train_acc, train_prec, train_recall, train_f1, train_auc = self._train(train_dataloader, criterion, optimizer)
            test_loss, test_acc, test_prec, test_recall, test_f1, test_auc = self._test(test_dataloader, criterion)
            # if test_acc > best_acc or (test_acc == best_acc and test_loss < best_loss):
            # if test_prec > best_prec or (test_prec == best_prec and test_loss < best_loss):
            if test_f1 > best_f1 or (test_f1 == best_f1 and test_loss < best_loss):
                best_acc, best_loss, best_prec, best_recall, best_f1, best_auc = test_acc, test_loss, test_prec, test_recall, test_f1, test_auc
                torch.save(self.model.state_dict(), self.args.model_path)
                early_stop = 0
            else:
                early_stop += 1
            
            if early_stop >= self.args.early_stop and epoch > 10: #minimum training epoch: 10
                break

            self.logger.info('{}/{} - {:.2f}%'.format(epoch+1, self.args.num_epoch, 100*(epoch+1)/self.args.num_epoch))
            self.logger.info('[train] loss: {:.4f}, acc: {:.2f}, prec: {:.2f}, recall: {:.2f}, f1: {:.2f}, auc: {:.2f}'.format(train_loss, train_acc*100, train_prec*100, train_recall*100, train_f1*100, train_auc))
            self.logger.info('[test] loss: {:.4f}, acc: {:.2f}, prec: {:.2f}, recall: {:.2f}, f1: {:.2f}, auc: {:.2f}'.format(test_loss, test_acc*100, test_prec*100, test_recall*100, test_f1*100, test_auc))
            wandb.log({'epoch': epoch, 'train_loss': train_loss, 'train_acc': train_acc*100, 'train_prec': train_prec*100, 'train_recall': train_recall*100, 'train_f1': train_f1*100, 
                        'test_loss': test_loss, 'test_acc': test_acc*100, 'test_prec': test_prec*100, 'test_recall': test_recall*100, 'test_f1': test_f1*100, 'test_auc': test_auc*100})

        self.logger.info('best loss: {:.4f}, best acc: {:.2f}, best prec: {:.2f}, best recall: {:.2f}, best f1: {:.2f}, best auc: {:.2f}'.format(best_loss, best_acc*100, best_prec*100, best_recall*100, best_f1*100, best_auc))
        self.logger.info('log saved: {}'.format(self.args.log_name))


if __name__ == '__main__':
    logging.set_verbosity_error()
    args, logger = get_config()
    ins = Instructor(args, logger)
    ins.run()
