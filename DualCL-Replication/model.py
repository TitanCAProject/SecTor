import torch
import torch.nn as nn
from icecream import ic


class Transformer(nn.Module):
    def __init__(self, base_model, num_classes, method, code_model=None):
        super().__init__()
        self.base_model = base_model
        self.num_classes = num_classes
        self.method = method
        self.linear = nn.Linear(base_model.config.hidden_size*2, num_classes)
        self.code_model = code_model
        if self.code_model:
            self.linear = nn.Linear(base_model.config.hidden_size + code_model.config.hidden_size, num_classes)

        self.dropout = nn.Dropout(0.5)
        for param in base_model.parameters():
            param.requires_grad_(True)

    def forward(self, inputs, inputs2):
        raw_outputs = self.base_model(**inputs)

        if self.code_model:
            raw_outputs2 = self.code_model(**inputs2)
        else:
            raw_outputs2 = self.base_model(**inputs2)

        hiddens = raw_outputs.last_hidden_state
        hiddens2 = raw_outputs2.last_hidden_state

        cls_feats = hiddens[:, 0, :]
        cls_feats2 = hiddens2[:, 0, :]

        # ic(torch.equal(cls_feats, cls_feats2))

        # if not torch.equal(cls_feats, cls_feats2):
        # cls_feats = torch.cat((cls_feats, cls_feats2), dim=1)
        cls_feats = cls_feats.add(cls_feats2)
        
        # ic(cls_feats.shape)

        if self.method in ['ce', 'scl']:
            label_feats = None
            predicts = self.linear(self.dropout(cls_feats))
        else:
            label_feats = hiddens[:, 1:self.num_classes+1, :]
            # label_feats2 = hiddens[:, 1:self.num_classes+1, :]

            # ic(torch.equal(label_feats, label_feats2))
            # label_feats = torch.cat((label_feats, label_feats2), dim=1)
            # label_feats = label_feats.add(label_feats2)

            # ic(label_feats.shape, cls_feats.shape)
            predicts = torch.einsum('bd,bcd->bc', cls_feats, label_feats)

        outputs = {
            'predicts': predicts,
            'cls_feats': cls_feats,
            'label_feats': label_feats
        }
        return outputs
