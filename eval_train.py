#!/usr/bin/env python
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import numpy as np
from sklearn.mixture import GaussianMixture

criterion_CE = nn.CrossEntropyLoss(reduction='none')

# 可以试试
def eval_train(net, dataloader, trainset):

    losses_I = -1. * torch.ones(len(trainset.train_thermal_label)) # 11909

    net.train()
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            input2 = batch['img2'].cuda()
            label1 = batch['target'].cuda()
            input_ids = batch.get('input_ids')
            attention_mask = batch.get('attention_mask')

            if input_ids is not None:
                output = net(input2, input2, modal=2, train_set=True, 
                           input_ids=input_ids.cuda(), attention_mask=attention_mask.cuda())
            else:
                output = net(input2, input2, modal=2, train_set=True)
            

            if len(output) == 3:

                _, out0, _ = output
            elif len(output) == 6:

                _, out0, _, _, _, _ = output
            elif len(output) == 9:

                _, out0, _, _, _, _, _, _, _ = output
            elif len(output) == 12:

                _, out0, _, _, _, _, _, _, _, _, _, _ = output
            else:

                out0 = output[1]
            
            loss = criterion_CE(out0, label1)

            for n2 in range(input2.size(0)):
                losses_I[batch['index'][n2]] = loss[n2]

    losses_I_slt = (losses_I - losses_I.min()) / (losses_I.max() - losses_I.min())

    input_loss_I = losses_I_slt.reshape(-1, 1)

    # fit a two-component GMM to the loss

    gmm_I = GaussianMixture(n_components=2, max_iter=100, tol=1e-2, reg_covar=5e-4)
    gmm_I.fit(input_loss_I)
    prob_I = gmm_I.predict_proba(input_loss_I)
    prob_I = prob_I[:, gmm_I.means_.argmin()]

    return prob_I