



import time
import numpy as np
import torch
import torch.nn as nn
from utils import sort_list_with_unique_index


def cpu_sk_ir_trainloader(args, main_net, trainloader, tIndex, n_class, current_epoch=0, print_freq=50):
    main_net.train()

    n_ir = len(tIndex)
    P = np.zeros((n_ir, n_class))
    


    use_feature_guided = getattr(args, 'use_feature_guided_ot', True)
    alpha_fusion_base = float(getattr(args, 'alpha_feature_fusion', 0.8))
    if use_feature_guided and not 0.0 <= alpha_fusion_base <= 1.0:
        raise ValueError("alpha_feature_fusion must be a weight in [0, 1]")
    ir_joint_feats = []
    ir_joint_feats_indices = []
    rgb_joint_feats = []
    rgb_labels_all = []

    with torch.no_grad():
        batch = next(iter(trainloader))

        for batch_idx, batch_data in enumerate(trainloader):
            t = time.time()
            

            if isinstance(batch_data, dict):

                input_rgb = batch_data['img1']
                input_ir = batch_data['img2']
                label_rgb = batch_data['target']
                input_ids = batch_data.get('input_ids', None)
                attention_mask = batch_data.get('attention_mask', None)
            else:

                input_rgb, input_ir, label_rgb, _, _, input_ids, attention_mask = batch_data
            
            input_ir = input_ir.cuda()
            input_rgb = input_rgb.cuda()
            

            if input_ids is not None and attention_mask is not None:
                output_ir = main_net(input_ir, input_ir, modal=2, train_set=False, 
                                input_ids=input_ids.cuda(), attention_mask=attention_mask.cuda())
            else:
                output_ir = main_net(input_ir, input_ir, modal=2, train_set=False)
            

            if len(output_ir) == 3:
                _, p, _ = output_ir
                ir_joint_feat = None
            elif len(output_ir) == 5:
                _, p, _, _, _ = output_ir
                ir_joint_feat = None
            elif len(output_ir) >= 5:
                p = output_ir[1]




                if len(output_ir) >= 6:
                    ir_joint_feat = output_ir[5] if output_ir[5] is not None else None
                elif len(output_ir) == 5:
                    ir_joint_feat = output_ir[4] if output_ir[4] is not None else None
                else:
                    ir_joint_feat = None
            else:
                p = output_ir[1]
                ir_joint_feat = None
            
            p_softmax = nn.Softmax(1)(p).cpu().numpy()
            P[batch_idx * args.train_batch_size * args.num_pos:(batch_idx + 1) * args.train_batch_size * args.num_pos, :] = p_softmax
            

            if use_feature_guided and ir_joint_feat is not None:
                ir_joint_feats.append(ir_joint_feat.cpu())

                batch_start_idx = batch_idx * args.train_batch_size * args.num_pos
                batch_size = ir_joint_feat.size(0)
                for i in range(batch_size):
                    ir_joint_feats_indices.append(batch_start_idx + i)
            

            if use_feature_guided:
                if input_ids is not None and attention_mask is not None:
                    output_rgb = main_net(input_rgb, input_rgb, modal=1, train_set=False,
                                    input_ids=input_ids.cuda(), attention_mask=attention_mask.cuda())
                else:
                    output_rgb = main_net(input_rgb, input_rgb, modal=1, train_set=False)
                


                if len(output_rgb) >= 6:
                    rgb_joint_feat = output_rgb[5] if output_rgb[5] is not None else None
                elif len(output_rgb) == 5:
                    rgb_joint_feat = output_rgb[4] if output_rgb[4] is not None else None
                else:
                    rgb_joint_feat = None
                
                if rgb_joint_feat is not None:
                    rgb_joint_feats.append(rgb_joint_feat.cpu())
                    rgb_labels_all.append(label_rgb.cpu())
            

            if (batch_idx + 1) % print_freq == 0:
                print("Extract predictions: [{}/{}]\t"
                      "Time consuming: {:.3f}\t"
                      .format(batch_idx + 1, len(trainloader), time.time() - t))

    # optimizer label using Sinkhorn-Knopp algorithm
    unique_tIndex_first_idx, unique_tIndex_last_idx, unique_tIndex_num, idx_order, unique_tIndex_list = sort_list_with_unique_index(tIndex)
    unique_tIndex_idx = unique_tIndex_last_idx  # last
    P_ = P[unique_tIndex_idx]
    for i, idx in enumerate(idx_order):
        P_[i] = (P[unique_tIndex_list[idx]].mean(axis=0))
    
    n_ir_unique = len(np.unique(tIndex))
    


    use_feature_matrix = False
    valid_p_indices_saved = []
    
    if use_feature_guided and len(ir_joint_feats) > 0 and len(rgb_joint_feats) > 0:
        try:

            ir_joint_feats_tensor = torch.cat(ir_joint_feats, dim=0)
            

            tIndex_feat = np.array([tIndex[idx] for idx in ir_joint_feats_indices])
            

            unique_tIndex_first_idx_feat, unique_tIndex_last_idx_feat, unique_tIndex_num_feat, idx_order_feat, unique_tIndex_list_feat = sort_list_with_unique_index(tIndex_feat)
            

            ir_joint_feats_unique = ir_joint_feats_tensor[unique_tIndex_last_idx_feat]
            n_ir_unique_feat = len(unique_tIndex_last_idx_feat)
            

            ir_joint_feats_for_ot = ir_joint_feats_unique
            

            rgb_joint_feats_tensor = torch.cat(rgb_joint_feats, dim=0)
            rgb_labels_tensor = torch.cat(rgb_labels_all, dim=0)


            ir_feats_norm = torch.nn.functional.normalize(ir_joint_feats_for_ot, p=2, dim=1)
            rgb_feats_norm = torch.nn.functional.normalize(rgb_joint_feats_tensor, p=2, dim=1)


            cost_sample = 1.0 - torch.mm(ir_feats_norm, rgb_feats_norm.t())
            cost_sample = cost_sample.clamp(min=0.0)


            lambda_cost = getattr(args, 'lambda_cost', 1.0)
            affinity_sample = torch.exp(-lambda_cost * cost_sample)


            class_affinity = torch.zeros((ir_feats_norm.size(0), n_class))
            for k in range(n_class):
                mask = (rgb_labels_tensor == k)
                if mask.any():
                    class_affinity[:, k] = affinity_sample[:, mask].mean(dim=1)
                else:

                    class_affinity[:, k] = affinity_sample.mean(dim=1)


            PS_feature = class_affinity.t().numpy()
            



            feat_idx_to_p_idx = {}
            for feat_idx, orig_idx in enumerate(ir_joint_feats_indices):

                p_idx = np.where(unique_tIndex_idx == orig_idx)[0]
                if len(p_idx) > 0:
                    feat_idx_to_p_idx[feat_idx] = p_idx[0]
            

            valid_feat_indices = [unique_tIndex_last_idx_feat[i] for i in range(n_ir_unique_feat)]
            valid_p_indices = []
            for feat_idx in valid_feat_indices:
                orig_idx = ir_joint_feats_indices[feat_idx]
                p_idx = np.where(unique_tIndex_idx == orig_idx)[0]
                if len(p_idx) > 0:
                    valid_p_indices.append(p_idx[0])
            
            dataset_name = getattr(args, 'dataset', '').lower()


            

            if use_feature_guided:
                print("DEBUG: dataset_name={}, current_epoch={}, alpha_fusion_base={}".format(
                    dataset_name, current_epoch, alpha_fusion_base))
            
            if dataset_name in ('regdb', 'sysu', 'llcm'):
                default_warmup_start = 30
                warmup_start = getattr(args, 'alpha_feature_warmup_start', default_warmup_start)
                warmup_epochs = max(1, getattr(args, 'alpha_feature_warmup_epochs', 20))
                
                if current_epoch < warmup_start:
                    alpha_fusion = 0.0
                    warm_progress = 0.0
                else:
                    warm_progress = (current_epoch - warmup_start) / warmup_epochs
                    warm_progress = max(0.0, min(1.0, warm_progress))
                    alpha_fusion = alpha_fusion_base * warm_progress
                

                if use_feature_guided:
                    print("DEBUG: warmup_start={}, warmup_epochs={}, warm_progress={:.3f}, alpha_fusion={:.3f}".format(
                        warmup_start, warmup_epochs, warm_progress, alpha_fusion))
            else:
                alpha_fusion = alpha_fusion_base

            if len(valid_p_indices) == n_ir_unique_feat:
                P_feat = P_[valid_p_indices]
                PS_prob = (P_feat.T) ** args.lambda_sk
                
                PS = alpha_fusion * PS_feature + (1.0 - alpha_fusion) * PS_prob

                valid_p_indices_saved = valid_p_indices
            else:

                PS = PS_feature
                valid_p_indices_saved = valid_p_indices if len(valid_p_indices) > 0 else []
                print("Warning: Feature indices mapping incomplete, using feature matrix only.")
            
            use_feature_matrix = True
            print("Using feature-guided cost matrix for OT (fusion ratio: {:.2f}, samples: {})".format(alpha_fusion, n_ir_unique_feat))
            
        except Exception as e:
            print("Warning: Failed to construct feature-guided cost matrix: {}. Falling back to probability matrix.".format(e))
            PS = (P_.T) ** args.lambda_sk
            use_feature_matrix = False
    else:

        PS = (P_.T) ** args.lambda_sk
        if use_feature_guided:
            print("Feature-guided OT disabled or features unavailable. Using probability matrix.")



    if use_feature_matrix:
        n_samples_for_ot = PS.shape[1]
    else:
        n_samples_for_ot = n_ir_unique
    
    alpha = np.ones((n_class, 1)) / n_class  # initial value for alpha
    beta = np.ones((n_samples_for_ot, 1)) / n_samples_for_ot  # initial value for beta

    inv_K = 1. / n_class
    inv_N = 1. / n_samples_for_ot

    err = 1e6
    step = 0
    tt = time.time()
    while err > 1e-1:
        alpha = inv_K / (PS @ beta)  # (KxN) @ (N,1) = K x 1
        beta_new = inv_N / (alpha.T @ PS).T  # ((1,K) @ (KxN)).t() = N x 1
        if step % 10 == 0:
            err = np.nansum(np.abs(beta / beta_new - 1))
        beta = beta_new
        step += 1
    print("Sinkhorn-Knopp   Error: {:.3f}   Total step: {}   Total time: {:.3f}".format(err, step, time.time() - tt))
    PS *= np.squeeze(beta)
    PS = PS.T
    PS *= np.squeeze(alpha)
    PS = PS.T
    argmaxes = np.nanargmax(PS, 0)
    ir_pseudo_label_op_feat = torch.LongTensor(argmaxes)
    

    if use_feature_matrix and len(valid_p_indices_saved) > 0:



        ir_pseudo_label_op = torch.zeros(n_ir_unique, dtype=torch.long) - 1
        

        if len(valid_p_indices_saved) == len(ir_pseudo_label_op_feat):
            for i, p_idx in enumerate(valid_p_indices_saved):
                ir_pseudo_label_op[p_idx] = ir_pseudo_label_op_feat[i]
        

        for i in range(n_ir_unique):
            if ir_pseudo_label_op[i] == -1:

                ir_pseudo_label_op[i] = np.nanargmax(P_[i])
    else:
        ir_pseudo_label_op = ir_pseudo_label_op_feat

    # the max prediction of softmax
    argmaxes_ = np.nanargmax(P_, 1)
    ir_pseudo_label_mp = torch.LongTensor(argmaxes_)

    return ir_pseudo_label_op, ir_pseudo_label_mp, tIndex[unique_tIndex_idx]
