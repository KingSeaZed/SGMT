import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable
from eval_metrics import eval_sysu, eval_regdb, eval_llcm
from utils import AverageMeter
from loss import DCLoss, OriTripletLoss
from utils_new import compute_kl_loss, compute_kl_loss_colors

def fliplr(img):
    '''flip horizontal'''
    inv_idx = torch.arange(img.size(3)-1,-1,-1).long()  # N x C x H x W
    img_flip = img.index_select(3,inv_idx)
    return img_flip

def extract_features(loader, model, test_mode, args, mode_idx, device):
    """
    通用特征提取函数，支持普通特征、joint特征、text特征。
    返回：
        feat1, feat2, feat_joint, feat_txt
    """
    n = len(loader.dataset)
    pool_dim = args.pool_dim
    feat1 = np.zeros((n, pool_dim * 4))
    feat2 = np.zeros((n, pool_dim * 4))
    feat_joint = np.zeros((n, pool_dim * 2))
    feat_txt = np.zeros((n, pool_dim))
    ptr = 0
    with torch.no_grad():
        for batch_idx, batch_data in enumerate(loader):
            if isinstance(batch_data, dict):
                batch_num = batch_data['img'].size(0)
                input1 = Variable(batch_data['img'].to(device))
                input2 = Variable(fliplr(batch_data['img']).to(device))
                input_ids = batch_data.get('input_ids', None)
                attention_mask = batch_data.get('attention_mask', None)
                if input_ids is not None:
                    input_ids = input_ids.to(device)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(device)
            else:
                batch_num = batch_data[0].size(0)
                input1 = Variable(batch_data[0].to(device))
                input2 = Variable(fliplr(batch_data[0]).to(device))
                input_ids = batch_data[2] if len(batch_data) > 2 else None
                attention_mask = batch_data[3] if len(batch_data) > 3 else None
                if input_ids is not None:
                    input_ids = input_ids.to(device)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(device)
            

            if getattr(model, 'text_mode', None) in ('v1', 'v2'):
                feat_pool1, feat_fc1, txt_feat1, v2t_feat1, joint_feat1 = model(input1, input1, modal=test_mode[mode_idx], input_ids=input_ids, attention_mask=attention_mask)
                feat_pool2, feat_fc2, txt_feat2, v2t_feat2, joint_feat2 = model(input2, input2, modal=test_mode[mode_idx], input_ids=input_ids, attention_mask=attention_mask)
            else:
                feat_pool1, feat_fc1 = model(input1, input1, modal=test_mode[mode_idx])
                feat_pool2, feat_fc2 = model(input2, input2, modal=test_mode[mode_idx])
                txt_feat1 = txt_feat2 = v2t_feat1 = v2t_feat2 = joint_feat1 = joint_feat2 = None
            
            feat = feat_pool1 + feat_pool2
            feat_att = feat_fc1 + feat_fc2
            feat1[ptr:ptr + batch_num, :] = feat.detach().cpu().numpy()
            feat2[ptr:ptr + batch_num, :] = feat_att.detach().cpu().numpy()
            

            if joint_feat1 is not None and joint_feat2 is not None:
                feat_joint[ptr:ptr + batch_num, :] = (joint_feat1 + joint_feat2).detach().cpu().numpy()
            else:
                feat_joint[ptr:ptr + batch_num, :] = 0
            

            txt1 = txt_feat1 if txt_feat1 is not None else v2t_feat1
            txt2 = txt_feat2 if txt_feat2 is not None else v2t_feat2
            if txt1 is not None and txt2 is not None:
                feat_txt[ptr:ptr + batch_num, :] = (txt1 + txt2).detach().cpu().numpy()
            else:
                feat_txt[ptr:ptr + batch_num, :] = 0
            
            ptr = ptr + batch_num
    return feat1, feat2, feat_joint, feat_txt

criterion_CE = nn.CrossEntropyLoss(reduction='none')
criterion_dcl = DCLoss(num=2)

def trainer(args, epoch, device, probI, ir_p_index, main_net, adjust_learning_rate, optimizer, trainloader, criterion,
            train_mode, writer=None, print_freq=50):
    current_lr = adjust_learning_rate(args, optimizer, epoch)

    total_loss = AverageMeter()
    id_loss_rgb = AverageMeter()
    id_loss_ir = AverageMeter()
    tri_loss_rgb = AverageMeter()
    tri_loss_ir = AverageMeter()
    dis_loss = AverageMeter()
    pa_loss = AverageMeter()
    batch_time = AverageMeter()
    kl_loss = AverageMeter()
    joint_loss = AverageMeter()

    correct_tri_rgb = 0
    correct_tri_ir = 0
    pre_rgb = 0  # it is meaningful only in the case of semi supervised setting
    pre_ir = 0  # 仅在半监督设置的情况下才有意义
    pre_rgb_ir = 0  # it is meaningful only in the case of semi supervised setting, whether labels of selected samples per batch are equal
    num_rgb = 0
    num_ir = 0

    main_net.train()  # switch to train mode
    end = time.time()

    ir_p_index = torch.tensor(ir_p_index).cuda()
    probI = torch.tensor(probI).cuda()
    criterion_dcl.to(device)

    
    loader_batch = args.train_batch_size * args.num_pos
    criterion_tri= OriTripletLoss(batch_size=loader_batch, margin=args.margin)
    criterion_tri.to(device)

    batch_size = args.train_batch_size * args.num_pos  # 32


    bridge_loss = AverageMeter()
    idm_loss = AverageMeter()
    

    lambda_bridge = getattr(args, 'lambda_bridge', 0.5)
    lambda_idm = getattr(args, 'lambda_idm', 0.3)


    warmup_epochs_colors = getattr(args, 'kl_colors_warmup', 10)
    target_lambda_colors = getattr(args, 'lambda_kl_colors', 5.0)
    schedule_colors = min(1.0, epoch / float(warmup_epochs_colors))
    lambda_kl_colors = target_lambda_colors * schedule_colors

    for batch_id, batch_data in enumerate(trainloader):

        
        if isinstance(batch_data, dict):

            input_rgb = batch_data['img1'].cuda()
            input_ir = batch_data['img2'].cuda()
            label_rgb = batch_data['target'].cuda()
            label_ir = label_rgb
            text = batch_data.get('text', '')
            input_ids = batch_data.get('input_ids', None)
            attention_mask = batch_data.get('attention_mask', None)
        else:

            input_rgb = batch_data[0].cuda()
            input_ir = batch_data[1].cuda()
            label_rgb = batch_data[2].cuda()
            label_ir = label_rgb
            tIndex = batch_data[3] if len(batch_data) > 3 else None
            input_ids = batch_data[4] if len(batch_data) > 4 else None
            attention_mask = batch_data[5] if len(batch_data) > 5 else None
            text = ''
        
        if input_ids is not None and attention_mask is not None:
            
            input_ids = input_ids.cuda()
            attention_mask = attention_mask.cuda()

        probI = probI.cuda()

        

        if input_ids is not None and attention_mask is not None:

            feats, output_clss, output_dis, attention_lam, feat1, feat2, feat3, out1, out2, out3, txt_feat, v2t_feat, joint_feat, joint_logit = main_net(
                input_rgb, input_ir, modal=0, train_set=True,
                input_ids=input_ids, attention_mask=attention_mask
            )
        else:

            feats, output_clss, output_dis, attention_lam, feat1, feat2, feat3, out1, out2, out3 = main_net(input_rgb, input_ir, modal=0, train_set=True)
            txt_feat = v2t_feat = joint_feat = joint_logit = None


        f1, f2, f3 = torch.chunk(feats, 3, 0)
        outp1, outp2, outp3 = torch.chunk(output_clss, 3, 0)

        feat = torch.cat((f1, f2), 0)
        output_cls = torch.cat((outp1, outp2), 0)

        # rgb
        loss_id_rgb_p = (criterion[0](out1[:input_rgb.size(0)], label_rgb) +
                         criterion[0](out2[:input_rgb.size(0)], label_rgb) +
                         criterion[0](out3[:input_rgb.size(0)], label_rgb)) / 3
        loss_tri_rgb_p = (criterion[1](feat1[:input_rgb.size(0)], label_rgb)[0] +
                          criterion[1](feat2[:input_rgb.size(0)], label_rgb)[0] +
                          criterion[1](feat3[:input_rgb.size(0)], label_rgb)[0]) / 3
        loss_id_rgb = criterion[0](output_cls[:input_rgb.size(0)], label_rgb)
        loss_tri_rgb, correct_tri_batch_rgb = criterion[1](feat[:input_rgb.size(0)], label_rgb)

        loss_id_ir_p1 = (criterion_CE(out1[input_rgb.size(0):], label_rgb) +
                         criterion_CE(out2[input_rgb.size(0):], label_rgb) +
                         criterion_CE(out3[input_rgb.size(0):], label_rgb)) / 3


        loss_id_ir1 = criterion_CE(output_cls[input_rgb.size(0):input_rgb.size(0)+input_ir.size(0)], label_rgb)
        loss_id_ir_p = 0
        loss_id_ir = 0

        for i in range(batch_size):
            loss_id_ir += loss_id_ir1[i] * probI[ir_p_index[batch_id * batch_size + i]]
            loss_id_ir_p += loss_id_ir_p1[i] * probI[ir_p_index[batch_id * batch_size + i]]

        loss_id_ir_p = loss_id_ir_p / batch_size
        loss_id_ir = loss_id_ir / batch_size

        loss_tri_ir, correct_tri_batch_ir = criterion[1](feat[input_rgb.size(0):input_rgb.size(0)+input_ir.size(0)], label_rgb)
        loss_tri_ir_p = (criterion[1](feat1[input_rgb.size(0):], label_rgb)[0] +
                         criterion[1](feat2[input_rgb.size(0):], label_rgb)[0] +
                         criterion[1](feat3[input_rgb.size(0):], label_rgb)[0]) / 3

        dis_label = torch.cat((
            torch.ones(input_rgb.size(0), device=output_dis.device, dtype=output_dis.dtype),
            torch.zeros(input_ir.size(0), device=output_dis.device, dtype=output_dis.dtype)
        ), dim=0)
        loss_dis = criterion[2](output_dis.squeeze(1), dis_label)

        loss_pa, sim_rgbtoir, sim_irtorgb = criterion[3](output_cls[:input_rgb.size(0)], output_cls[input_rgb.size(0):])

        

        label2 = torch.cat((label_rgb, label_rgb), 0)
        if args.text_mode in ('v2',) and input_ids is not None and attention_mask is not None and joint_logit is not None:
            loss_joint = (
                criterion[0](joint_logit, label2) +
                criterion_tri(joint_feat, label2)
            ) * args.lambda_4 / 2
        else:
            loss_joint = torch.zeros([]).cuda()


        if args.text_mode in ('v1', 'v2') and input_ids is not None and attention_mask is not None and txt_feat is not None and v2t_feat is not None:
            if args.dataset == 'sysu':
                loss_kl = (
                    compute_kl_loss(v2t_feat, txt_feat, label_rgb) + \
                    compute_kl_loss(v2t_feat, v2t_feat, label_rgb) + \
                    compute_kl_loss(txt_feat, txt_feat, label_rgb, text=text, lambda_iou=1.)
                ) * getattr(args, 'lambda_3', 1.0) / 3

                loss_kl_colors = (
                    compute_kl_loss_colors(v2t_feat, txt_feat, label_rgb, text=text, lambda_color=1.) + \
                    compute_kl_loss_colors(v2t_feat, v2t_feat, label_rgb, text=text, lambda_color=1.) + \
                    compute_kl_loss_colors(txt_feat, txt_feat, label_rgb, text=text, lambda_color=1.)
                ) * getattr(args, 'lambda_3', 1.0) / 3
            elif args.dataset == 'regdb' or args.dataset == 'llcm':
                loss_kl = (
                    compute_kl_loss(v2t_feat, txt_feat, label_rgb, text=text, lambda_iou=1.) + \
                    compute_kl_loss(v2t_feat, v2t_feat, label_rgb, text=text, lambda_iou=1.) + \
                    compute_kl_loss(txt_feat, txt_feat, label_rgb, text=text, lambda_iou=1.)
                ) * getattr(args, 'lambda_3', 1.0) / 3
                loss_kl_colors = (
                    compute_kl_loss_colors(v2t_feat, txt_feat, label_rgb, text=text, lambda_color=1.) + \
                    compute_kl_loss_colors(v2t_feat, v2t_feat, label_rgb, text=text, lambda_color=1.) + \
                    compute_kl_loss_colors(txt_feat, txt_feat, label_rgb, text=text, lambda_color=1.)
                ) * getattr(args, 'lambda_3', 1.0) / 3
        else:
            loss_kl = torch.zeros([]).cuda()
            loss_kl_colors = torch.zeros([]).cuda()


        loss_idmmd = torch.tensor(0.0).cuda()
        loss_brige_prob = torch.tensor(0.0).cuda()
        
        if attention_lam is not None:

            loss_idmmd = criterion[4](feat[:input_rgb.size(0)], feat[input_rgb.size(0):], label_rgb)
            


            labels = torch.cat((label_rgb, label_rgb), 0)
            loss_ce, loss_brige_prob = criterion[5](output_clss, labels, attention_lam[:, 0].detach())


        joint_rate = 10
        if args.dataset == "sysu":
            if epoch < 2:
                loss = loss_id_rgb + loss_tri_rgb + 0.1 * (loss_id_ir + loss_tri_ir) \
                        + loss_id_rgb_p + 0.4 * loss_tri_rgb_p + 0.4 * (loss_id_ir_p + loss_tri_ir_p) \
                        + loss_dis + loss_pa + joint_rate * loss_joint + joint_rate * loss_kl + lambda_kl_colors * loss_kl_colors
            else:
                loss = loss_id_rgb + loss_tri_rgb + 0.1 * (loss_id_ir + loss_tri_ir) \
                        + loss_id_rgb_p + 0.4 * loss_tri_rgb_p + 0.4 * (loss_id_ir_p + loss_tri_ir_p) \
                        + loss_dis + loss_pa + joint_rate * loss_joint + joint_rate * loss_kl + lambda_kl_colors * loss_kl_colors +  0.1 * loss_idmmd + 0.1 * loss_brige_prob


        joint_rate_llcm = 0.1
        if args.dataset == "llcm":
            if epoch < 2:
                loss = loss_id_rgb + loss_tri_rgb + 0.1 * (loss_id_ir + loss_tri_ir) \
                        + loss_id_rgb_p + 0.4 * loss_tri_rgb_p + 0.4 * (loss_id_ir_p + loss_tri_ir_p) \
                        + loss_dis + loss_pa + joint_rate_llcm * loss_joint + joint_rate_llcm * joint_rate_llcm + lambda_kl_colors * loss_kl_colors
            else:
                loss = loss_id_rgb + loss_tri_rgb + 0.1 * (loss_id_ir + loss_tri_ir) \
                        + loss_id_rgb_p + 0.4 * loss_tri_rgb_p + 0.4 * (loss_id_ir_p + loss_tri_ir_p) \
                        + loss_dis + loss_pa + joint_rate_llcm * loss_joint + joint_rate_llcm * joint_rate_llcm + lambda_kl_colors * loss_kl_colors +  0.1 * loss_idmmd + 0.1 * loss_brige_prob


        if args.dataset == "regdb":
            loss = loss_id_rgb + loss_tri_rgb + 0.1 * (loss_id_ir + loss_tri_ir) \
                    + 0.1 * (loss_id_rgb_p + loss_tri_rgb_p) + 0.2 * (loss_id_ir_p + loss_tri_ir_p) \
                    + loss_dis + loss_pa + 0.3 * loss_joint + 0.3 * loss_kl + lambda_kl_colors * loss_kl_colors + 5 * loss_idmmd + loss_brige_prob

        kl_loss.update(loss_kl.item(), input_rgb.size(0) + input_ir.size(0))

        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        correct_tri_rgb += correct_tri_batch_rgb
        correct_tri_ir += correct_tri_batch_ir
        _, pre_label = output_cls.max(1)
        pre_batch_rgb = (pre_label[:input_rgb.size(0)].eq(label_rgb).sum().item())
        pre_batch_ir = (pre_label[input_rgb.size(0):].eq(label_ir).sum().item())
        pre_batch_rgb_ir = (label_rgb.eq(label_ir).sum().item())
        pre_rgb += pre_batch_rgb
        pre_ir += pre_batch_ir
        pre_rgb_ir += pre_batch_rgb_ir
        num_rgb += input_rgb.size(0)
        num_ir += input_ir.size(0)
        assert num_rgb == num_ir

        total_loss.update(loss.item(), input_rgb.size(0) + input_ir.size(0))
        id_loss_rgb.update(loss_id_rgb.item(), input_rgb.size(0))
        id_loss_ir.update(loss_id_ir, input_ir.size(0))
        tri_loss_rgb.update(loss_tri_rgb, input_rgb.size(0))
        tri_loss_ir.update(loss_tri_ir, input_ir.size(0))
        dis_loss.update(loss_dis, input_rgb.size(0) + input_ir.size(0))
        pa_loss.update(loss_pa.item(), input_rgb.size(0) + input_ir.size(0))
        joint_loss.update(loss_joint.item(), input_rgb.size(0) + input_ir.size(0))


        bridge_loss.update(loss_brige_prob.item(), input_rgb.size(0) + input_ir.size(0))
        idm_loss.update(loss_idmmd.item(), input_rgb.size(0) + input_ir.size(0))


        if 'kl_loss_colors' not in locals():
            kl_loss_colors = AverageMeter()
        kl_loss_colors.update(loss_kl_colors.item(), input_rgb.size(0) + input_ir.size(0))



        
        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if batch_id % print_freq == 0:
            print("Epoch: [{}][{}/{}] "
                  "Time: {batch_time.val:.3f} ({batch_time.avg:.3f}) "
                  "Lr: {:.6f} "
                  "Coeff: {:.3f} "
                  "Total_Loss: {total_loss.val:.4f}({total_loss.avg:.4f}) "
                  "ID_Loss_RGB: {id_loss_rgb.val:.4f}({id_loss_rgb.avg:.4f}) "
                  "ID_Loss_IR: {id_loss_ir.val:.4f}({id_loss_ir.avg:.4f}) "
                  "Tri_Loss_RGB: {tri_loss_rgb.val:.4f}({tri_loss_rgb.avg:.3f}) "
                  "Tri_Loss_IR: {tri_loss_ir.val:.4f}({tri_loss_ir.avg:.4f}) "
                  "Dis_Loss: {dis_loss.val:.4f}({dis_loss.avg:.4f}) "
                  "Pa_Loss: {pa_loss.val:.4f}({pa_loss.avg:.4f}) "
                  "Kl_loss: {kl_loss.val:.4f}({kl_loss.avg:.4f}) "
                  "Kl_color_loss: {kl_loss_colors.val:.4f}({kl_loss_colors.avg:.4f}) "
                  "joint_loss: {joint_loss.val:.4f}({joint_loss.avg:.4f}) "
                  "Bridge_loss: {bridge_loss.val:.4f}({bridge_loss.avg:.4f}) "
                  "IDM_loss: {idm_loss.val:.4f}({idm_loss.avg:.4f}) "
                  "Tri_RGB_Acc: {:.2f}% "
                  "Tri_IR_Acc: {:.2f}% "
                  "Pre_RGB_Acc: {:.2f}% "
                  "Pre_IR_Acc: {:.2f}% "
                  "Pre_RGB_IR_Acc: {:.2f}% ".format(epoch, batch_id, len(trainloader), current_lr, main_net.adnet.coeff,
                                                    100. * correct_tri_rgb / num_rgb,
                                                    100. * correct_tri_ir / num_ir,
                                                    100. * pre_rgb / num_rgb,
                                                    100. * pre_ir / num_ir,
                                                    100. * pre_rgb_ir / num_rgb,
                                                    batch_time=batch_time,
                                                    total_loss=total_loss,
                                                    id_loss_rgb=id_loss_rgb,
                                                    id_loss_ir=id_loss_ir,
                                                    tri_loss_rgb=tri_loss_rgb,
                                                    tri_loss_ir=tri_loss_ir,
                                                    dis_loss=dis_loss,
                                                    pa_loss=pa_loss,
                                                    kl_loss=kl_loss,
                                                    kl_loss_colors=kl_loss_colors,
                                                    joint_loss=joint_loss,
                                                    bridge_loss=bridge_loss,
                                                    idm_loss=idm_loss))
 
    if writer is not None:
        writer.add_scalar("Lr", current_lr, epoch)
        writer.add_scalar("Coeff", main_net.adnet.coeff, epoch)
        writer.add_scalar("Total_Loss", total_loss.avg, epoch)
        writer.add_scalar("ID_Loss_RGB", id_loss_rgb.avg, epoch)
        writer.add_scalar("ID_Loss_IR", id_loss_ir.avg, epoch)
        writer.add_scalar("Tri_Loss_RGB", tri_loss_rgb.avg, epoch)
        writer.add_scalar("Tri_Loss_IR", tri_loss_ir.avg, epoch)
        writer.add_scalar("Dis_Loss", dis_loss.avg, epoch)
        writer.add_scalar("Pa_Loss", pa_loss.avg, epoch)
        writer.add_scalar("Kl_loss", kl_loss.avg, epoch)
        writer.add_scalar("Kl_color_loss", kl_loss_colors.avg, epoch)
        writer.add_scalar("Joint_Loss", loss_joint.item(), epoch)
        writer.add_scalar("Tri_RGB_Acc", 100. * correct_tri_rgb / num_rgb, epoch)
        writer.add_scalar("Tri_IR_Acc", 100. * correct_tri_ir / num_ir, epoch)
        writer.add_scalar("Pre_RGB_Acc", 100. * pre_rgb / num_rgb, epoch)
        writer.add_scalar("Pre_IR_Acc", 100. * pre_ir / num_ir, epoch)
        writer.add_scalar("Kl_clothes_loss", loss_kl_colors.item() if isinstance(loss_kl_colors, torch.Tensor) and loss_kl_colors.numel()>0 else 0, epoch)


def tester(args, epoch, main_net, test_mode, gall_label, gall_loader, query_label, query_loader, feat_dim=2048,
           query_cam=None, gall_cam=None, writer=None):
    # switch to evaluation mode
    main_net.eval()

    print("Extracting Gallery Feature...")
    start = time.time()
    gall_feat1, gall_feat2, gall_feat_joint, gall_feat_txt = extract_features(gall_loader, main_net, test_mode, args, 0, "cuda")
    print("Extracting Time:\t {:.3f}".format(time.time() - start))

    print("Extracting Query Feature...")
    start = time.time()
    query_feat1, query_feat2, query_feat_joint, query_feat_txt = extract_features(query_loader, main_net, test_mode, args, 1, "cuda")
    print("Extracting Time:\t {:.3f}".format(time.time() - start))

    start = time.time()
    # compute the similarity
    distmat1 = np.matmul(query_feat1, np.transpose(gall_feat1))
    distmat2 = np.matmul(query_feat2, np.transpose(gall_feat2))
    distmat7 = distmat1 + distmat2
    

    if args.text_mode in ('v1', 'v2') and np.any(query_feat_txt) and np.any(gall_feat_txt):
        distmat_txt = np.matmul(query_feat_txt, np.transpose(gall_feat_txt))
        distmat8 = distmat7 + distmat_txt
    else:
        distmat8 = distmat7
    

    if args.text_mode in ('v2',) and np.any(query_feat_joint) and np.any(gall_feat_joint):
        distmat_joint = np.matmul(query_feat_joint, np.transpose(gall_feat_joint))
        distmat9 = distmat_joint
        if args.dataset == 'sysu':
            distmat10 = distmat8 + distmat_joint
        elif args.dataset == 'regdb':
            distmat10 = distmat7 + distmat_joint
        else:
            distmat10 = distmat8 + distmat_joint
    elif args.text_mode in ('v1',):
        distmat9 = distmat8
        distmat10 = distmat8
    else:
        distmat9 = distmat7
        distmat10 = distmat7
    
    # evaluation
    if args.dataset == "sysu" or args.dataset == "llcm":
        cmc1, mAP1, mINP1 = eval_sysu(-distmat1, query_label, gall_label, query_cam, gall_cam)
        cmc2, mAP2, mINP2 = eval_sysu(-distmat2, query_label, gall_label, query_cam, gall_cam)
        cmc7, mAP7, mINP7 = eval_sysu(-distmat7, query_label, gall_label, query_cam, gall_cam)
        cmc8, mAP8, mINP8 = eval_sysu(-distmat8, query_label, gall_label, query_cam, gall_cam)
        cmc9, mAP9, mINP9 = eval_sysu(-distmat9, query_label, gall_label, query_cam, gall_cam)
        cmc10, mAP10, mINP10 = eval_sysu(-distmat10, query_label, gall_label, query_cam, gall_cam)

    elif args.dataset == "regdb":
        cmc1, mAP1, mINP1 = eval_regdb(-distmat1, query_label, gall_label)
        cmc2, mAP2, mINP2 = eval_regdb(-distmat2, query_label, gall_label)
        cmc7, mAP7, mINP7 = eval_regdb(-distmat7, query_label, gall_label)
        cmc8, mAP8, mINP8 = eval_regdb(-distmat8, query_label, gall_label)
        cmc9, mAP9, mINP9 = eval_regdb(-distmat9, query_label, gall_label)
        cmc10, mAP10, mINP10 = eval_regdb(-distmat10, query_label, gall_label)

    print("Evaluation Time:\t {:.3f}".format(time.time() - start))

    if writer is not None:
        writer.add_scalar("Rank1", cmc10[0], epoch)
        writer.add_scalar("mAP", mAP10, epoch)
        writer.add_scalar("mINP", mINP10, epoch)

    return cmc1, mAP1, mINP1, cmc2, mAP2, mINP2, cmc7, mAP7, mINP7, cmc8, mAP8, mINP8, cmc9, mAP9, mINP9, cmc10, mAP10, mINP10
