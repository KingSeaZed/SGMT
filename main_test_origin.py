import argparse
import easydict
import sys
import os
import time
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as data
import torchvision.transforms as transforms
from utils import Logger, set_seed, GenIdx
from data_loader import TestData
import random
from data_manager import process_query_sysu, process_gallery_sysu, process_test_regdb
def process_query_llcm(data_path, mode=1):
    if mode == 1:
        cameras = ['test_vis/cam1','test_vis/cam2','test_vis/cam3','test_vis/cam4','test_vis/cam5','test_vis/cam6','test_vis/cam7','test_vis/cam8','test_vis/cam9']
    elif mode == 2:
        cameras = ['test_nir/cam1','test_nir/cam2','test_nir/cam4','test_nir/cam5','test_nir/cam6','test_nir/cam7','test_nir/cam8','test_nir/cam9']
    file_path = os.path.join(data_path, 'idx/test_id.txt')
    files_ir = []
    with open(file_path, 'r') as file:
        ids = file.read().splitlines()
        ids = [int(y) for y in ids[0].split(',')]
        ids = ["%04d" % x for x in ids]
    for id in sorted(ids):
        for cam in cameras:
            img_dir = os.path.join(data_path, cam, id)
            if os.path.isdir(img_dir):
                new_files = sorted([img_dir + '/' + i for i in os.listdir(img_dir)])
                files_ir.extend(new_files)
    query_img = []
    query_id = []
    query_cam = []
    for img_path in files_ir:
        camid, pid = int(img_path.split('cam')[1][0]), int(img_path.split('cam')[1][2:6])
        query_img.append(img_path)
        query_id.append(pid)
        query_cam.append(camid)
    return query_img, np.array(query_id), np.array(query_cam)

def process_gallery_llcm(data_path, mode=1, trial=0):
    random.seed(trial)
    if mode == 1:
        cameras = ['test_vis/cam1','test_vis/cam2','test_vis/cam3','test_vis/cam4','test_vis/cam5','test_vis/cam6','test_vis/cam7','test_vis/cam8','test_vis/cam9']
    elif mode == 2:
        cameras = ['test_nir/cam1','test_nir/cam2','test_nir/cam4','test_nir/cam5','test_nir/cam6','test_nir/cam7','test_nir/cam8','test_nir/cam9']
    file_path = os.path.join(data_path, 'idx/test_id.txt')
    files_rgb = []
    with open(file_path, 'r') as file:
        ids = file.read().splitlines()
        ids = [int(y) for y in ids[0].split(',')]
        ids = ["%04d" % x for x in ids]
    for id in sorted(ids):
        for cam in cameras:
            img_dir = os.path.join(data_path, cam, id)
            if os.path.isdir(img_dir):
                new_files = sorted([img_dir + '/' + i for i in os.listdir(img_dir)])
                if new_files:
                    files_rgb.append(random.choice(new_files))
    gall_img = []
    gall_id = []
    gall_cam = []
    for img_path in files_rgb:
        camid, pid = int(img_path.split('cam')[1][0]), int(img_path.split('cam')[1][2:6])
        gall_img.append(img_path)
        gall_id.append(pid)
        gall_cam.append(camid)
    return gall_img, np.array(gall_id), np.array(gall_cam)
from engine import tester
from torch.autograd import Variable
from eval_metrics import eval_regdb, eval_sysu 

def fliplr(img):
    '''flip horizontal'''
    inv_idx = torch.arange(img.size(3)-1,-1,-1).long()  # N x C x H x W
    img_flip = img.index_select(3,inv_idx)
    return img_flip

def extract_features(loader, model, test_mode, args, mode_idx, device):
    model.eval()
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

def main_worker(args, args_main):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    torch.backends.cudnn.benchmark = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(args.seed, cuda=torch.cuda.is_available())

    file_name = args.file_name
    if not os.path.isdir(file_name):
        os.makedirs(file_name)

    base_log_path = os.path.join(file_name, args.dataset + "_" + args.log_path)
    base_model_path = os.path.join(file_name, args.dataset + "_" + args.model_path) if hasattr(args, "model_path") else None

    if args.dataset == "sysu":
        data_path = args.dataset_path + "SYSUMM01/"
        log_path = base_log_path
        test_mode = [1, 2]
    elif args.dataset == "regdb":
        data_path = args.dataset_path + "RegDB/"
        log_path = base_log_path
        if args.mode == "thermaltovisible":
            test_mode = [1, 2]
        elif args.mode == "visibletothermal":
            test_mode = [2, 1]
    elif args.dataset == "llcm":
        data_path = args.dataset_path + "LLCM/"
        log_path = base_log_path
        if args.mode == "thermaltovisible":
            test_mode = [1, 2]
        elif args.mode == "visibletothermal":
            test_mode = [2, 1]

    if not os.path.isdir(log_path):
        os.makedirs(log_path)

    sys.stdout = Logger(os.path.join(log_path, "log_test.txt"))

    print("==========\nargs_main:{}\n==========".format(args_main))
    print("==========\nargs:{}\n==========".format(args))
    print("==> Loading data...")

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    transform_test = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((args.img_h, args.img_w)),
        transforms.ToTensor(),
        normalize,
    ])

    end = time.time()
    epoch = 0
    if args.dataset == "sysu":
        n_class = 395
    elif args.dataset == "regdb":
        n_class = 206
    else:
        n_class = 713


    if args.dataset != "regdb":
        if args_main.resume:
            resume_path = args_main.resume_path
            if os.path.isfile(resume_path):
                checkpoint = torch.load(resume_path)
                if "main_net" in checkpoint.keys():
                    n_class = checkpoint["main_net"]["classifier.weight"].size(0)
                elif "net" in checkpoint.keys():
                    n_class = checkpoint["net"]["classifier.weight"].size(0)
                epoch = checkpoint["epoch"]
                print("==> Loading checkpoint {} (epoch {}, number of classes {})".format(resume_path, epoch, n_class))
            else:
                print("==> No checkpoint is found at {} (epoch {}, number of classes {})".format(resume_path, epoch, n_class))
        else:
            print("==> No checkpont is loaded (epoch {}, number of classes {})".format(epoch, n_class))


    if hasattr(args, 'text_mode') and args.text_mode in ('v1', 'v2'):
        from model.network_with_text import BaseResNetWithText
        model = BaseResNetWithText(
            dataset=args.dataset,
            pool_dim=args.pool_dim,
            class_num=n_class,
            per_add_iters=args.per_add_iters,
            arch=args.arch,
            text_mode=args.text_mode
        )
    else:
        from model.network import BaseResNet
        model = BaseResNet(
            dataset=args.dataset,
            pool_dim=args.pool_dim,
            class_num=n_class,
            per_add_iters=args.per_add_iters,
            arch=args.arch
        )

    if args.dataset != "regdb" and args_main.resume:
        resume_path = args_main.resume_path
        if os.path.isfile(resume_path):
            if "main_net" in checkpoint.keys():
                model.load_state_dict(checkpoint["main_net"])
            elif "net" in checkpoint.keys():
                model.load_state_dict(checkpoint["net"])
    model.to(device)
    model.eval()


    if args.dataset == "sysu":
        query_img, query_label, query_cam = process_query_sysu(data_path, mode=args.mode)
        gall_img, gall_label, gall_cam = process_gallery_sysu(data_path, mode=args.mode, trial=0)
        queryset = TestData(query_img, query_label, transform_test=transform_test, img_size=(args.img_w, args.img_h), dataset=args.dataset, use_reference_text=test_mode[1] == 2)
        query_loader = data.DataLoader(queryset, batch_size=args.test_batch_size, shuffle=False, num_workers=args.workers)
        trial_list = range(10)
    elif args.dataset == "llcm":
        query_img, query_label, query_cam = process_query_llcm(data_path, mode=test_mode[1])
        gall_img, gall_label, gall_cam = process_gallery_llcm(data_path, mode=test_mode[0], trial=0)
        queryset = TestData(query_img, query_label, transform_test=transform_test, img_size=(args.img_w, args.img_h), dataset=args.dataset, use_reference_text=test_mode[1] == 2)
        query_loader = data.DataLoader(queryset, batch_size=args.test_batch_size, shuffle=False, num_workers=args.workers)
        trial_list = range(10)
    elif args.dataset == "regdb":

        query_loader = None
        trial_list = range(1, 11)

    print("Dataset {} Statistics:".format(args.dataset))
    print("  ----------------------------")
    print("  subset   | # ids | # images")
    print("  ----------------------------")
    if args.dataset != "regdb":
        print("  query    | {:5d} | {:8d}".format(len(np.unique(query_label)), len(query_label)))
        print("  gallery  | {:5d} | {:8d}".format(len(np.unique(gall_label)), len(gall_label)))
        print("  ----------------------------")
        print("Data loading time:\t {:.3f}".format(time.time() - end))


    first_trial = True
    for trial in trial_list:

        if args.dataset == "sysu":
            gall_img, gall_label, gall_cam = process_gallery_sysu(data_path, mode=args.mode, trial=trial)
        elif args.dataset == "llcm":
            gall_img, gall_label, gall_cam = process_gallery_llcm(data_path, mode=test_mode[0], trial=trial)
        elif args.dataset == "regdb":

            query_img, query_label = process_test_regdb(data_path, trial=trial, modality=args.mode.split("to")[0])
            gall_img, gall_label = process_test_regdb(data_path, trial=trial, modality=args.mode.split("to")[1])

            print("RegDB Trial {} | query ids: {:5d}, imgs: {:5d} | gallery ids: {:5d}, imgs: {:5d}".format(
                trial, len(np.unique(query_label)), len(query_label), len(np.unique(gall_label)), len(gall_label)
            ))
            queryset = TestData(query_img, query_label, transform_test=transform_test, img_size=(args.img_w, args.img_h), dataset=args.dataset, use_reference_text=test_mode[1] == 2)
            query_loader = data.DataLoader(queryset, batch_size=args.test_batch_size, shuffle=False, num_workers=args.workers)


            if args_main.resume:
                if "{trial}" in args_main.resume_path:
                    resume_path_trial = args_main.resume_path.format(trial=trial)
                elif base_model_path is not None:
                    resume_path_trial = os.path.join(base_model_path, "trial_{}".format(trial), "best_checkpoint.pth")
                else:
                    resume_path_trial = args_main.resume_path

                if os.path.isfile(resume_path_trial):
                    checkpoint = torch.load(resume_path_trial)
                    if "main_net" in checkpoint.keys():
                        model.load_state_dict(checkpoint["main_net"])
                    elif "net" in checkpoint.keys():
                        model.load_state_dict(checkpoint["net"])
                    print("==> Loading checkpoint {} (epoch {})".format(resume_path_trial, checkpoint.get("epoch", "n/a")))
                else:
                    print("==> No checkpoint is found at {} , skip loading.".format(resume_path_trial))
            gall_cam = query_cam = None

        gallset = TestData(gall_img, gall_label, transform_test=transform_test, img_size=(args.img_w, args.img_h), dataset=args.dataset, use_reference_text=test_mode[0] == 2)
        gall_loader = data.DataLoader(gallset, batch_size=args.test_batch_size, shuffle=False, num_workers=args.workers)

        print("Extracting Gallery Feature...")
        start = time.time()
        gall_feat1, gall_feat2, gall_feat_joint, gall_feat_txt = extract_features(gall_loader, model, test_mode, args, 0, device)
        print("Extracting Time:\t {:.3f}".format(time.time() - start))

        print("Extracting Query Feature...")
        start = time.time()
        query_feat1, query_feat2, query_feat_joint, query_feat_txt = extract_features(query_loader, model, test_mode, args, 1, device)
        print("Extracting Time:\t {:.3f}".format(time.time() - start))


        distmat1 = np.matmul(query_feat1, np.transpose(gall_feat1))
        distmat2 = np.matmul(query_feat2, np.transpose(gall_feat2))
        distmat7 = distmat1 + distmat2
        
        if args.dataset == "sysu":
            a = 0.1
            distmat3 = (1 - a) * distmat1 + a * distmat2

        if np.any(query_feat_txt) and np.any(gall_feat_txt):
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


        if args.dataset == "sysu":
            cmc1, mAP1, mINP1 = eval_sysu(-distmat1, query_label, gall_label, query_cam, gall_cam)
            cmc2, mAP2, mINP2 = eval_sysu(-distmat2, query_label, gall_label, query_cam, gall_cam)
            cmc3, mAP3, mINP3 = eval_sysu(-distmat3, query_label, gall_label, query_cam, gall_cam)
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

        else:

            cmc1 = cmc2 = cmc3 = cmc7 = cmc8 = cmc9 = cmc10 = np.zeros(20)
            mAP1 = mAP2 = mAP3 = mAP7 = mAP8 = mAP9 = mAP10 = 0
            mINP1 = mINP2 = mINP3 = mINP7 = mINP8 = mINP9 = mINP10 = 0

        print('Test Trial: {}'.format(trial))
        print("Performance: Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}".format(cmc1[0], cmc1[4], cmc1[9], cmc1[19], mAP1, mINP1))
        print("Performance: Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}".format(cmc2[0], cmc2[4], cmc2[9], cmc2[19], mAP2, mINP2))
        if args.dataset == "sysu":
            print("Performance: Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}".format(cmc3[0], cmc3[4], cmc3[9], cmc3[19], mAP3, mINP3))
        print("Performance: Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}".format(cmc7[0], cmc7[4], cmc7[9], cmc7[19], mAP7, mINP7))
        print("Performance (Text): Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}".format(cmc8[0], cmc8[4], cmc8[9], cmc8[19], mAP8, mINP8))
        print("Performance (Joint): Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}".format(cmc9[0], cmc9[4], cmc9[9], cmc9[19], mAP9, mINP9))
        print("Performance (Final): Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}".format(cmc10[0], cmc10[4], cmc10[9], cmc10[19], mAP10, mINP10))


        if first_trial:
            all_cmc1 = cmc1
            all_mAP1 = mAP1
            all_mINP1 = mINP1
            all_cmc2 = cmc2
            all_mAP2 = mAP2
            all_mINP2 = mINP2
            if args.dataset == "sysu":
                all_cmc3 = cmc3
                all_mAP3 = mAP3
                all_mINP3 = mINP3
            all_cmc7 = cmc7
            all_mAP7 = mAP7
            all_mINP7 = mINP7
            all_cmc8 = cmc8
            all_mAP8 = mAP8
            all_mINP8 = mINP8
            all_cmc9 = cmc9
            all_mAP9 = mAP9
            all_mINP9 = mINP9
            all_cmc10 = cmc10
            all_mAP10 = mAP10
            all_mINP10 = mINP10
            first_trial = False
        else:
            all_cmc1 = all_cmc1 + cmc1
            all_mAP1 = all_mAP1 + mAP1
            all_mINP1 = all_mINP1 + mINP1
            all_cmc2 = all_cmc2 + cmc2
            all_mAP2 = all_mAP2 + mAP2
            all_mINP2 = all_mINP2 + mINP2
            if args.dataset == "sysu":
                all_cmc3 = all_cmc3 + cmc3
                all_mAP3 = all_mAP3 + mAP3
                all_mINP3 = all_mINP3 + mINP3
            all_cmc7 = all_cmc7 + cmc7
            all_mAP7 = all_mAP7 + mAP7
            all_mINP7 = all_mINP7 + mINP7
            all_cmc8 = all_cmc8 + cmc8
            all_mAP8 = all_mAP8 + mAP8
            all_mINP8 = all_mINP8 + mINP8
            all_cmc9 = all_cmc9 + cmc9
            all_mAP9 = all_mAP9 + mAP9
            all_mINP9 = all_mINP9 + mINP9
            all_cmc10 = all_cmc10 + cmc10
            all_mAP10 = all_mAP10 + mAP10
            all_mINP10 = all_mINP10 + mINP10


    num_trials = len(trial_list)
    cmc1 = all_cmc1 / num_trials
    mAP1 = all_mAP1 / num_trials
    mINP1 = all_mINP1 / num_trials
    cmc2 = all_cmc2 / num_trials
    mAP2 = all_mAP2 / num_trials
    mINP2 = all_mINP2 / num_trials
    if args.dataset == "sysu":
        cmc3 = all_cmc3 / num_trials
        mAP3 = all_mAP3 / num_trials
        mINP3 = all_mINP3 / num_trials
    cmc7 = all_cmc7 / num_trials
    mAP7 = all_mAP7 / num_trials
    mINP7 = all_mINP7 / num_trials
    cmc8 = all_cmc8 / num_trials
    mAP8 = all_mAP8 / num_trials
    mINP8 = all_mINP8 / num_trials
    cmc9 = all_cmc9 / num_trials
    mAP9 = all_mAP9 / num_trials
    mINP9 = all_mINP9 / num_trials
    cmc10 = all_cmc10 / num_trials
    mAP10 = all_mAP10 / num_trials
    mINP10 = all_mINP10 / num_trials

    print('All Average:')
    print( "Performance: Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}".format(
            cmc1[0], cmc1[4], cmc1[9], cmc1[19], mAP1, mINP1))
    print( "Performance: Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}".format(
            cmc2[0], cmc2[4], cmc2[9], cmc2[19], mAP2, mINP2))
    if args.dataset == "sysu":
        print( "Performance: Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}".format(
                cmc3[0], cmc3[4], cmc3[9], cmc3[19], mAP3, mINP3))                
    print( "Performance: Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}".format(
            cmc7[0], cmc7[4], cmc7[9], cmc7[19], mAP7, mINP7))
    print( "Performance (Text): Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}".format(
            cmc8[0], cmc8[4], cmc8[9], cmc8[19], mAP8, mINP8))
    print( "Performance (Joint): Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}".format(
            cmc9[0], cmc9[4], cmc9[9], cmc9[19], mAP9, mINP9))
    print( "Performance (Final): Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}".format(
            cmc10[0], cmc10[4], cmc10[9], cmc10[19], mAP10, mINP10))













if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OTLA-ReID for testing")
    parser.add_argument("--config", default="config/config_sysu.yaml", help="config file")
    parser.add_argument("--resume", default="true", action="store_true", help="resume from checkpoint")
    parser.add_argument("--resume_path", default="", help="checkpoint path")
    parser.add_argument('--text_mode', type=str, default='v2', choices=['v1', 'v2', 'none'], help='Text mode: v1 for basic text, v2 for joint text, none for no text')
    args_main = parser.parse_args()
    args = yaml.load(open(args_main.config), Loader=yaml.FullLoader)
    args = easydict.EasyDict(args)
    main_worker(args, args_main)
