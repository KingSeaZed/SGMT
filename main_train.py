import argparse
import easydict
import sys
import os
import time
import yaml
import numpy as np
import torch.optim as optim
import torch
import torch.nn as nn
import torch.utils.data as data
import torchvision.transforms as transforms
from tensorboardX import SummaryWriter
import torch.multiprocessing as mp


os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from utils import Logger, set_seed, GenIdx, IdentitySampler, SemiIdentitySampler_randomIR, SemiIdentitySampler_pseudoIR
from data_loader import SYSUData, RegDBData, LLCMData, TestData
from data_manager import process_query_sysu, process_gallery_sysu, process_test_regdb, process_query_llcm, process_gallery_llcm
from model.network import BaseResNet
from loss import TripletLoss, PredictionAlignmentLoss
from optimizer import select_optimizer, adjust_learning_rate
from engine import trainer, tester
from otla_sk import cpu_sk_ir_trainloader

from eval_train import eval_train

from random_erasing import RandomErasing

def main_worker(args, args_main):


    try:
        mp.set_sharing_strategy('file_system')
    except RuntimeError:
        pass
    ## set start epoch and end epoch
    start_epoch = args.start_epoch
    end_epoch = args.end_epoch

    ## set gpu id and seed id
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    torch.backends.cudnn.benchmark = True  # accelerate the running speed of convolution network
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(args.seed, cuda=torch.cuda.is_available())

    ## set file

    file_name = args.file_name
    if not os.path.isdir(file_name):
        os.makedirs(file_name)


    base_log_path = os.path.join(file_name, args.dataset + "_" + args.log_path)
    base_vis_log_path = os.path.join(file_name, args.dataset + "_" + args.vis_log_path)
    base_model_path = os.path.join(file_name, args.dataset + "_" + args.model_path)

    if args.dataset == "sysu":
        data_path = args.dataset_path + "SYSUMM01/"
        log_path = base_log_path
        vis_log_path = base_vis_log_path
        model_path = base_model_path
        test_mode = [1, 2]
    elif args.dataset == "regdb":
        data_path = args.dataset_path + "RegDB/"

        trial_suffix = "trial_{}".format(args.trial)
        log_path = os.path.join(base_log_path, trial_suffix)
        vis_log_path = os.path.join(base_vis_log_path, trial_suffix)
        model_path = os.path.join(base_model_path, trial_suffix)
        if args.mode == "thermaltovisible":
            test_mode = [1, 2]
        elif args.mode == "visibletothermal":
            test_mode = [2, 1]
    elif args.dataset == "llcm":
        data_path = args.dataset_path + "LLCM/"
        log_path = base_log_path
        vis_log_path = base_vis_log_path
        model_path = base_model_path

        test_mode = [1, 2]

    if not os.path.isdir(log_path):
        os.makedirs(log_path)
    if not os.path.isdir(vis_log_path):
        os.makedirs(vis_log_path)
    if not os.path.isdir(model_path):
        os.makedirs(model_path)

    sys.stdout = Logger(os.path.join(log_path, "log_os.txt"))
    test_os_log = open(os.path.join(log_path, "log_os_test.txt"), "w")

    ## tensorboard
    writer = SummaryWriter(vis_log_path)

    ## load data
    print("==========\nargs_main:{}\n==========".format(args_main))
    print("==========\nargs:{}\n==========".format(args))
    print("==> Loading data...")

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    transform_train_rgb = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomGrayscale(p=0.5),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
        #transforms.RandomErasing(p=0.5),
        RandomErasing(probability=0.5),

    ])
    transform_train_ir = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
        #transforms.RandomErasing(p=0.5),
        RandomErasing(probability=0.5),
    ])

    transform_regdb = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Pad(10),
        transforms.RandomGrayscale(p=0.5),
        transforms.RandomCrop((args.img_h, args.img_w)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
        RandomErasing(probability=0.5, sl=0.02, sh=0.4, mean=[0.485, 0.456, 0.406]),
    ])

    transform_test = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((args.img_h, args.img_w)),
        transforms.ToTensor(),
        normalize,
    ])

    end = time.time()
    if args.dataset == "sysu":
        # training set
        trainset = SYSUData(args, data_path, transform_train_rgb=transform_train_rgb, transform_train_ir=transform_train_ir)
        # generate the idx of each person identity
        color_pos, thermal_pos = GenIdx(trainset.train_color_label, trainset.train_thermal_label)
        # testing set
        query_img, query_label, query_cam = process_query_sysu(data_path, mode=args.mode)
        gall_img, gall_label, gall_cam = process_gallery_sysu(data_path, mode=args.mode)
    elif args.dataset == "regdb":
        # training set
        trainset = RegDBData(args, data_path, transform_train_rgb=transform_regdb, transform_train_ir=transform_regdb)
        # generate the idx of each person identity
        color_pos, thermal_pos = GenIdx(trainset.train_color_label, trainset.train_thermal_label)
        # testing set
        query_img, query_label = process_test_regdb(data_path, trial=args.trial, modality=args.mode.split("to")[0])
        gall_img, gall_label = process_test_regdb(data_path, trial=args.trial, modality=args.mode.split("to")[1])
        query_cam = gall_cam = None
    elif args.dataset == "llcm":
        # training set
        trainset = LLCMData(args, data_path, transform_train_rgb=transform_regdb, transform_train_ir=transform_regdb)
        # generate the idx of each person identity
        color_pos, thermal_pos = GenIdx(trainset.train_color_label, trainset.train_thermal_label)

        query_img, query_label, query_cam = process_query_llcm(data_path, mode=test_mode[1])
        gall_img, gall_label, gall_cam = process_gallery_llcm(data_path, mode=test_mode[0], trial=0)

    gallset = TestData(gall_img, gall_label, transform_test=transform_test, img_size=(args.img_w, args.img_h), dataset=args.dataset, use_reference_text=test_mode[0] == 2)
    queryset = TestData(query_img, query_label, transform_test=transform_test, img_size=(args.img_w, args.img_h), dataset=args.dataset, use_reference_text=test_mode[1] == 2)

    # testing data loader
    gall_loader = data.DataLoader(
        gallset,
        batch_size=args.test_batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=False,
        persistent_workers=True if args.workers and args.workers > 0 else False,
        prefetch_factor=2 if args.workers and args.workers > 0 else None,
    )
    query_loader = data.DataLoader(
        queryset,
        batch_size=args.test_batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=False,
        persistent_workers=True if args.workers and args.workers > 0 else False,
        prefetch_factor=2 if args.workers and args.workers > 0 else None,
    )

    n_class = len(np.unique(trainset.train_color_label))  # number of classes
    n_rgb = len(trainset.train_color_label)  # number of visible images
    n_ir = len(trainset.train_thermal_label)  # number of infrared images

    print("Dataset {} Statistics:".format(args.dataset))
    print("  ----------------------------")
    print("  subset   | # ids | # images")
    print("  ----------------------------")
    print("  visible  | {:5d} | {:8d}".format(n_class, len(trainset.train_color_label)))
    print("  thermal  | {:5d} | {:8d}".format(n_class, len(trainset.train_thermal_label)))
    print("  ----------------------------")
    print("  query    | {:5d} | {:8d}".format(len(np.unique(query_label)), len(query_label)))
    print("  gallery  | {:5d} | {:8d}".format(len(np.unique(gall_label)), len(gall_label)))
    print("  ----------------------------")
    print("Data loading time:\t {:.3f}".format(time.time() - end))

    ## build model
    if args.text_mode in ('v1', 'v2'):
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
    model.to(device)


    ## resume checkpoints
    if args_main.resume:
        resume_path = args_main.resume_path
        if os.path.isfile(resume_path):
            checkpoint = torch.load(resume_path)
            if "epoch" in checkpoint.keys():
                start_epoch = checkpoint["epoch"]
            model.load_state_dict(checkpoint["main_net"])
            print("==> Loading checkpoint {} (epoch {})".format(resume_path, start_epoch))
        else:
            print("==> No checkpoint is found at {}".format(resume_path))
    print("Start epoch: {}, end epoch: {}".format(start_epoch, end_epoch))

    ## define loss functions
    criterion = []
    criterion_id = nn.CrossEntropyLoss()  # id loss
    criterion.append(criterion_id)
    criterion_tri = TripletLoss(margin=args.margin)  # triplet loss
    criterion.append(criterion_tri)
    criterion_dis = nn.BCELoss()
    criterion.append(criterion_dis)
    criterion_pa = PredictionAlignmentLoss(lambda_vr=args.lambda_vr, lambda_rv=args.lambda_rv)  # prediction alignment loss
    criterion.append(criterion_pa)
    

    from idm_loss import IDMMD, BridgeProbLoss
    criterion_idmmd = IDMMD()
    criterion.append(criterion_idmmd)
    criterion_b = BridgeProbLoss(n_class)
    criterion.append(criterion_b)



    module_lr_factor = dict(
        bottleneck=1 * args.ssvi_lr_p,
        classifier=1 * args.ssvi_lr_p,
        text_encoder=0 * args.ssvi_lr_p,
        text_projection=1 * args.ssvi_lr_p,
        visible_2_text=0.1 * args.ssvi_lr_p,
        visible_projection=1 * args.ssvi_lr_p,
        bottleneck_0=1,
        bottleneck_1=1,
        bottleneck_2=1,
        bottleneck_3=1,
        adnet=1,
        disnet=1
    )

    special_params = list()
    for module_name in module_lr_factor:
        if hasattr(model, module_name):
            special_params += list(map(id, getattr(model, module_name).parameters()))
    base_params = filter(lambda p: id(p) not in special_params, model.parameters())

    param_lr = [
        {'params': base_params, 'lr': 0.1 * args.lr},
    ]
    for module_name, module_factor in module_lr_factor.items():
        if hasattr(model, module_name) and module_factor != 0:
            param_lr += [{
                'params': getattr(model, module_name).parameters(),
                'lr': args.lr * module_factor,
            }]

    ## set optimizer

    optimizer = optim.Adam(
        param_lr,
        weight_decay=5e-4
    )

    ## start training and testing
    print("==> Start training...")
    best_acc = 0
    best_epoch = 0
    best_acc_origin = 0
    best_epoch_origin = 0
    best_mAP_origin = 0
    best_mINP_origin = 0
    train_thermal_pseudo_label = np.random.randint(0, n_class, len(trainset.train_thermal_label))
    best_acc_map = 0
    best_acc_map_origin = 0


    for epoch in range(start_epoch, end_epoch):
        end = time.time()

        print("==> Preparing data loader...")
        if args.setting == "unsupervised" or args.setting == "semi-supervised":
            if epoch == 0:
                sampler = SemiIdentitySampler_randomIR(trainset.train_color_label, train_thermal_pseudo_label, color_pos, args.num_pos, args.train_batch_size, args.dataset_num_size)
            else:
                sampler = SemiIdentitySampler_pseudoIR(trainset.train_color_label, train_thermal_pseudo_label, color_pos, args.num_pos, args.train_batch_size, args.dataset_num_size)
        elif args.setting == "supervised":
            sampler = IdentitySampler(trainset.train_color_label, trainset.train_thermal_label, color_pos, thermal_pos, args.num_pos, args.train_batch_size, args.dataset_num_size)

        trainset.cIndex = sampler.index1  # color index
        trainset.tIndex = sampler.index2  # thermal index
        trainloader = data.DataLoader(
            trainset,
            batch_size=args.train_batch_size * args.num_pos,
            sampler=sampler,
            num_workers=args.workers,
            drop_last=True,
            pin_memory=False,
            persistent_workers=True if args.workers and args.workers > 0 else False,
            prefetch_factor=2 if args.workers and args.workers > 0 else None,
        )



        ir_pseudo_label_op, ir_pseudo_label_mp, unique_tIndex_idx = cpu_sk_ir_trainloader(args, model, trainloader, sampler.index2, n_class, current_epoch=epoch)


        train_thermal_pseudo_label[unique_tIndex_idx] = ir_pseudo_label_op.numpy()


        print("Total number of IR per trainloader: {}, Unique number of IR per trainloader: {}".format(len(sampler.index2), len(unique_tIndex_idx)))

        ir_real_label = np.asarray(trainset.train_thermal_label)[unique_tIndex_idx]
        predict_per_epoch_op = (ir_pseudo_label_op.numpy() == ir_real_label).mean()
        predict_per_epoch_mp = (ir_pseudo_label_mp.numpy() == ir_real_label).mean()
        predict_per_epoch_all = (train_thermal_pseudo_label == trainset.train_thermal_label).sum() / len(trainset.train_thermal_label)
        print("Label prediction accuracy, Op: {:.2f}%, Mp: {:.2f}%, All: {:.2f}%".format(predict_per_epoch_op * 100, predict_per_epoch_mp * 100, predict_per_epoch_all * 100))


        probI1 = eval_train(model,trainloader, trainset)

        # training
        trainer(args, epoch, device, probI1, sampler.index2, model, adjust_learning_rate, optimizer, trainloader, criterion, train_mode=0, writer=writer)
        print("Training time per epoch: {:.3f}".format(time.time() - end))

        if epoch % args.eval_epoch == 0:
            if args.dataset == "sysu":
                print("Testing Epoch: {}, Testing mode: {}".format(epoch, args.mode))
                print("Testing Epoch: {}, Testing mode: {}".format(epoch, args.mode), file=test_os_log)
            elif args.dataset == "llcm":

                print("Testing Epoch: {}, Testing mode: {}".format(epoch, test_mode))
                print("Testing Epoch: {}, Testing mode: {}".format(epoch, test_mode), file=test_os_log)
            elif args.dataset == "regdb":
                print("Testing Epoch: {}, Testing mode: {}, Trial: {}".format(epoch, args.mode, args.trial))
                print("Testing Epoch: {}, Testing mode: {}, Trial: {}".format(epoch, args.mode, args.trial), file=test_os_log)

            # start testing
            end = time.time()
            if args.dataset == "sysu" or args.dataset == "llcm":
                cmc1, mAP1, mINP1, cmc2, mAP2, mINP2, cmc7, mAP7, mINP7, cmc8, mAP8, mINP8, cmc9, mAP9, mINP9, cmc10, mAP10, mINP10 = tester(args, epoch, model, test_mode, gall_label, gall_loader, query_label, query_loader, feat_dim=args.pool_dim, query_cam=query_cam, gall_cam=gall_cam, writer=writer)
            elif args.dataset == "regdb":
                cmc1, mAP1, mINP1, cmc2, mAP2, mINP2, cmc7, mAP7, mINP7, cmc8, mAP8, mINP8, cmc9, mAP9, mINP9, cmc10, mAP10, mINP10 = tester(args, epoch, model, test_mode, gall_label, gall_loader, query_label, query_loader, feat_dim=args.pool_dim, writer=writer)
            print("Testing time per epoch: {:.3f}".format(time.time() - end))


            best_cmc = cmc10 if args.text_mode in ('v1', 'v2') else cmc7
            best_mAP = mAP10 if args.text_mode in ('v1', 'v2') else mAP7
            best_mINP = mINP10 if args.text_mode in ('v1', 'v2') else mINP7


            if best_cmc[0] + best_mAP > best_acc_map:
                best_acc_map = best_cmc[0] + best_mAP
                best_acc = best_cmc[0]
                best_epoch = epoch
                best_mAP = best_mAP
                best_mINP = best_mINP
                state = {
                    "main_net": model.state_dict(),
                    "cmc": best_cmc,
                    "mAP": best_mAP,
                    "mINP": best_mINP,
                    "epoch": epoch,
                    "n_class": n_class,
                }
                torch.save(state, os.path.join(model_path, "best_checkpoint.pth"))


            if cmc7[0] + mAP7 > best_acc_map_origin:
                best_acc_map_origin = cmc7[0] + mAP7
                best_acc_origin = cmc7[0]
                best_epoch_origin = epoch
                best_mAP_origin = mAP7
                best_mINP_origin = mINP7
                state_origin = {
                    "main_net": model.state_dict(),
                    "cmc": cmc7,
                    "mAP": mAP7,
                    "mINP": mINP7,
                    "epoch": epoch,
                    "n_class": n_class,
                }
                torch.save(state_origin, os.path.join(model_path, "best_checkpoint_origin.pth"))

            if epoch % args.save_epoch == 0:
                state = {
                    "main_net": model.state_dict(),
                    "cmc": best_cmc,
                    "mAP": best_mAP,
                    "mINP": best_mINP,
                    "epoch": epoch,
                    "n_class": n_class,
                }
                torch.save(state, os.path.join(model_path, "checkpoint_epoch{}.pth".format(epoch)))

            print(
                "Performance: Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}".format(
                    cmc1[0], cmc1[4], cmc1[9], cmc1[19], mAP1, mINP1))
            print(
                "Performance: Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}".format(
                    cmc1[0], cmc1[4], cmc1[9], cmc1[19], mAP1, mINP1), file=test_os_log)
            print(
                "Performance: Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}".format(
                    cmc2[0], cmc2[4], cmc2[9], cmc2[19], mAP2, mINP2))
            print(
                "Performance: Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}".format(
                    cmc2[0], cmc2[4], cmc2[9], cmc2[19], mAP2, mINP2), file=test_os_log)
            print(
                "Performance: Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}".format(
                    cmc7[0], cmc7[4], cmc7[9], cmc7[19], mAP7, mINP7))
            print(
                "Performance: Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}".format(
                    cmc7[0], cmc7[4], cmc7[9], cmc7[19], mAP7, mINP7), file=test_os_log)
            

            if args.text_mode in ('v1', 'v2'):
                print(
                    "Performance (Text): Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}".format(
                        cmc8[0], cmc8[4], cmc8[9], cmc8[19], mAP8, mINP8))
                print(
                    "Performance (Text): Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}".format(
                        cmc8[0], cmc8[4], cmc8[9], cmc8[19], mAP8, mINP8), file=test_os_log)
            
            if args.text_mode in ('v2',):
                print(
                    "Performance (Joint): Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}".format(
                        cmc9[0], cmc9[4], cmc9[9], cmc9[19], mAP9, mINP9))
                print(
                    "Performance (Joint): Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}".format(
                        cmc9[0], cmc9[4], cmc9[9], cmc9[19], mAP9, mINP9), file=test_os_log)
                print(
                    "Performance (Final): Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}".format(
                        cmc10[0], cmc10[4], cmc10[9], cmc10[19], mAP10, mINP10))
                print(
                    "Performance (Final): Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}".format(
                        cmc10[0], cmc10[4], cmc10[9], cmc10[19], mAP10, mINP10), file=test_os_log)

            print("Best Origin Epoch [{}], Rank-1: {:.2%} |  mAP: {:.2%}| mINP: {:.2%}".format(best_epoch_origin, best_acc_origin,
                                                                                                best_mAP_origin, best_mINP_origin))
            print('Best Origin Epoch [{}], Rank-1: {:.2%} |  mAP: {:.2%}| mINP: {:.2%}'.format(best_epoch_origin, best_acc_origin, 
                                                                                                best_mAP_origin, best_mINP_origin), file=test_os_log)
            print("Best Epoch [{}], Rank-1: {:.2%} |  mAP: {:.2%}| mINP: {:.2%}".format(best_epoch, best_acc, best_mAP,
                                                                                        best_mINP))
            print('Best Epoch [{}], Rank-1: {:.2%} |  mAP: {:.2%}| mINP: {:.2%}'.format(best_epoch, best_acc, best_mAP,
                                                                                        best_mINP), file=test_os_log)


            test_os_log.flush()

        torch.cuda.empty_cache()  # nvidia-smi memory release


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OTLA-ReID for training")
    parser.add_argument("--config", default="config/config_sysu.yaml", help="config file")
    parser.add_argument("--resume", action="store_true", help="resume from checkpoint")
    parser.add_argument("--resume_path", default="", help="checkpoint path")
    parser.add_argument('--text_mode', type=str, default='v2', choices=['v1', 'v2', 'none'],
                        help='Text mode: v1 for basic text, v2 for joint text, none for no text')
    parser.add_argument('--lambda_bridge', type=float, default=0.5, help='bridge loss weight')
    parser.add_argument('--lambda_idm', type=float, default=0.3, help='idm loss weight')
    parser.add_argument("--trial", type=int, default=None, help="RegDB split id (1-10), overrides config")

    args_main = parser.parse_args()
    args = yaml.load(open(args_main.config), Loader=yaml.FullLoader)
    args = easydict.EasyDict(args)

    if args_main.trial is not None:
        args.trial = args_main.trial

    main_worker(args, args_main)
