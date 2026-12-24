import math
import time
import random
import numpy as np
from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.data.distributed import Dataset,  DistributedSampler

import nltk


def tokenize(sentence, tokenizer, max_tokens=20):
    """ref: https://github.com/henghuiding/ReLA/blob/main/gres_model/data/dataset_mappers/refcoco_mapper.py"""

    attention_mask = [0] * max_tokens
    padded_input_ids = [0] * max_tokens

    input_ids = tokenizer.encode(text=sentence, add_special_tokens=True)


    input_ids = input_ids[:max_tokens]
    padded_input_ids[:len(input_ids)] = input_ids
    attention_mask[:len(input_ids)] = [1] * len(input_ids)

    padded_input_ids = torch.tensor(padded_input_ids, dtype=torch.long)
    attention_mask = torch.tensor(attention_mask, dtype=torch.long)


    assert padded_input_ids.shape == (max_tokens,), f"Expected shape ({max_tokens},), got {padded_input_ids.shape}"
    assert attention_mask.shape == (max_tokens,), f"Expected shape ({max_tokens},), got {attention_mask.shape}"

    return padded_input_ids, attention_mask

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Iterator, Union

RoBERTa_path = os.environ.get("SGMT_ROBERTA_PATH", "pretrained/roberta-base")


class _ReferenceMapping(Mapping):
    def __init__(self, filename: str, value_type: type = str):
        self.filename = filename
        self.value_type = value_type
        self._data = None

    def _load(self) -> dict:
        if self._data is None:
            path = Path(os.environ.get("SGMT_REFERENCE_DIR", "references")) / self.filename
            with path.open(encoding="utf-8") as handle:
                self._data = {int(k): self.value_type(v) for k, v in json.load(handle).items()}
        return self._data

    def __getitem__(self, key: int) -> Union[str, int]:
        return self._load()[key]

    def __iter__(self) -> Iterator[int]:
        return iter(self._load())

    def __len__(self) -> int:
        return len(self._load())


SYSU_LABEL2PID = _ReferenceMapping("sysu_label_to_pid.json", int)
SYSU_Refer = _ReferenceMapping("sysu_descriptions.json")
RegDB_Refer = _ReferenceMapping("regdb_descriptions.json")
LLCM_Refer = {}

def compute_textual_iou(sentences):
    batch_size = len(sentences)
    ious = torch.zeros([batch_size, batch_size])
    colors = [get_colors(sentence) for sentence in sentences]
    for i, color_i in enumerate(colors):
        for j, color_j in enumerate(colors):
            ious[i, j] = len(set(color_i).intersection(color_j)) / \
                         (len(set(color_i).union(color_j)) + 1e-6)
    return ious

def compute_kl_loss(
        feat_1,
        feat_2,
        pid,
        text=None,
        lambda_iou=0.,
        logit_scale=1/0.2,
        epsilon=1e-8
):
    """ref: https://github.com/anosorae/IRRA/blob/main/model/objectives.py"""
    batch_size = feat_1.shape[0]
    pid = pid.reshape((batch_size, 1))  # make sure pid size is [batch_size, 1]
    pid_dist = pid - pid.t()
    labels = (pid_dist == 0).float()

    feat_1_norm = feat_1 / feat_1.norm(dim=1, keepdim=True)
    feat_2_norm = feat_2 / feat_2.norm(dim=1, keepdim=True)

    t2i_cosine_theta = feat_2_norm @ feat_1_norm.t()
    i2t_cosine_theta = t2i_cosine_theta.t()

    text_proj_image = logit_scale * t2i_cosine_theta
    image_proj_text = logit_scale * i2t_cosine_theta

    if lambda_iou != 0:
        textual_ious = compute_textual_iou(text).to(labels.device)
        labels = (1 - lambda_iou) * labels + lambda_iou * textual_ious

    # normalize the true matching distribution
    labels_distribute = labels / labels.sum(dim=1)

    i2t_pred = F.softmax(image_proj_text, dim=1)
    i2t_loss = i2t_pred * (F.log_softmax(image_proj_text, dim=1) - torch.log(labels_distribute + epsilon))
    t2i_pred = F.softmax(text_proj_image, dim=1)
    t2i_loss = t2i_pred * (F.log_softmax(text_proj_image, dim=1) - torch.log(labels_distribute + epsilon))

    loss = torch.mean(torch.sum(i2t_loss, dim=1)) + torch.mean(torch.sum(t2i_loss, dim=1))

    return loss

def get_colors(sentence):
    colors = set(SYSU_COLORS + RegDB_COLORS)
    tokens = nltk.word_tokenize(sentence)
    tokens = tokens[3:]
    tags = nltk.pos_tag(tokens)
    curr_colors = list()
    curr_color = ''
    for word, tag in tags:
        if word in colors:
            curr_color += word + ' '
        elif (tag == 'CC') and (len(curr_color) > 0):
            curr_color += word + ' '
        elif (tag in ('NN', 'NNS')) and (len(curr_color) > 0):
            curr_colors.append(curr_color[:-1])
            curr_color = ''
    return curr_colors



def compute_kl_loss_colors(
    feat_1, feat_2, pid, text=None,
    color_weights=[0.4, 0.4, 0.2],
    lambda_color=0.2,
    logit_scale=1/0.2,
    epsilon=1e-8
):
    """分层颜色损失函数"""
    batch_size = feat_1.shape[0]
    pid = pid.reshape((batch_size, 1))
    labels = (pid - pid.t() == 0).float()


    feat_1_norm = F.normalize(feat_1, p=2, dim=1)
    feat_2_norm = F.normalize(feat_2, p=2, dim=1)

    t2i_cosine_theta = feat_2_norm @ feat_1_norm.t()
    i2t_cosine_theta = t2i_cosine_theta.t()

    text_proj_image = logit_scale * t2i_cosine_theta
    image_proj_text = logit_scale * i2t_cosine_theta
    
    if (lambda_color != 0) and text is not None:

        color_iou = compute_category_color_iou(text).to(labels.device)
        weighted_color = (color_iou * torch.tensor(color_weights).to(labels.device)).sum(dim=2)
        

        labels = (1 - lambda_color) * labels + lambda_color * weighted_color

    # normalize the true matching distribution
    labels_distribute = labels / labels.sum(dim=1)

    i2t_pred = F.softmax(image_proj_text, dim=1)
    i2t_loss = i2t_pred * (F.log_softmax(image_proj_text, dim=1) - torch.log(labels_distribute + epsilon))
    t2i_pred = F.softmax(text_proj_image, dim=1)
    t2i_loss = t2i_pred * (F.log_softmax(text_proj_image, dim=1) - torch.log(labels_distribute + epsilon))

    loss = torch.mean(torch.sum(i2t_loss, dim=1)) + torch.mean(torch.sum(t2i_loss, dim=1))
    
    return loss


def get_clothes_with_category(sentence):
    clothes = set(SYSU_CLOTHES)
    tokens = nltk.word_tokenize(sentence)[3:]
    curr_clothes = {'top': [], 'bottom': [], 'accessory': []}
    
    for word in tokens:
        if word in clothes:

            category = next(
                (cat for cat, items in CLOTHES_CATEGORIES.items() if word in items),
                None
            )
            if category:
                curr_clothes[category].append(word)
    return curr_clothes


def get_colors_by_category(sentence):
    colors = set(SYSU_COLORS + RegDB_COLORS)
    tokens = nltk.word_tokenize(sentence)[3:]
    curr_colors = {'top': [], 'bottom': [], 'accessory': []}
    current_category = None
    curr_color = ''
    

    clothes_mapping = get_clothes_with_category(sentence)
    

    tags = nltk.pos_tag(tokens)
    
    for i, (word, tag) in enumerate(tags):

        if word in colors or (curr_color and tag == 'CC'):

            curr_color += ' ' + word if curr_color else word
        
        if tags[i][1] in ('VBD'):
            continue


        if i < len(tags) and tags[i][0] in SYSU_CLOTHES or i < len(tags) and tags[i][0] == "top":

            final_color = curr_color.strip()

            current_category = None

            for j in range(i, max(-1, i-3), -1):
                if tokens[j] in SYSU_CLOTHES:
                    current_category = next(
                        (cat for cat, items in CLOTHES_CATEGORIES.items() if tokens[j] in items),
                        None
                    )
                    if current_category: break

            if current_category is None:
                for j in range(i, min(len(tokens), i+3)):
                    if tokens[j] in SYSU_CLOTHES:
                        current_category = next(
                            (cat for cat, items in CLOTHES_CATEGORIES.items() if tokens[j] in items),
                            None
                        )
                        if current_category: break
            
            if current_category and final_color:
                curr_colors[current_category].append(final_color)
            curr_color = ''
    
    return curr_colors


def compute_category_color_iou(sentences):
    batch_size = len(sentences)
    iou_matrix = torch.zeros([batch_size, batch_size, 3])
    
    color_features = [get_colors_by_category(sent) for sent in sentences]
    
    for i in range(batch_size):
        for j in range(batch_size):
            for k, cat in enumerate(['top', 'bottom', 'accessory']):
                set_i = set(color_features[i][cat])
                set_j = set(color_features[j][cat])
                intersection = len(set_i & set_j)
                union = len(set_i | set_j)
                iou_matrix[i,j,k] = intersection / (union + 1e-8)
                
    return iou_matrix

# "training label" to "raw pid"

SYSU_CLOTHES = [

    'shirt', 'coat', 'vest', 'top', 'dress',

    

    'sleeves',


    'shorts', 'pants', 'jeans', 'skirt', 









    'backpack', 'satchel', 'belongings'
]

CLOTHES_CATEGORIES = {
    'top': ['shirt', 'coat', 'vest', 'top', 'dress', 'sleeves'],
    'bottom': ['shorts', 'pants', 'jeans', 'skirt'],
    'accessory': ['backpack', 'satchel', 'belongings']
}

# referring labels

SYSU_COLORS = ['black', 'blue', 'blue-green', 'brown', 'brown-gray', 'colorful', 'cyan', 'dark', 'gray', 'green', 'green-blue', 'khaki', 'light', 'off-white', 'orange', 'pink', 'pink-red', 'pink-white', 'purple', 'red', 'silvery', 'sky', 'white', 'yellow', 'yellow-green']


RegDB_COLORS = ['black', 'blue', 'brown', 'dark', 'gray', 'green', 'off-white', 'orange', 'purple', 'red', 'white', 'yellow']


RegDB_COLORS_NEW = [

    'black', 'blue', 'brown', 'beige', 'cream', 'gray', 'green', 
    'off-white', 'orange', 'pink', 'purple', 'red', 'white', 'yellow',

    'light blue', 'dark black', 'light pink', 'dark grey', 'light brown', 
    'dark blue', 'light grey', 'dark red', 'light purple', 'deep blue'
]
 



LLCM_COLORS = ['black', 'blue', 'brown', 'dark', 'gray', 'green', 'khaki', 'light', 'off-white', 'orange', 'pink', 'purple', 'red', 'white', 'yellow']
