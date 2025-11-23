# -*- coding:utf-8 -*-
import cv2
# import ipdb
import os
import numpy as np
import random
from rewrite_label import rewrite_label
# 功能：50%几率随机上下或左右翻转
# 输入：像素矩阵，图像名称，目标图像文件夹路径，源xml文件夹路径，目标xml文件夹路径
# 注意：只开一个（上下/左右），否则路径报错（懒得写）
def Flip(img, img_file, img_dst, xml_src, xml_dst):
    lr_flip = True  # random left-right flip
    ud_flip = False  # random up-down flip
    if lr_flip:
        img = np.fliplr(img)
        rewrite_label('lr_flip', xml_src + '/' + img_file[:-4] + '.xml', xml_dst + '/' + img_file[:-4] + '_1.xml')
    # elif ud_flip and random.random() > 0.5:
    if ud_flip:
        img = np.flipud(img)
        rewrite_label('ud_flip', xml_src + '/' + img_file[:-4] + '.xml', xml_dst + '/' + img_file[:-4] + '_1.xml')
    # gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(os.path.join(img_dst, img_file[:-4]+'_1.jpg'), img)