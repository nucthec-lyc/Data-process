# -*- coding:utf-8 -*-
import cv2
# import ipdb
import os
import numpy as np
import random
from rewrite_label import rewrite_label
# 0.5概率完成旋转和缩放
def Rot_Scale(img, img_file, img_dst, xml_src, xml_dst):
    a = 0
    s = 1
    if random.random() > 0:
        # scale = 1
        degrees = (-20, 20)
        center = None
        if center is None:  # 不建议改，如果改，需要重写一下rewrite_label部分
            center = (img.shape[0] // 2, img.shape[1] // 2)
        # s = random.random() * (scale[1] - scale[0]) + scale[0]  # 生成随机角度和缩放比
        a = random.random() * (degrees[1] - degrees[0]) + degrees[0]
        M = cv2.getRotationMatrix2D(center, a, s)
        img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),borderValue=(255,255,255))
    cv2.imwrite(os.path.join(img_dst, img_file[:-4]+'_0.png'), img)
    rewrite_label('rot_scale', xml_src + '/' + img_file[:-4] + '.xml', xml_dst + '/' + img_file[:-4] + '_0.xml', M)