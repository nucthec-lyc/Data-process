# -*- coding:utf-8 -*-
import cv2
import ipdb
import os
import numpy as np
import random

def Affine(img, img_file, img_dst, xml_src, xml_dst):
    # -------变换选择-------
    Shear = True
    RotationScale = True
    Translation = True
    # -----变换参数设置------
    degrees = (-15, 15)
    translate = (.1, .1)
    scale = (.9, 1.1)
    shear = (-2, 2)
    borderValue = (127.5, 127.5, 127.5)  # 超出边界用灰色填充
    height = img.shape[1]
    width = img.shape[0]
    if RotationScale:
        R = np.eye(3)
        a = random.random() * (degrees[1] - degrees[0]) + degrees[0]  # 在给定角度范围内生成一个随机旋转角
        s = random.random() * (scale[1] - scale[0]) + scale[0]  # 随机生成范围内的缩放比
        # 旋转变换矩阵，分别输入旋转中心/旋转角/缩放比(旋转角为角度制；旋转中心就是图片中心像素坐标；缩放比)
        # R阵最后一行 0 0 1非2D变换的参数信息 舍弃，得到R[:2]为旋转变化阵
        R[:2] = cv2.getRotationMatrix2D(angle=a, center=(img.shape[1] / 2, img.shape[0] / 2), scale=s)
    if Translation:
        T = np.eye(3)
        T[0, 2] = (random.random() * 2 - 1) * translate[0] * img.shape[0]  # x translation (pixels)
        T[1, 2] = (random.random() * 2 - 1) * translate[1] * img.shape[1]  # y translation (pixels)
    if Shear:
        S = np.eye(3)
        S[0, 1] = math.tan((random.random() * (shear[1] - shear[0]) + shear[0]) * math.pi / 180)  # x shear (deg)
        S[1, 0] = math.tan((random.random() * (shear[1] - shear[0]) + shear[0]) * math.pi / 180)  # y shear (deg)
    #矩阵矢量积
    M = S @ T@ R # ORDER IS IMPORTANT HERE!!
    imw = cv2.warpPerspective(img, M, dsize=(height, width), flags=cv2.INTER_LINEAR,
                              borderValue=borderValue)  # BGR order borderValue
    cv2.imwrite(os.path.join(img_dst, img_file), imw)
    rewrite_label('affine', xml_src + '/' + img_file[:-4] + '.xml', xml_dst + '/' + img_file[:-4] + '.xml', M)