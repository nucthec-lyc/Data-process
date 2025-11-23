# -*- coding:utf-8 -*-
import cv2
# import ipdb
import os
import numpy as np
import random
# from rot_scale import Rot_Scale
from flip import Flip
from hsv import Hsv
# from blur import Blur
# from merge2 import Merge
# import math

# 仿射变换：旋转/缩放/平移/裁剪
# Translation    +/- 10% (vertical and horizontal)
# Rotation   +/- 15 degrees
# Shear  +/- 2 degrees (vertical and horizontal)
# Scale  +/- 10%

def transform():
    img_src = r'/home/liuyongchun/liuyongchun/darknet-master/VOCdevkit/VOC2007/for_arg/JPEGImages'
    # img_src = r'/home/liuyongchun/liuyongchun/xraysecond_dataset/liuyongchun_test/JPEGImages'
    xml_src =r'/home/liuyongchun/liuyongchun/darknet-master/VOCdevkit/VOC2007/for_arg/Annotations'
    # xml_src = r'/home/liuyongchun/liuyongchun/xraysecond_dataset/liuyongchun_test/Annotations'
    img_dst1 = r'/home/liuyongchun/liuyongchun/darknet-master/VOCdevkit/VOC2007/arged/JPEGImages'
    # img_dst1 = r'/home/liuyongchun/liuyongchun/xraythird_dataset/copyed_sus_new/aug_flipud_JPEGImages'
    # img_dst2 = r'/home/liuyongchun/liuyongchun/xraythird_dataset/copyed_sus/aug_blur_JPEGImages'
    # img_dst3 = r'/home/liuyongchun/liuyongchun/xraythird_dataset/copyed_sus/aug_hsv_JPEGImages'
    # img_dst4 = r'/home/liuyongchun/liuyongchun/xraythird_dataset/copyed_sus/aug_rot20_JPEGImages'
    # xml_dst1 = r'/home/liuyongchun/liuyongchun/xraythird_dataset/copyed_sus_new/aug_flipud_Annotations'
    # xml_dst2 = r'/home/liuyongchun/liuyongchun/xraythird_dataset/copyed_sus/aug_blur_Annotations'
    # xml_dst3 = r'/home/liuyongchun/liuyongchun/xraythird_dataset/copyed_sus/aug_hsv_Annotations'
    # xml_dst4 = r'/home/liuyongchun/liuyongchun/xraythird_dataset/copyed_sus/aug_rot20_Annotations'
    xml_dst1 = r'/home/liuyongchun/liuyongchun/darknet-master/VOCdevkit/VOC2007/arged/Annotations'
    # img_src = r'/home/liuyongchun/liuyongchun/xraythird_dataset/liuyongchun_test/JPEGImages'
    # xml_src = r'/home/liuyongchun/liuyongchun/xraythird_dataset/liuyongchun_test/Annotations'
    # img_dst1 = r'/home/liuyongchun/liuyongchun/xraythird_dataset/liuyongchun_test/JPEGImages'
    # img_dst2 = r'/home/liuyongchun/liuyongchun/xraythird_dataset/liuyongchun_test/JPEGImages'
    # img_dst3 = r'/home/liuyongchun/liuyongchun/xraythird_dataset/liuyongchun_test/JPEGImages'
    # img_dst4 = r'/home/liuyongchun/liuyongchun/xraythird_dataset/liuyongchun_test/JPEGImages'
    # xml_dst1 = r'/home/liuyongchun/liuyongchun/xraythird_dataset/liuyongchun_test/Annotations'
    # xml_dst2 = r'/home/liuyongchun/liuyongchun/xraythird_dataset/liuyongchun_test/Annotations'
    # xml_dst3 = r'/home/liuyongchun/liuyongchun/xraythird_dataset/liuyongchun_test/Annotations'
    # xml_dst4 = r'/home/liuyongchun/liuyongchun/xraythird_dataset/liuyongchun_test/Annotations'
    img_files = os.listdir(img_src)
    for count, img_file in enumerate(img_files):
        if img_file[-3:]!= 'jpg':
            continue


        # if random.random()>0.6:
        #     # sample = []
        #     picknumber = 1
        #     sample = random.sample(img_files,picknumber)
        #     if str(sample[0])==img_file or str(sample[0])[-3:]!='png':
        #         continue
        # # print(img_file)
        #     print(img_file)
        #     print(str(sample[0]))
        #     img = cv2.imread(img_src + '/' + img_file).astype(np.float32)  # BGR
        #     img_random_pick = cv2.imread(img_src + '/'+ str(sample[0])).astype(np.float32)
        #
        #
        img = cv2.imread(img_src + '/' + img_file) # BGR
        # # assert img is not None, 'Failed to load this pic: ' + img_file
        #     assert img is not None, 'Failed to load this pic: ' + img_file
        #     assert img_random_pick is not None, 'Failed to load this pic: ' + sample
        #     Merge(img, img_file, img_dst5, img_random_pick,str(sample[0]), xml_src, xml_dst5)
        # ------------图像增强变换部分----------------

        # Flip(img,img_file,img_dst1,xml_src,xml_dst1)
        # Blur(img,img_file,img_dst2,xml_src,xml_dst2)
        # Rot_Scale(img,img_file,img_dst4,xml_src,xml_dst4)
        Hsv(img, img_file, img_dst1, xml_src, xml_dst1)
        # Noise(img,img_file,img_dst,xml_src,xml_dst,mode='Gausssian')
        # Affine(img, img_file, img_dst, xml_src, xml_dst)
        # 打印进度条
        print('\rprogress bar :  {:.2f}%   '.format(count * 100 / len(img_files)))

if __name__ == "__main__":
    transform()