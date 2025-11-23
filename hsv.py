# -*- coding:utf-8 -*-
import cv2
# import ipdb
import os
import numpy as np
import random
from rewrite_label import rewrite_label
def Hsv(img,img_file,img_dst,xml_src,xml_dst):
    fraction = 0.40
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)  #色彩空间变换
    #类似于BGR，HSV的shape=(w,h,c)，其中三通道的c[0,1,2]含有h,s,v信息
    S = img_hsv[:, :, 1].astype(np.float32)
    V = img_hsv[:, :, 2].astype(np.float32)

    a = (random.random() * 2 - 1) * fraction + 1
    S *= a
    if a > 1:
        np.clip(S, a_min=0, a_max=255, out=S)

    a = (random.random() * 2 - 1) * fraction + 1
    V *= a
    if a > 1:
        np.clip(V, a_min=0, a_max=255, out=V)

    img_hsv[:, :, 1] = S.astype(np.uint8)
    img_hsv[:, :, 2] = V.astype(np.uint8)
    cv2.cvtColor(img_hsv, cv2.COLOR_HSV2BGR, dst=img)

    cv2.imwrite(os.path.join(img_dst,img_file[:-4]+'_3.jpg'), img)
    rewrite_label('hsv',xml_src+'/'+img_file[:-4]+'.xml',xml_dst+'/'+img_file[:-4]+'_3.xml')