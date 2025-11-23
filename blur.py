# -*- coding:utf-8 -*-
import cv2
# import ipdb
import os
# import numpy as np
import random
from rewrite_label import rewrite_label
# 0.5概率边缘模糊
def Blur(img, img_file, img_dst, xml_src, xml_dst):
    # if random.random() > 0.5:
    if random.random():
        img = cv2.GaussianBlur(img, (7, 7), 7)
    cv2.imwrite(os.path.join(img_dst, img_file[:-4]+'_2.png'), img)
    rewrite_label('blur', xml_src + '/' + img_file[:-4] + '.xml', xml_dst + '/' + img_file[:-4] + '_2.xml')