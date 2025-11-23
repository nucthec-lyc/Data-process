# -*- coding:utf-8 -*-
import cv2
# import ipdb
import os
def transform():
    # img_src = r'/home/liuyongchun/liuyongchun/darknet-master/VOCdevkit/VOC2007/JPEGImages_rgb'
    img_src = r'/home/liuyongchun/liuyongchun/darknet-master/VOCdevkit/VOC2007/JPEGImages_rgb'
    img_dst = r'/home/liuyongchun/liuyongchun/darknet-master/VOCdevkit/VOC2007/JPEGImages'
    img_files = os.listdir(img_src)
    for count, img_file in enumerate(img_files):
        if img_file[-3:]!= 'jpg'and img_file[-4:]!= 'jpeg' :
            continue
        img = cv2.imread(img_src + '/' + img_file)

    # img = cv2.imread(img_src + '2020-05-06-14-50-24-053.jpg')
        gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        cv2.imwrite(img_dst + '/' +img_file,gray)
        print('\rprogress bar :  {:.2f}%   '.format(count * 100 / len(img_files)))

if __name__ == "__main__":
    transform()