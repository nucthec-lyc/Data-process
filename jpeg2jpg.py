from PIL import Image
import os
import sys
from shutil import copy
osp = os.path

from xml.etree import ElementTree as ET

ENCODE_METHOD = 'utf-8'

src_jpeg_folder = "/home/liuyongchun/liuyongchun/darknet-master/VOCdevkit/VOC2007/jpeg"
tar_jpeg_folder = "/home/liuyongchun/liuyongchun/darknet-master/VOCdevkit/VOC2007/JPEGImages"

def jpeg2jpg():
    img_files = os.listdir(src_jpeg_folder)
    i = 0
    for count,img_file in enumerate(img_files):
        if img_file[-4:]!= 'jpeg':
            continue
        img = Image.open(os.path.join(src_jpeg_folder,img_file))
        print(img_file)
        img.save(os.path.join(tar_jpeg_folder, img_file[:-5]+'.jpg'))
    print("finish! count is:",count)

if __name__ == "__main__":
    jpeg2jpg()
