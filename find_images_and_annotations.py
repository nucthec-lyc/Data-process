from PIL import Image
import os
import sys
from shutil import copy
osp = os.path

from xml.etree import ElementTree as ET

ENCODE_METHOD = 'utf-8'

src_jpeg_folder = "/home/liuyongchun/liuyongchun/xrayfouth_dataset/JPEGImages"
# src_jpeg_folder = "/home/liuyongchun/liuyongchun/xray_eval/liuyongchun_test/JPEGImages"
tar_jpeg_folder = "/home/liuyongchun/liuyongchun/xrayfouth_dataset/copyed_sus/JPEGImages"
# tar_jpeg_folder = "/home/liuyongchun/liuyongchun/xray_eval/liuyongchun_test/test_JPEGImages"
src_ann_folder = "/home/liuyongchun/liuyongchun/xrayfouth_dataset/Annotations"
# src_ann_folder = "/home/liuyongchun/liuyongchun/xray_eval/liuyongchun_test/Annotations"
tar_ann_folder = "/home/liuyongchun/liuyongchun/xrayfouth_dataset/copyed_sus/Annotations"

def find_images_and_annotations():
    img_files = os.listdir(src_jpeg_folder)
    i = 0
    for count,img_file in enumerate(img_files):
        if img_file[-3:]!= 'png':
            continue
        # img = Image.open(os.path.join(src_jpeg_folder,img_file))
        print(img_file)
        tree_src = ET.parse(os.path.join(src_ann_folder,img_file[:-4]+'.xml'))
        root_src = tree_src.getroot()
        ObjectSet_src = root_src.findall('object')
        for Object in ObjectSet_src:
            ObjName = Object.find('name').text
            if ObjName == 'straightknife' or ObjName == 'scissors' or ObjName == 'wallpaperknife' or ObjName =='jackknife'\
                    or ObjName=='kitchenknife' or ObjName =='blacknaillighter' or ObjName == 'spray':
            # if ObjName == 'straightknife':
                # img.save(os.path.join(tar_jpeg_folder,img_file),'PNG')
                copy(os.path.join(src_jpeg_folder, img_file), tar_jpeg_folder)
                copy(os.path.join(src_ann_folder,img_file[:-4]+'.xml'),tar_ann_folder)
                i = count
                break
            else:
                continue
        continue
    print("finish! count is:",i)

if __name__ == "__main__":
    find_images_and_annotations()