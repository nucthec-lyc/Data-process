
from __future__ import division
import os
import cv2
import xml.etree.ElementTree as ET


def get_list_jpg(jpg_path):
    """
    :param jpg_path:  direction of jpg file, not file name
    :return:  jpg_list
    """
    jpg_list = []
    for rt, dirs, files in os.walk(jpg_path):
        for _file in files:
            if '.jpg' in _file:
                jpg_list.append( _file)
    return jpg_list

def get_list_xml(xml_path):
    """
    :param xml_path:  direction of xml file, not file name
    :return:  xml_list
    """
    xml_list = []
    count_xml = 0
    for rt, dirs, files in os.walk(xml_path):
        for _file in files:
            if '.xml' in _file:
                xml_list.append( _file)
                count_xml = count_xml + 1
    print('count_xml:{}'.format(count_xml))
    return xml_list

if __name__ == '__main__':
    ImgPath = '/home/liuyongchun/liuyongchun/darknet-master/VOCdevkit_firststage_dongjiang_0529/VOC2007/JPEGImages/'
    AnnoPath = '/home/liuyongchun/liuyongchun/darknet-master/VOCdevkit_firststage_dongjiang_0529_gray/VOC2007/Annotations/'
    ProcessedPath = '/home/liuyongchun/liuyongchun/darknet-master/Crop_region_enose_0619_rgb/'
    xmllist = get_list_xml(AnnoPath)
    count = 0
    # imagelist = os.listdir(ImgPath)
    for xml in xmllist:
        xml_pre, ext = os.path.splitext(xml)
        imgfile = ImgPath + xml_pre + '.jpg'
        xmlfile = AnnoPath + xml
        # xmlfile =  image_pre + '.xml'
        img = cv2.imread(imgfile)
        xml_file = open(xmlfile, encoding='utf-8')
        tree = ET.parse(xml_file)
        root = tree.getroot()
        size = root.find('size')
        width = int(size.find('width').text)
        height = int(size.find('height').text)
        savepath = ProcessedPath + xml_pre
        #count = 0
        for ob in root.findall('object'):
            xmlbox = ob.find('bndbox')
            if int(xmlbox.find('xmin').text) >= 0 and int(xmlbox.find('xmax').text) <= width and int(
                    xmlbox.find('ymin').text) >= 0 and int(xmlbox.find('ymax').text) <= height \
                    and int(xmlbox.find('xmin').text) < int(xmlbox.find('xmax').text) and int(
                xmlbox.find('ymin').text) < int(xmlbox.find('ymax').text):
                box_left = int(xmlbox.find('xmin').text)
                box_top = int(xmlbox.find('ymin').text)
                box_right = int(xmlbox.find('xmax').text)
                box_bottom = int(xmlbox.find('ymax').text)
                crop_img = img[box_top:box_bottom, box_left:box_right]
                count += 1
                # if (crop_img):
                print(count)
                cv2.imwrite(savepath +'.jpg',crop_img)

