
from __future__ import division
import os
import cv2
import xml.etree.ElementTree as ET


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
    # ImgPath = '/home/liuyongchun/liuyongchun/darknet-master/VOCdevkit_firststage_dongjiang_0529/VOC2007/JPEGImages/'
    AnnoPath = '/home/liuyongchun/data/qianfeng/'
    # AnnoPath = '/home/liuyongchun/liuyongchun/darknet-master/VOCdevkit_firststage_dongjiang_0529_gray/VOC2007/Annotations/'
    # ProcessedPath = '/home/liuyongchun/liuyongchun/darknet-master/Crop_region_enose_0619_rgb/'
    xmllist = get_list_xml(AnnoPath)
    count = 0
    # imagelist = os.listdir(ImgPath)
    for xml in xmllist:
        xml_pre, ext = os.path.splitext(xml)
        xmlfile = AnnoPath + xml
        # xmlfile =  image_pre + '.xml'
        xml_file = open(xmlfile, encoding='utf-8')
        tree = ET.parse(xml_file)
        root = tree.getroot()
        size = root.find('size')
        width = int(size.find('width').text)
        height = int(size.find('height').text)
        # savepath = ProcessedPath + xml_pre
        #count = 0
        for ob in root.findall('object'):
            for need_change_name in ob.findall('name'):
                if (need_change_name.text == 'qiangfeng'):
                    need_change_name.text = 'qianfeng'
                    tree.write(xmlfile,encoding='utf-8')
                else:
                    pass
        count += 1
                # if (crop_img):
        print(count)

