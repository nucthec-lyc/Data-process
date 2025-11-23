import os
from xml.etree import ElementTree as ET
ENCODE_METHOD = 'utf-8'


def verify_xml_content(xml_dir):
    xml_list = os.listdir(xml_dir)
    for xml_file in xml_list:
        if xml_file.endswith("xml"):
            print(xml_file)
            tree = ET.parse(xml_dir+xml_file)
            root = tree.getroot()
            size = root.find('size')
            tmp = size.find('width').text
            size.find('width').text =str(size.find('height').text)
            size.find('height').text = str(tmp)
            tree.write(xml_dir + xml_file)

if __name__ == "__main__":

    xml_dir = r'/home/liuyongchun/data/ccr_data/VOCdevkit2007/VOC2007/test_verify_xml_content/'
    verify_xml_content(xml_dir)