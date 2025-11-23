from PIL import Image
import os
import sys
osp = os.path
# import re
from xml.etree import ElementTree as ET
from xml.dom.minidom import Document, parse
from lxml import etree
import codecs
ENCODE_METHOD = 'utf-8'

def add_one_node_str(father,node_name,node_txt=None):
    node = ET.SubElement(father, node_name)
    if node_txt == None:
        pass
    else:
        node.text = node_txt
    return node
# def create_xml_tree(jpg_file, xml_path='default'):
def create_xml_tree(xml_src):
    tree_src = ET.parse(xml_src)
    root_src = tree_src.getroot()
    dst_xml_filename = root_src.find('filename').text
    size = root_src.find('size')
    w = size.find('width').text
    h = size.find('height').text
    n =size.find('depth').text

    # 创建根节点
    root = ET.Element("annotation")
    # 创建子节点
    n_filename = add_one_node_str(root, 'filename', dst_xml_filename)

    # 图像尺寸（长宽以及通道数）
    n_size = add_one_node_str(root, 'size')
    n_width = add_one_node_str(n_size, 'width', str(w))
    n_height = add_one_node_str(n_size, 'height', str(h))
    n_depth = add_one_node_str(n_size, 'depth', str(n))
    tree = ET.ElementTree(root)
    # tree.write(xml_file, encoding='utf-8', short_empty_elements=False)
    return tree

def get_pascal_voc_annotations(bboxes, labels, xml_src, xml_dst):
    """
    :param bbox:  predicted bbox
    :param label:  predicted bbox
    :param jpg_file:
    :param xml_dir:  if  not defined,  xml_dir is ' dir_name(jpg_file)/ ../Annotations'
    :return:
    """
    tree = create_xml_tree(xml_src)
    write_object_massage(bboxes, labels, tree, xml_dst)

def write_object_massage(bboxes,labels,tree, xml_dst):
    # xml_dir = osp.dirname(xml_file)
    # if not osp.exists(xml_dir):
    #     os.makedirs(xml_dir)
    # # tree = ET.parse(xml_file)
    root = tree.getroot()
    for bbox, label in zip(bboxes, labels):
        n_object = add_one_node_str(root, 'object')
        n_name = add_one_node_str(n_object, 'name', str(label))
        n_pose = add_one_node_str(n_object, 'pose', 'Unspecified')
        # 是否被截断（0表示完整）
        n_truncated = add_one_node_str(n_object, 'truncated', '0')
        # 目标是否难以识别（0表示容易识别）
        n_difficult = add_one_node_str(n_object, 'difficult', '0')
        n_bndbox = add_one_node_str(n_object, 'bndbox')
        b_xmin = add_one_node_str(n_bndbox, 'xmin', str(int(bbox[0])))
        b_ymin = add_one_node_str(n_bndbox, 'ymin', str(int(bbox[1])))
        b_xmax = add_one_node_str(n_bndbox, 'xmax', str(int(bbox[2])))
        b_ymax = add_one_node_str(n_bndbox, 'ymax', str(int(bbox[3])))
        # tree.write(xml_file)
    save_pretty_xml(root, xml_dst)
def prettify(elem):
    """
        Return a pretty-printed XML string for the Element.
    """
    rough_string = ET.tostring(elem, 'utf8')
    root = etree.fromstring(rough_string)
    return etree.tostring(root, pretty_print=True, encoding=ENCODE_METHOD).replace("  ".encode(), "\t".encode())

def save_pretty_xml(root,xml_file):
    out_file = None
    out_file = codecs.open(xml_file, 'w', encoding=ENCODE_METHOD)
    prettifyResult = prettify(root)
    out_file.write(prettifyResult.decode('utf8'))
    out_file.close()

def combine_xmls(src_xml,dst_xml,sample_xml):
    tree_src = ET.parse(src_xml)
    root_src = tree_src.getroot()
    # dst_xml_filename = root_src.find('filename').text
    ObjectSet_src = root_src.findall('object')
    labels_src = []
    bboxes_src = []
    for Object in ObjectSet_src:
        box = []
        ObjName = Object.find('name').text
        BndBox = Object.find('bndbox')
        x1 = int(BndBox.find('xmin').text)
        y1 = int(BndBox.find('ymin').text)
        x2 = int(BndBox.find('xmax').text)
        y2 = int(BndBox.find('ymax').text)
        labels_src.append(ObjName)
        box.append(x1)
        box.append(y1)
        box.append(x2)
        box.append(y2)
        bboxes_src.append(box)
    tree_sample = ET.parse(sample_xml)
    root_sample = tree_sample.getroot()
    ObjectSet_sample = root_sample.findall('object')
    labels_sample = []
    bboxes_sample = []
    for Object in ObjectSet_sample:
        box = []
        ObjName = Object.find('name').text
        BndBox = Object.find('bndbox')
        x1 = int(BndBox.find('xmin').text)
        y1 = int(BndBox.find('ymin').text)
        x2 = int(BndBox.find('xmax').text)
        y2 = int(BndBox.find('ymax').text)
        labels_sample.append(ObjName)
        box.append(x1)
        box.append(y1)
        box.append(x2)
        box.append(y2)
        bboxes_sample.append(box)
    bboxes = bboxes_src + bboxes_sample
    labels = labels_src + labels_sample
    get_pascal_voc_annotations(bboxes, labels, src_xml,dst_xml)