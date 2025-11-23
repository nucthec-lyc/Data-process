from PIL import Image
import os
import cv2
import random
import numpy as np
from xml.etree import ElementTree as ET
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
def blend_two_images_backup(img1_path, img2_path):
    img1 = Image.open(img1_path)
    img1 = img1.convert('RGB')

    img2 = Image.open(img2_path)
    img2 = img2.convert('RGB')

    # width = random.randint(10, 60)
    # height = random.randint(10, 50)
    # width = img2.width
    # height = img2.height
    width = 100
    height = 100
    left = random.randint(200, 700)
    top = random.randint(145, 150)
    # print left, top

    patch = img2.resize((width, height))
    box = (left, top, left + width, top + height)  # (left, upper, right, lower)
    temp_img = img1.crop(box)

    img_blend = Image.blend(temp_img, patch, 0.5)  # 0.2-0.5
    img1.paste(img_blend, box)
    return img1, box

def blend_two_images(image_dir,patches_dir,img_dst_dir,xml_dst_dir):
    img_files = os.listdir(image_dir)
    patch_files = os.listdir(patches_dir)
    width = 100
    height = 100
    for count, img_file in enumerate(img_files):
        if img_file[-3:] != 'jpg':
            continue
        picknumber = 1
        sample = random.sample(patch_files,picknumber)
        if str(sample[0])[-3:]!='jpg':
            continue
        # print(img_file)
        print(img_file)
        print(str(sample[0]))
        image_path = image_dir+ '/' + img_file
        patch_path = patches_dir+ '/'+ str(sample[0])
        img_dst_path = img_dst_dir+ '/' + img_file
        src = cv2.imread(image_path)
        # img1 = img1.convert('RGB')
        print(patch_path)
        img_random_pick_patch = cv2.imread(patch_path)
        img_random_pick_patch = cv2.resize(img_random_pick_patch,(width,height))
        if img_random_pick_patch.shape[2]==1:
            img_tmp = np.expand_dims(img_random_pick_patch,axis=2)
            img_random_pick_patch = np.concatenate((img_tmp,img_tmp,img_tmp),axis=-1)
        # patch_mask = 255*np.ones(img_random_pick_patch.shape, img_random_pick_patch.dtype)

        src1_mask = img_random_pick_patch.copy()
        src1_mask = cv2.cvtColor(src1_mask, cv2.COLOR_BGR2GRAY)
        src1_mask.fill(0)

        # define polygon around region
        poly = np.array([[img_random_pick_patch.shape[1] / 2, 0], [0, img_random_pick_patch.shape[0] / 2],
                         [img_random_pick_patch.shape[1] / 2, img_random_pick_patch.shape[0]],
                         [img_random_pick_patch.shape[1], img_random_pick_patch.shape[0] / 2]], np.int32)

        # fill polygon in mask
        _ = cv2.fillPoly(src1_mask, [poly], 255)
        src_hei,src_wid,src_c = src.shape
        ran_pick_wid,ran_pick_hei,ran_pich_c = img_random_pick_patch.shape
        left = random.randint(int(src_wid/2)-300, int(src_wid/2)+300)
        top = random.randint(int(src_hei/2)-50, int(src_hei/2)+50)

        # create region of interest
        roi = src[top:top+np.max(poly[:, 1]),left:left+np.max(poly[:, 0])]
        # cv2.imwrite("roi.jpg", roi)
        mask = src1_mask[np.min(poly[:, 1]):np.max(poly[:, 1]), np.min(poly[:, 0]):np.max(poly[:, 0])]
        # cv2.imwrite("mask.jpg", mask)
        mask_inv = cv2.bitwise_not(mask)
        # cv2.imwrite("mask_inv.jpg", mask_inv)
        img1_bg = cv2.bitwise_and(roi, roi, mask=mask_inv)
        # cv2.imwrite("img1_bg.jpg", img1_bg)
        src1_cut = img_random_pick_patch[np.min(poly[:, 1]):np.max(poly[:, 1]), np.min(poly[:, 0]):np.max(poly[:, 0])]
        # cv2.imwrite("src1_cut.jpg", src1_cut)
        img2_fg = cv2.bitwise_and(src1_cut, src1_cut, mask=mask)
        # cv2.imwrite("img2_fg.jpg", img2_fg)
        # Put logo in ROI and modify the main image
        dst = cv2.add(img1_bg, img2_fg)
        # cv2.imwrite("dst.jpg", dst)
        src2_final = src.copy()
        # cv2.imwrite("src2_final.jpg", src2_final)
        # src2_final[np.min(poly[:, 1]):np.max(poly[:, 1]), np.min(poly[:, 0]):np.max(poly[:, 0])] = dst
        src2_final[top:top+np.max(poly[:, 1]),left:left+np.max(poly[:, 0])] = dst
        # cv2.imwrite("result_final.jpg", src2_final)
        cv2.imwrite(img_dst_path , src2_final)
        box = (left,top,left+np.max(poly[:,0]),top+np.max(poly[:, 1]))
        label = str("danger_goods_")+ str(sample[0])[:-4]
        xml_dst_path = xml_dst_dir + '/' + img_file[:-4] + '.xml'
        get_pascal_voc_annotations(box,label,img_file,image_path,src_wid,src_hei,src_c,xml_dst_path)
        # box = ()

def get_pascal_voc_annotations(boxes, labels,file_name,path,width,height,depth,xml_dst):
    """
    :param bbox:  predicted bbox
    :param label:  predicted bbox
    :param jpg_file:
    :param xml_dir:  if  not defined,  xml_dir is ' dir_name(jpg_file)/ ../Annotations'
    :return:
    """
    tree = create_xml_tree(file_name,path,width,height,depth)
    write_object_massage(boxes, labels, tree, xml_dst)

def write_object_massage(bboxes,labels,tree, xml_dst):
    # xml_dir = osp.dirname(xml_file)
    # if not osp.exists(xml_dir):
    #     os.makedirs(xml_dir)
    # # tree = ET.parse(xml_file)
    root = tree.getroot()
    n_object = add_one_node_str(root, 'object')
    n_name = add_one_node_str(n_object, 'name', str(labels))
    n_pose = add_one_node_str(n_object, 'pose', 'Unspecified')
    # 是否被截断（0表示完整）
    n_truncated = add_one_node_str(n_object, 'truncated', '0')
    # 目标是否难以识别（0表示容易识别）
    n_difficult = add_one_node_str(n_object, 'difficult', '0')
    n_bndbox = add_one_node_str(n_object, 'bndbox')
    b_xmin = add_one_node_str(n_bndbox, 'xmin', str(int(bboxes[0])))
    b_ymin = add_one_node_str(n_bndbox, 'ymin', str(int(bboxes[1])))
    b_xmax = add_one_node_str(n_bndbox, 'xmax', str(int(bboxes[2])))
    b_ymax = add_one_node_str(n_bndbox, 'ymax', str(int(bboxes[3])))
        # tree.write(xml_file)
    save_pretty_xml(root, xml_dst)

def save_pretty_xml(root,xml_file):
    out_file = None
    out_file = codecs.open(xml_file, 'w', encoding=ENCODE_METHOD)
    prettifyResult = prettify(root)
    out_file.write(prettifyResult.decode('utf8'))
    out_file.close()

def prettify(elem):
    """
        Return a pretty-printed XML string for the Element.
    """
    rough_string = ET.tostring(elem, 'utf8')
    root = etree.fromstring(rough_string)
    return etree.tostring(root, pretty_print=True, encoding=ENCODE_METHOD).replace("  ".encode(), "\t".encode())
def create_xml_tree(file_name,path,width,height,depth):
    root = ET.Element("annotation")
    # 创建子节点
    n_filename = add_one_node_str(root, 'filename', file_name)
    n_path = add_one_node_str(root, 'path', path)
    # 图像尺寸（长宽以及通道数）
    n_size = add_one_node_str(root, 'size')
    n_width = add_one_node_str(n_size, 'width', str(width))
    n_height = add_one_node_str(n_size, 'height', str(height))
    n_depth = add_one_node_str(n_size, 'depth', str(depth))
    tree = ET.ElementTree(root)
    return tree


def prettify(elem):
    """
        Return a pretty-printed XML string for the Element.
    """
    rough_string = ET.tostring(elem, 'utf8')
    root = etree.fromstring(rough_string)
    return etree.tostring(root, pretty_print=True, encoding=ENCODE_METHOD).replace("  ".encode(), "\t".encode())


if __name__ == "__main__":
    # src_image_path = '/home/liuyongchun/data/Imagetest/2009-01-05-09-21-26-005.jpg'
    # for_blend_patch = '/home/liuyongchun/data/Imagetest/43.png'
    # image_blended ,box_blend = blend_two_images(src_image_path,for_blend_patch)
    # image_blended.save("/home/liuyongchun/data/Imagetest/blended_image.jpg")
    img_src = r'/home/liuyongchun/data/ccr_data/VOCdevkit2007/VOC2007/JPEGImages_ori'
    patch_src = r'/home/liuyongchun/data/ccr_data/VOCdevkit2007/VOC2007/patch'
    # img_src = r'/home/liuyongchun/data/ccr_data/VOCdevkit2007/VOC2007/00'
    # patch_src = r'/home/liuyongchun/data/ccr_data/VOCdevkit2007/VOC2007/000'
    img_dst = r'/home/liuyongchun/data/ccr_data/VOCdevkit2007/VOC2007/JPEGImages_blended'
    xml_dst = r'/home/liuyongchun/data/ccr_data/VOCdevkit2007/VOC2007/Annotations_blended'
    blend_two_images(img_src,patch_src,img_dst,xml_dst)