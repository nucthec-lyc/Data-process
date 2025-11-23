# -*- coding:utf-8 -*-
import cv2
import os
import numpy as np
from xml_conbine import combine_xmls
# 重写label的xml文件
# 输入输出均是是单个文件名的绝对路径
def rewrite_label(flag, xml_src_, xml_dst_, M=None,sample=None):
    if flag in ['hsv', 'noise', 'blur']:
        os.system('cp -r {} {}'.format(xml_src_, xml_dst_))
    if flag == 'lr_flip':
        with open(xml_dst_, 'w',encoding='utf-8') as fw:
            w, _, coor = read_xml(xml_src_)
            with open(xml_src_, 'r',encoding='utf-8') as fr:
                contents = fr.read()
                objects = contents.split('<object>')
                _contents = objects.pop(0)

                for i, object in enumerate(objects):  # 物体数和coor的坐标对数匹配
                    x_flip = []
                    x_flip.append(str(w - coor[i][0]))
                    x_flip.append(str(w - coor[i][2]))
                    x_flip.append(str(w - coor[i][4]))
                    x_flip.append(str(w - coor[i][6]))
                    object = object[: object.find('<xmin>') + 6] + min(x_flip) + object[object.find('</xmin>'):]
                    object = object[: object.find('<xmax>') + 6] + max(x_flip) + object[object.find('</xmax>'):]
                    # object = object[: object.find('<x2>') + 4] + str(w - coor[i][4]) + object[object.find('</x2>'):]
                    # object = object[: object.find('<x3>') + 4] + str(w - coor[i][6]) + object[object.find('</x3>'):]
                    _contents = _contents + '<object>' + object
                fw.write(_contents)
    if flag == 'ud_flip':
        with open(xml_dst_, 'w') as fw:
            _, h, coor = read_xml(xml_src_)
            with open(xml_src_, 'r') as fr:
                contents = fr.read()
                objects = contents.split('<object>')
                _contents = objects.pop(0)
                for i, object in enumerate(objects):
                    y_flip = []
                    x_flip = []
                    x_flip.append(str(coor[i][0]))
                    x_flip.append(str(coor[i][2]))
                    x_flip.append(str(coor[i][4]))
                    x_flip.append(str(coor[i][6]))
                    y_flip.append(str(h-coor[i][1]))
                    y_flip.append(str(h-coor[i][3]))
                    y_flip.append(str(h-coor[i][5]))
                    y_flip.append(str(h-coor[i][7]))

                    object = object[: object.find('<xmin>') + 6] + min(x_flip) + object[object.find('</xmin>'):]
                    object = object[: object.find('<ymin>') + 6] + min(y_flip) + object[object.find('</ymin>'):]
                    object = object[: object.find('<xmax>') + 6] + max(x_flip) + object[object.find('</xmax>'):]
                    object = object[: object.find('<ymax>') + 6] + max(y_flip) + object[object.find('</ymax>'):]

                    _contents = _contents + '<object>' + object
                fw.write(_contents)
    if flag in ['rot_scale', 'affine']:
        with open(xml_dst_, 'w') as fw:
            w, h, coors = read_xml(xml_src_)
            rotated_coors = []  # 每个元素一个物体，内嵌四对处理后的xy tuple坐标
            for coor in coors:
                xs = coor[::2]  # 切片索引出x
                ys = coor[1::2]
                rotated_coor_x = []  # 存放当前物体旋转后的x坐标
                rotated_coor_y = []  # 存放当前物体旋转后的y坐标
                rotated_coor=[] #存放当前物体旋转后的左上和右下坐标
                for xy in zip(xs, ys):
                    # ipdb.set_trace()
                    rotx, roty = cal_rot_box(xy[0], xy[1], M)
                    rotated_coor_x.append(int(rotx))
                    rotated_coor_y.append(int(roty))
                rotated_coor_xmin = min(rotated_coor_x)
                rotated_coor_xmax = max(rotated_coor_x)
                rotated_coor_ymin = min(rotated_coor_y)
                rotated_coor_ymax = max(rotated_coor_y)
                rotated_coor.append((int(rotated_coor_xmin), int(rotated_coor_ymin)))
                rotated_coor.append((int(rotated_coor_xmax), int(rotated_coor_ymax)))
                rotated_coors.append(rotated_coor)  # 逐个物体地添加

            with open(xml_src_, 'r') as fr:
                contents = fr.read()
                objects = contents.split('<object>')
                _contents = objects.pop(0)
                for i, object in enumerate(objects):
                    # print(rotated_coors[i])
                    object = object[: object.find('<xmin>') + 6] + str(rotated_coors[i][0][0]) + object[
                                                                                               object.find('</xmin>'):]
                    object = object[: object.find('<ymin>') + 6] + str(rotated_coors[i][0][1]) + object[
                                                                                               object.find('</ymin>'):]
                    object = object[: object.find('<xmax>') + 6] + str(rotated_coors[i][1][0]) + object[
                                                                                               object.find('</xmax>'):]
                    object = object[: object.find('<ymax>') + 6] + str(rotated_coors[i][1][1]) + object[
                                                                                               object.find('</ymax>'):]

                    _contents = _contents + '<object>' + object
                fw.write(_contents)
            # 计算旋转后的box角点坐标
    if flag=='merge':
        combine_xmls(xml_src_,xml_dst_,sample)
def cal_rot_box(x, y, M):
    rot_x = x * M[0][0] + y * M[0][1] + M[0][2]
    rot_y = x * M[1][0] + y * M[1][1] + M[1][2]
    return rot_x, rot_y
# 功能：读取xml文件返回坐标和宽高信息（这里以四个点8坐标为例，可自定义修改）
# 传入：单个xml文件路径
# 返回：图像w,h，坐标信息(一维array，每个元素是包含八个坐标信息的list)------以后可根据自己需要自定义修改
# 注意：读取的是字符串形式，全部转化为int型返回，便于后续处理
def read_xml(xml_path):
    with open(xml_path, 'r',encoding='utf-8') as f:
        contents = f.read()
        objects = contents.split('<object>')  # 注意分割之后'<object>'就没了，后面write要补上
        num = len(objects) - 1  # 第一个是信息头
        assert num > 0, 'No object found in ' + xml_path
        coor = []
        w = objects[0][objects[0].find('<width>') + 7: objects[0].find('</width>')]
        h = objects[0][objects[0].find('<height>') + 8: objects[0].find('</height>')]
        objects.pop(0)
        for object in objects:
            x0 = object[object.find('<xmin>') + 6: object.find('</xmin>')]
            y0 = object[object.find('<ymin>') + 6: object.find('</ymin>')]
            x1 = object[object.find('<xmax>') + 6: object.find('</xmax>')]
            y1 = object[object.find('<ymin>') + 6: object.find('</ymin>')]
            x2 = object[object.find('<xmax>') + 6: object.find('</xmax>')]
            y2 = object[object.find('<ymax>') + 6: object.find('</ymax>')]
            x3 = object[object.find('<xmin>') + 6: object.find('</xmin>')]
            y3 = object[object.find('<ymax>') + 6: object.find('</ymax>')]
            coor.append(np.array(
                [int(x0), int(y0), int(x1), int(y1), int(x2), int(y2), int(x3), int(y3)]))  # 注意每个array元素是一组八个坐标
        return int(w), int(h), coor