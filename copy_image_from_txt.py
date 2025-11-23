import os
def copy_file(src_file, dst_file):
    if not os.path.exists(src_file):
        print(src_file)
        return
    dstdir = os.path.dirname(dst_file)
    if not os.path.isdir(dstdir):
        os.makedirs(dstdir)
    if os.path.isfile(dst_file):
        return
    with open(src_file, 'rb') as f:
        tmp = f.read()
        with open(dst_file, 'wb') as f1:
            f1.write(tmp)
def copy_need_file(in_file,source_path, need_path):
    jpg_name = in_file.split('.')[0]
    base_name = os.path.basename(jpg_name)
    print(base_name)
    source_jpg_file = os.path.join(source_path,'JPEGImages', jpg_name + '.png')
    source_xml_file = os.path.join(source_path,'Annotations', jpg_name + '.xml')
    copy_file(source_jpg_file, os.path.join(need_path, base_name + '.png'))
    copy_file(source_xml_file, os.path.join(need_path, '../Annotations', base_name + '.xml'))

def test_copy_need_file1():
    data_path = r'/home/liuyongchun/liuyongchun/xrayfouth_dataset/'
    # data_path = os.path.join(r'\\10.24.5.81\Share011\home\zdc\MountWork\XRayBenchTest\reorganize_origin')
    dst_data_path = os.path.join(r'/home/liuyongchun/liuyongchun/xrayfouth_dataset/copyed_sus/')
    txt_path = os.path.join(data_path, 'ImageSets/Main/')
    traintxt = os.path.join(txt_path, 'train.txt')
    # traintxt = os.path.join(txt_path, 'test.txt')
    annotation_path = os.path.join(dst_data_path, 'Annotations')
    png_path = os.path.join(dst_data_path, 'JPEGImages')
    if not os.path.exists(annotation_path):
        os.makedirs(annotation_path)
    if not os.path.exists(png_path):
        os.makedirs(png_path)
    # os.chdir(data_path)

    with open(traintxt, 'r') as f:
        lines = f.readlines()
        print(len(lines))
        for fl in lines:
            l = fl.strip()
            p = l.find('/') + 1
            pngname = l[p:]
            # xmlf = os.path.join(data_path, 'voc_labels', pngname[:-4] + '.xml')
            copy_need_file(pngname, data_path, png_path)

if __name__ == '__main__':
    test_copy_need_file1()