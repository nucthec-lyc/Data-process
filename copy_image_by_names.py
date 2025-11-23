import os
import sys
import shutil

new_image_folder = '/home/liuyongchun/data/dgm_data_ori'
dir_path = '/home/liuyongchun/data_qingdao'
substr_path = '/home/liuyongchun/data/dgm_data'

def getFileList(path):
    all_files = []
    list = os.listdir(path)
    for i in range(0,len(list)):
        cur_path = os.path.join(path,list[i])
        if os.path.isdir(cur_path):
            all_files.extend(getFileList(cur_path))
        else:
            all_files.append(cur_path)
    return all_files

def copy_image_by_name(subStr,filenames_set):
    for fileNAME in filenames_set:
        dir ,strfile = os.path.split(fileNAME)
        if strfile.find(subStr)>=0:
            oldname = fileNAME
            newname = new_image_folder+'/'+strfile
            shutil.copy(oldname,newname)
            print('copy over')

if __name__=='__main__':
    IsExists = os.path.exists('/home/liuyongchun/data/door_data_ori')
    if not IsExists:
        os.mkdir('/home/liuyongchun/data/door_data_ori')
    else:
        print('dir is exist!')
    filenames_set = getFileList(dir_path)
    # substr = 'XXX'
    substr_img_files = os.listdir(substr_path)
    for count, img_file in enumerate(substr_img_files):
        if img_file[-3:] != 'jpg':
            continue
        substr = img_file[:6]
        copy_image_by_name(substr,filenames_set)
