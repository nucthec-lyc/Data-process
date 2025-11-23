from PIL import Image
import os
from croped_xml import croped_xml

src_jpeg_folder = "/home/liuyongchun/liuyongchun/xray_eval_220/copy/JPEGImages"
# src_jpeg_folder = "/home/liuyongchun/liuyongchun/xray_eval/liuyongchun_test/JPEGImages"
tar_jpeg_folder = "/home/liuyongchun/liuyongchun/xray_eval_220/liuyongchun_croped_bottom/JPEGImages"
# tar_jpeg_folder = "/home/liuyongchun/liuyongchun/xray_eval/liuyongchun_test/test_JPEGImages"
src_ann_folder = "/home/liuyongchun/liuyongchun/xray_eval_220/copy/Annotations"
# src_ann_folder = "/home/liuyongchun/liuyongchun/xray_eval/liuyongchun_test/Annotations"
tar_ann_folder = "/home/liuyongchun/liuyongchun/xray_eval_220/liuyongchun_croped_bottom/Annotations"
# tar_ann_folder = "/home/liuyongchun/liuyongchun/xray_eval/liuyongchun_test/test_Annotations"
# backup_folder = "/home/liuyongchun/liuyongchun/xray_eval/croped_backup"


def isCrust(pix):
    return sum(pix) < 765


def hCheck(img, y, step=1):
    count = 0
    width = img.size[0]
    for x in range(0, width, step):
        if isCrust(img.getpixel((x, y))):
            count += 1
        # if count > width / step / 2:
        if count > 1:
            return True
    return False


def vCheck(img, x, step=1):
    count = 0
    height = img.size[1]
    for y in range(0, height, step):
        if isCrust(img.getpixel((x, y))):
            count += 1
        # if count > height / step / 2:
        if count > 1:
            return True
    return False


def boundaryFinder_left(img, width, checker):
    x = 0
    if checker(img, x):
        return x
    for x in range(width-1):
        # x = x + 3     #stride = 3
        if checker(img, x):
            return x
    print("this image with on object!")
    return
def boundaryFinder_right(img,width, checker):
    x = width - 1
    if checker(img, x):
        return x
    for x in range(width-1,-1,-1):
        # x = x - 3     #stride = 3
        if checker(img, x):
            return x
    print("this image with on object!")
    return
def boundaryFinder_top(img, height, checker):
    y = 0
    if checker(img, y):
        return y
    for y in range(height-1):
        # x = x - 3     #stride = 3
        if checker(img, y):
            return y
    print("this image with on object!")
    return
def boundaryFinder_bottom(img, height, checker):
    y = height - 1
    if checker(img, y):
        return y
    for y in range(height-1,-1,-1):
        # x = x - 3     #stride = 3
        if checker(img, y):
            return y
    print("this image with on object!")
    return

def handleImage(filename, tar_jpeg_folder,tar_ann_folder):
    img = Image.open(os.path.join(src_jpeg_folder, filename))
    if img.mode != "RGB":
        img = img.convert("RGB")
    width, height = img.size

    # left = boundaryFinder_left(img, width, vCheck)
    # right = boundaryFinder_right(img, width , vCheck)
    # top = boundaryFinder_top(img, height, hCheck)
    top = 0
    left = 0
    right = width - 1
    bottom = boundaryFinder_bottom(img, height, hCheck)
    # if not(left!=None and right!=None and top!=None and bottom!=None) :
    if not ( bottom != None):
        return None
    rect = (top, left, width-1, bottom)
    print(rect)
    region = img.crop(rect)
    region.save(os.path.join(tar_jpeg_folder, filename), 'PNG')
    croped_xml(os.path.join(src_ann_folder, filename[:-4]+'.xml'), os.path.join(tar_ann_folder, filename[:-4]+'.xml'), top, bottom, left, right)
    pass


def folderCheck(foldername):
    if foldername:
        if not os.path.exists(foldername):
            os.mkdir(foldername)
            print("Info: Folder \"%s\" created" % foldername)
        elif not os.path.isdir(foldername):
            print("Error: Folder \"%s\" conflict" % foldername)
            return False
    return True
    pass


def main():
    if folderCheck(tar_jpeg_folder) and folderCheck(src_jpeg_folder) :
        for filename in os.listdir(src_jpeg_folder):
            if filename.split('.')[-1].upper() in ("JPG", "JPEG", "PNG", "BMP", "GIF"):
                print(filename)
                if not(handleImage(filename, tar_jpeg_folder,tar_ann_folder)):
                    continue
                # os.rename(os.path.join(src_jpeg_folder, filename), os.path.join(backup_folder, filename))
                # os.rename(os.path.join(src_ann_folder, filename[:-4]+'.xml'), os.path.join(backup_folder, filename[:-4] + '.xml'))
        pass


if __name__ == '__main__':
    main()
    # handleImage('Screenshot_2013-10-13-21-55-14.png','')
