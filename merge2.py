import os
import cv2
import numpy as np
from nuctech_physical_tip import tip_impl
import time
from rewrite_label import rewrite_label
def Merge(img_src,img_file,img_dst,img_random_pick,sample,xml_src,xml_dst):

    # img_dst = cv2.imread('a.png').astype(np.float32)
    # b = cv2.imread('b.png').astype(np.float32)

    img_merged = np.ones(img_src.shape)

    # start = time.time()
    # for t in range(10):
    for i in range(3):
        img_merged[:, :, i] = tip_impl(img_src[:, :, i,], img_random_pick[:, :, i], mode='low',
                                 fit_curve=False)
    # print('time cost {}'.format((time.time() - start) / 10))

    # c = (c.astype(np.float32) / 236 * 255).astype(np.uint8)
    # c = np.concatenate([a, c, b], axis=1)
    cv2.imwrite(os.path.join(img_dst, img_file[:-4] + '_4.png'), img_merged)
    rewrite_label('merge', xml_src + '/' + img_file[:-4] + '.xml', xml_dst + '/' + img_file[:-4] + '_4.xml',None,
                   xml_src + '/' +sample[:-4]+'.xml')
    # cv2.imwrite('tip.png', c)