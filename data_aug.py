import cv2, os
import numpy as np
import xml.etree.ElementTree as ET
import logging
import random
import copy
from tqdm import tqdm

from imgaug.augmentables.bbs import BoundingBox, BoundingBoxesOnImage
import imgaug.augmenters as iaa

def init_logger(format='%(asctime)s - %(levelname)s - %(message)s', level='INFO'):
	level_dict = {
				  'info': 		logging.INFO,
				  'warning': 	logging.WARNING,
				  'error': 		logging.ERROR,
				  'debug': 		logging.DEBUG
				 }
	try:
		_level = level_dict[level.lower()]
	except:
		raise Exception('can not support {}'.format(level))

	logging.basicConfig(format=format, level=_level)
	return logging.getLogger(__name__)
logging = init_logger()

class Mixup(object):
	def __init__(self, mode=2, alpha=1, CLASSES=None, max_shape_offset=(0, 0)):
		self.DEBUG = True
		self.alpha = alpha
		self.max_shape_offset = max_shape_offset  # h,w
		if isinstance(CLASSES, tuple):
			CLASSES = list(CLASSES)
		self.CLASSES = np.array(CLASSES)
		# why use 'i+1' see xml_style.py
		self.cat2label = {cat: i + 1 for i, cat in enumerate(self.CLASSES)}
		self.mode = mode

	def _loadtxt(self, path=None):
		res = list()
		if isinstance(path, (list, tuple)):
			for item in path:
				res.extend(self._loadtxt(item))
		else:
			with open(path, 'r') as f:
				for item in f:
					item = item.strip()
					res.append(item)
		random.shuffle(res)
		return res

	@staticmethod
	def _random_get_offset(img_shape=None, max_shape=None):
		max_h = max_shape[0]
		max_w = max_shape[1]
		img_offset_h = max_h - img_shape[0]
		img_offset_w = max_w - img_shape[1]
		img_offset_h = np.random.randint(low=0, high=img_offset_h+1, size=1)[0]
		img_offset_w = np.random.randint(low=0, high=img_offset_w+1, size=1)[0]

		return (img_offset_h, img_offset_w)

	@staticmethod
	def _light_roi(img=None, roi=None):
		# roi: top left bottom right
		roi = list(map(int, roi))
		mean = np.mean(img[roi[1]:roi[3], roi[0]:roi[2], :])  # * 0.1
		img[roi[1]:roi[3], roi[0]:roi[2], :] += 255
		img[img > 255] = 255
		return img

	def _method_0(self, info):
		if self.alpha > 0:
			lam = np.random.beta(self.alpha, self.alpha)
			if lam < 0.5:
				lam = 0.5
		else:
			lam = 1
		return lam * info['img1'].astype(np.double) + (1 - lam) * info['img2'].astype(np.double)

	@staticmethod
	def _method_1(info):
		'''
		ideal from Li Qiang:
			I_1 = I_0 * exp(-mu_1*x_1)
			I_2 = I_0 * exp(-mu_2*x_2)
		-->	I_12 = I_0 * exp(-mu_1*x_1-mu_2*x_2)
		-->	I_12 = [I_0 * exp(-mu_1*x_1) * I_0 * exp(-mu_2*x_2)] / I_0
		-->	I_12 = (I_1 * I_2) / 255
		'''
		return info['img1'].astype(np.double) * info['img2'].astype(np.double) / 255

	@staticmethod
	def _method_2(info):
		h, w = info['img1'].shape[0], info['img1'].shape[1]
		overlap = random.random()
		overlap_w = int(overlap*w)
		img1_roi = info['img1'][:, -overlap_w:].copy()
		img2_roi = info['img2'][:, :overlap_w].copy()
		mixed_roi = img1_roi.astype(np.double) * img2_roi.astype(np.double) / 255
		info['img1'][:, -overlap_w:] = mixed_roi
		info['img2'] = info['img2'][:, overlap_w:]
		offset_w = w-overlap_w
		if info['img2_bboxes'].size:
			info['img2_bboxes'][:, 0] += offset_w  # w
			info['img2_bboxes'][:, 2] += offset_w
		return np.concatenate((info['img1'], info['img2']), axis=1)

	def _method_3(self, info):
		if random.random() < 0.5:
			return self._method_1(info)
		else:
			return self._method_2(info)

	# def _method_2(self, info):
	# 	# mixup with condition
	# 	for idx, cls in enumerate(info['img1_label']):
	# 		if cls == self.CLASSES[0]:
	# 			try:
	# 				info['img2'] = self._light_roi(info['img2'], info['img2_bboxes'][idx])
	# 			except:
	# 				logging.info('--')
	#
	# 	for idx, cls in enumerate(info['img2_label']):
	# 		if cls == self.CLASSES[0]:
	# 			try:
	# 				info['img1'] = self._light_roi(info['img1'], info['img1_bboxes'][idx])
	# 			except:
	# 				logging.info('--')
	#
	# 	return self._method_1(info)

	def _mixup(self, info=None):
		# info = {img1 label: ..., img2 label: ...
		#         img1 bboxes: ..., img2 bboxes: ...}
		if self.mode == 0:
			return self._method_0(info)
		elif self.mode == 1:
			return self._method_1(info)
		elif self.mode == 2:
			return self._method_2(info)
		elif self.mode == 3:
			return self._method_3(info)
		else:
			raise Exception('can not support this mode: {}'.format(self.mode))

	def __call__(self, info):
		# info: {img1:, img2, img1 label, img1 bboxes, img2 bboxes, img2 labels}
		mixed_info = copy.deepcopy(info)
		mixed_info['aug_img'] = None

		max_h = max(info['img1'].shape[0], info['img2'].shape[0])
		max_w = max(info['img1'].shape[1], info['img2'].shape[1])
		img1_offset_shape = self._random_get_offset(img_shape=info['img1'].shape, max_shape=(max_h, max_w))
		img2_offset_shape = self._random_get_offset(img_shape=info['img2'].shape, max_shape=(max_h, max_w))

		mixed_info['img1'] = impad(info['img1'], shape=(max_h, max_w), pad_val=255,
												 offset=img1_offset_shape)
		mixed_info['img2'] = impad(info['img2'], shape=(max_h, max_w), pad_val=255,
												 offset=img2_offset_shape)
		# modify bboxes:
		if info['img1_bboxes'].size:
			mixed_info['img1_bboxes'][:, 0] += img1_offset_shape[1]
			mixed_info['img1_bboxes'][:, 2] += img1_offset_shape[1]
			mixed_info['img1_bboxes'][:, 1] += img1_offset_shape[0]
			mixed_info['img1_bboxes'][:, 3] += img1_offset_shape[0]

		if info['img2_bboxes'].size:
			mixed_info['img2_bboxes'][:, 0] += img2_offset_shape[1]  # w
			mixed_info['img2_bboxes'][:, 2] += img2_offset_shape[1]
			mixed_info['img2_bboxes'][:, 1] += img2_offset_shape[0]  # h
			mixed_info['img2_bboxes'][:, 3] += img2_offset_shape[0]

		mixed_img = self._mixup(mixed_info)
		mixed_info['aug_img'] = mixed_img
		if mixed_info['img2_bboxes'].size == 0:
			mixed_info['aug_bboxes'] = mixed_info['img1_bboxes']
			mixed_info['aug_label'] = mixed_info['img1_label']
		elif mixed_info['img1_bboxes'].size == 0:
			mixed_info['aug_bboxes'] = mixed_info['img2_bboxes']
			mixed_info['aug_label'] = mixed_info['img2_label']
		else:
			mixed_info['aug_label'] = np.concatenate((mixed_info['img1_label'], mixed_info['img2_label']))
			mixed_info['aug_bboxes'] = np.vstack((mixed_info['img1_bboxes'], mixed_info['img2_bboxes']))
		return mixed_info

class Concat(object):
	def __init__(self):
		self.DEBUG = False
	def _loadtxt(self, path=None):
		res = list()
		if isinstance(path, (list, tuple)):
			for item in path:
				res.extend(self._loadtxt(item))
		else:
			with open(path, 'r') as f:
				for item in f:
					item = item.strip()
					res.append(item)
		random.shuffle(res)
		return res

	def __call__(self, info):
		# info: {img1:, img2, img1 label, img1 bboxes, img2 bboxes, img2 labels}
		concated_info = copy.deepcopy(info)
		concated_info['aug_img'] = None

		img1 = info['img1']
		img2 = info['img2']
		max_h = max(img1.shape[0], img2.shape[0])
		max_w = max(img1.shape[1], img2.shape[1])

		img1 = impad(img1, shape=(max_h, max_w), pad_val=255)
		img2 = impad(img2, shape=(max_h, max_w), pad_val=255)

		if self.DEBUG:
			logging.info(img1.shape)
			logging.info(img2.shape)

		if random.random() < 0.5:
			concated_info['aug_img'] = np.hstack((img1, img2))
			if concated_info['img2_bboxes'].size:
				concated_info['img2_bboxes'][:, 0] += img1.shape[1]  # x1
				concated_info['img2_bboxes'][:, 2] += img1.shape[1]
				concated_info['img2_bboxes'][:, 1] += 0
				concated_info['img2_bboxes'][:, 3] += 0
		else:
			concated_info['aug_img'] = np.hstack((img2, img1))

			# modify bboxes:
			if concated_info['img1_bboxes'].size:
				concated_info['img1_bboxes'][:, 0] += img2.shape[1]  # x1
				concated_info['img1_bboxes'][:, 2] += img2.shape[1]
				concated_info['img1_bboxes'][:, 1] += 0
				concated_info['img1_bboxes'][:, 3] += 0

		if concated_info['img2_bboxes'].size == 0:
			concated_info['aug_label'] = concated_info['img1_label']
			concated_info['aug_bboxes'] = concated_info['img1_bboxes']
		elif concated_info['img1_bboxes'].size == 0:
			concated_info['aug_label'] = concated_info['img2_label']
			concated_info['aug_bboxes'] = concated_info['img2_bboxes']
		else:
			concated_info['aug_label'] = np.concatenate((concated_info['img1_label'], concated_info['img2_label']))
			concated_info['aug_bboxes'] = np.vstack((concated_info['img1_bboxes'], concated_info['img2_bboxes']))
		return concated_info

class Rotate(object):
	def __init__(self, wh_ratio=0.4, angle_range=(-10, 10)):
		self.DEBUG = False
		self.wh_ratio=wh_ratio
		self.angle_range = angle_range
	def __call__(self, info):
		# info: img1, img1_bboxes, img1_label
		max_num_obj = len(info['img1_label'])
		if self._is_rotate(info, max_num_obj):
			rotated_info = self._rotate(info)
			return rotated_info
		return None

	def _rotate(self, info):
		rotated_info = copy.deepcopy(info)
		rotated_info['aug_img'] = None

		bbs = [BoundingBox(*row, cls) for row, cls in zip(rotated_info['img1_bboxes'], rotated_info['img1_label'])]
		bbs = BoundingBoxesOnImage(bbs, rotated_info['img1'].shape)
		rotate_config = iaa.Sequential([
		    iaa.Affine(
		        rotate=(self.angle_range[0], self.angle_range[1]),
				cval=255,

		    )
		])
		image_aug, bbs_aug = rotate_config(image=rotated_info['img1'], bounding_boxes=bbs)
		bbs_aug_numpy = bbs_aug.to_xyxy_array()
		rotated_info['aug_bboxes'] = bbs_aug_numpy
		rotated_info['aug_img'] = image_aug
		rotated_info['aug_label'] = info['img1_label']
		if self.DEBUG:
			for bb, label in zip(rotated_info['aug_bboxes'], rotated_info['aug_label']):
				bb = list(map(int, bb))
				cv2.rectangle(rotated_info['aug_img'], (bb[0], bb[1]), (bb[2], bb[3]), color=(0, 0, 255), thickness=2)
				cv2.putText(rotated_info['aug_img'], str(label), (bb[0], bb[1]), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2,
							cv2.LINE_AA)
			cv2.imwrite('./debug/img_rotated.jpg', rotated_info['aug_img'])
		return rotated_info

	def _is_rotate(self, info, max_num_obj):
		num = 0
		for bb in info['img1_bboxes']:
			# x1 y1 x2 y2
			w = bb[2] - bb[0]
			h = bb[3] - bb[1]
			if w > h: ratio = h / w
			else: ratio = w / h
			if ratio <= self.wh_ratio: num += 1
		return (num / max_num_obj) > 0.5

def impad(img, shape, pad_val=0, offset=(0, 0)):
    """Pad an image to a certain shape.

    Args:
        img (ndarray): Image to be padded.
        shape (tuple): Expected padding shape.
        pad_val (number or sequence): Values to be filled in padding areas.

    Returns:
        ndarray: The padded image.
    """
    if not isinstance(pad_val, (int, float)):
        assert len(pad_val) == img.shape[-1]
    if len(shape) < len(img.shape):
        shape = shape + (img.shape[-1], )
    assert len(shape) == len(img.shape)
    for i in range(len(shape) - 1):
        assert shape[i] >= img.shape[i] + offset[i]

    pad = np.empty(shape, dtype=img.dtype)
    pad[...] = pad_val
    pad[offset[0]:img.shape[0]+offset[0], offset[1]:img.shape[1]+offset[1], ...] = img
    return pad

def load_ann(xml_path=None, cat2label=None):
	bboxes = list()
	xml_file = open(xml_path)
	tree = ET.parse(xml_file)
	root = tree.getroot()
	classes_list = list()
	for obj in root.iter('object'):
		cls = obj.find('name').text
		cls = cat2label[cls]
		classes_list.append(cls)
		xmlbox = obj.find('bndbox')
		b = [int(xmlbox.find('xmin').text),
			 int(xmlbox.find('ymin').text),
			 int(xmlbox.find('xmax').text),
			 int(xmlbox.find('ymax').text)]
		bboxes.append(b)

	return np.array(bboxes).astype(np.float32), np.array(classes_list).astype(np.int64)

def loadtxt(path=None):
	res = list()
	if isinstance(path, (list, tuple)):
		for item in path:
			res.extend(loadtxt(item))
	else:
		with open(path, 'r') as f:
			for item in f:
				item = item.strip()
				res.append(item)
	random.shuffle(res)
	return res

def random_select_id(dataset_list=None):
	# here return xxx.png if id_list is None
	dataset_len = len(dataset_list)
	while True:
		rand_num = np.random.randint(low=0, high=dataset_len-1, size=1)
		if dataset_list[rand_num[0]] != 'Thumbs.db':
			break
	return dataset_list[rand_num[0]]

def get_imgs_info(data_root, id1, id2=None, cat2label=None):
	img1 = cv2.imread(os.path.join(data_root, 'JPEGImages', id1 + '.png'))
	img1_bboxes, img1_label = load_ann(
		os.path.join(data_root, 'Annotations', id1 + '.xml'),
		cat2label)

	if id2 is not None:
		img2 = cv2.imread(os.path.join(data_root, 'JPEGImages', id2 + '.png'))
		img2_bboxes, img2_label = load_ann(
			os.path.join(data_root, 'Annotations', id2 + '.xml'),
			cat2label)

	if id2 is not None:
		return 	{
			'img1': img1,
			'img2': img2,
			'img1_label': img1_label,
			'img2_label': img2_label,
			'img1_bboxes': img1_bboxes,
			'img2_bboxes': img2_bboxes}
	else:
		return {
			'img1': img1,
			'img1_label': img1_label,
			'img1_bboxes': img1_bboxes}

def save_xml(image_name, bboxes, xml_save_dir, image, labels, xml_suffix=None, image_style='jpg'):
    '''
        image_name  LIKE   xxxx.jpg
        bboxes 		LIKE   [x_min, y_min, x_max, y_max]
        the type of 'image' is numpy, namely loading image using cv2

    '''
    from lxml.etree import Element, SubElement, tostring
    from xml.dom.minidom import parseString
    height, width, channel = image.shape

    node_root = Element('annotation')

    node_folder = SubElement(node_root, 'folder')
    node_folder.text = 'JPEGImages'

    node_filename = SubElement(node_root, 'filename')
    node_filename.text = image_name

    node_size = SubElement(node_root, 'size')
    node_width = SubElement(node_size, 'width')
    node_width.text = '%s' % width

    node_height = SubElement(node_size, 'height')
    node_height.text = '%s' % height

    node_depth = SubElement(node_size, 'depth')
    node_depth.text = '%s' % channel

    for bbox, cls in zip(bboxes, labels):
        x_min, y_min, x_max, y_max = bbox
        node_object = SubElement(node_root, 'object')
        node_name = SubElement(node_object, 'name')
        node_name.text = cls
        node_difficult = SubElement(node_object, 'difficult')
        node_difficult.text = '0'
        node_bndbox = SubElement(node_object, 'bndbox')
        node_xmin = SubElement(node_bndbox, 'xmin')
        node_xmin.text = '%s' % int(x_min)
        node_ymin = SubElement(node_bndbox, 'ymin')
        node_ymin.text = '%s' % int(y_min)
        node_xmax = SubElement(node_bndbox, 'xmax')
        node_xmax.text = '%s' % int(x_max)
        node_ymax = SubElement(node_bndbox, 'ymax')
        node_ymax.text = '%s' % int(y_max)

    xml = tostring(node_root, pretty_print=True)
    dom = parseString(xml)

    try:
        if xml_suffix is None:
            save_xml = os.path.join(xml_save_dir, image_name.split('.')[0]  + '.xml')
        else:
            save_xml = os.path.join(xml_save_dir, image_name.split('.')[0] + '_' + xml_suffix + '.xml')
    except Exception as e:
        print('ERROR INFO: {0}'.format(e))
        return
    with open(save_xml, 'wb') as f:
        f.write(xml)

def display_bbs(img, info):
	img1_bboxes = info['gt_bboxes']
	img1_label = info['gt_labels']
	for bb, label in zip(img1_bboxes, img1_label):
		bb = list(map(int, bb))
		cv2.rectangle(img, (bb[0], bb[1]), (bb[2], bb[3]), color=(0, 0, 255), thickness=2)
		cv2.putText(img, str(label), (bb[0], bb[1]), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
	return img

def test_concat():
	data_root = '/home/huangrichen/remote_from_server-81/Xray/XrayBenchTestv3_VOC/'

	CLASSES = ('blacknaillighter', 'jackknife', 'straightknife',
			   'kitchenknife', 'scissors', 'spray', 'wallpaperknife')

	cat2label = {cat: i + 1 for i, cat in enumerate(CLASSES)}

	concat = Concat(concat_ratio=0.5)

	img1 = cv2.imread(os.path.join(data_root, 'JPEGImages', '170188_20181208_104617_00041410_0.png'))
	img2 = cv2.imread(os.path.join(data_root, 'JPEGImages', '170188_20181208_104621_00041411_0.png'))
	try:
		img1_bboxes, img1_label = load_ann(
			os.path.join(data_root, 'Annotations', '170188_20181208_104617_00041410_0.xml'),
			cat2label)
	except:
		img1_bboxes = list()
		img1_label = list()

	try:
		img2_bboxes, img2_label = load_ann(
			os.path.join(data_root, 'Annotations', '170188_20181208_104621_00041411_0.xml'),
			cat2label)
	except:
		img2_bboxes = list()
		img2_label = list()

	print(img1_bboxes)
	print(img2_bboxes)

	info = {
		'img1': img1,
		'img2': img2,
		'img1_label': img1_label,
		'img2_label': img2_label,
		'img1_bboxes': img1_bboxes,
		'img2_bboxes': img2_bboxes
	}

	concated_info = concat(info)
	mixed_label = np.concatenate((concated_info['img1_label'], concated_info['img2_label']))
	mixed_bboxes = np.vstack((concated_info['img1_bboxes'], concated_info['img2_bboxes']))

	print(mixed_bboxes)
	display_bbs(img1, {'gt_labels': img1_label, 'gt_bboxes': img1_bboxes})
	display_bbs(img2, {'gt_labels': img2_label, 'gt_bboxes': img2_bboxes})

	display_bbs(concated_info['concated_img'], {'gt_labels': mixed_label, 'gt_bboxes': mixed_bboxes})

	cv2.imwrite('./debug/img1.jpg', img1)
	cv2.imwrite('./debug/img2.jpg', img2)
	cv2.imwrite('./debug/concated_img.jpg', concated_info['concated_img'])

def test_mixup():
	data_root = '/home/huangrichen/remote_from_server-81/Xray/XrayBenchTestv3_VOC/'

	CLASSES = ('blacknaillighter', 'jackknife', 'straightknife',
			   'kitchenknife', 'scissors', 'spray', 'wallpaperknife')

	cat2label = {cat: i + 1 for i, cat in enumerate(CLASSES)}

	mixup = Mixup(mode=2, alpha=1, CLASSES=CLASSES, max_shape_offset=(50, 50))

	img1 = cv2.imread(os.path.join(data_root, 'JPEGImages', '170188_20181208_104617_00041410_0.png'))
	img2 = cv2.imread(os.path.join(data_root, 'JPEGImages', '170188_20181208_104621_00041411_0.png'))

	img1_bboxes, img1_label = load_ann(os.path.join(data_root, 'Annotations', '170188_20181208_104617_00041410_0.xml'),
									   cat2label)
	img2_bboxes, img2_label = load_ann(os.path.join(data_root, 'Annotations', '170188_20181208_104621_00041411_0.xml'),
									   cat2label)

	info = {
		'img1': img1,
		'img2': img2,
		'img1_label': img1_label,
		'img2_label': img2_label,
		'img1_bboxes': img1_bboxes,
		'img2_bboxes': img2_bboxes
	}

	mixed_info = mixup(info)
	mixed_label = np.concatenate((mixed_info['img1_label'], mixed_info['img2_label']))
	mixed_bboxes = np.vstack((mixed_info['img1_bboxes'], mixed_info['img2_bboxes']))

	display_bbs(img1, {'gt_labels': img1_label, 'gt_bboxes': img1_bboxes})
	display_bbs(img2, {'gt_labels': img2_label, 'gt_bboxes': img2_bboxes})

	display_bbs(mixed_info['mixed_img'], {'gt_labels': mixed_label, 'gt_bboxes': mixed_bboxes})

	cv2.imwrite('./debug/img1.jpg', img1)
	cv2.imwrite('./debug/img2.jpg', img2)
	cv2.imwrite('./debug/mixed_img.jpg', mixed_info['mixed_img'])

def test_rotate():
	data_root = '/home/huangrichen/remote_from_server-81/Xray/XrayBenchTestv3_VOC/'

	CLASSES = ('blacknaillighter', 'jackknife', 'straightknife',
			   'kitchenknife', 'scissors', 'spray', 'wallpaperknife')

	cat2label = {cat: i + 1 for i, cat in enumerate(CLASSES)}

	rotate = Rotate(wh_ratio=0.7, angle_range=(-100,100))

	img1 = cv2.imread(os.path.join(data_root, 'JPEGImages', '170188_20181208_104617_00041410_0.png'))

	img1_bboxes, img1_label = load_ann(os.path.join(data_root, 'Annotations', '170188_20181208_104617_00041410_0.xml'),
									   cat2label)

	info = {
		'img1': img1,
		'img1_label': img1_label,
		'img1_bboxes': img1_bboxes,
	}

	rotate_info = rotate(info)
	if rotate_info is None:
		logging.info('this image {} cannot rotate')
	else:
		display_bbs(img1, {'gt_labels': img1_label, 'gt_bboxes': img1_bboxes})
		display_bbs(rotate_info['aug_img'], {'gt_labels': rotate_info['aug_label'], 'gt_bboxes': rotate_info['aug_bboxes']})

		cv2.imwrite('./debug/img1.jpg', img1)
		cv2.imwrite('./debug/rotated_img.jpg', rotate_info['aug_img'])
	
def running():
	data_root = '/home/huangrichen/remote_from_server-81/Xray/XrayBenchTestv34_VOC/'
	normal_data_root = '/home/huangrichen/remote_from_server-81/Xray/XrayBenchTestv34_VOC/'
	normal_data_path = os.path.join(normal_data_root, 'ImageSets', 'Main', 'train_normal.txt')
	data_restricted_path = os.path.join(data_root, 'ImageSets', 'Main', 'train_restricted.txt') # 'train_restricted.txt'
	save_root = '/home/huangrichen/remote_from_server-81/Xray/XrayBenchTestv34_VOC_Aug1/'

	if not os.path.exists(save_root):
		os.mkdir(save_root)
	if not os.path.exists(os.path.join(save_root, 'JPEGImages')):
		os.mkdir(os.path.join(save_root, 'JPEGImages'))
	if not os.path.exists(os.path.join(save_root, 'Annotations')):
		os.mkdir(os.path.join(save_root, 'Annotations'))
	if not os.path.exists(os.path.join(save_root, 'ImageSets')):
		os.mkdir(os.path.join(save_root, 'ImageSets'))
	if not os.path.exists(os.path.join(save_root, 'ImageSets', 'Main')):
		os.mkdir(os.path.join(save_root, 'ImageSets', 'Main'))



	CLASSES = ('blacknaillighter', 'jackknife', 'straightknife',
			   'kitchenknife', 'scissors', 'spray', 'wallpaperknife')

	cat2label = {cat: i for i, cat in enumerate(CLASSES)}

	noraml_list = loadtxt(normal_data_path)
	restricted_list = loadtxt(data_restricted_path)
	all_list = noraml_list.copy()
	all_list.extend(restricted_list.copy())


	# -----------------get each aug list------------------- #
	random.shuffle(restricted_list)
	restricted_list_mixup = restricted_list[0:int(len(restricted_list) * 1)].copy()

	random.shuffle(restricted_list)
	restricted_list_concat = restricted_list[0:int(len(restricted_list) * 0.8)].copy()

	random.shuffle(restricted_list)
	restricted_list_rotate = restricted_list[0:int(len(restricted_list))].copy()

	restricted_dict = {'mixup': restricted_list_mixup}#, 'concat': restricted_list_concat}
	# restricted_dict = {'concat': restricted_list_concat}
	# restricted_dict = {'concat': restricted_list_concat}

	#
	# restricted_dict = {'rotate': restricted_list_rotate}
	# ----------------------------------------------------- #

	data_txt_dict = dict()
	for key in restricted_dict.keys():
		data_txt_dict[key] = open(os.path.join(os.path.join(save_root, 'ImageSets', 'Main'), '{}_aug.txt').format(key), 'w')

	# data_txt = open(os.path.join(os.path.join(save_root, 'ImageSets', 'Main'), 'all_data.txt'), 'w')

	mixup = Mixup(mode=3, alpha=1, CLASSES=CLASSES, max_shape_offset=(20, 20))
	concat = Concat()
	rotate = Rotate(angle_range=(-8,8), wh_ratio=0.4)

	'''
		Aug image name: ${original image name}-${original image name}_aug_${aug method}
		e.g: 123445-1234_aug_mixup
	'''
	for aug_method, restricted_list in restricted_dict.items():
		for _idx, r in enumerate(tqdm(restricted_list, total=len(restricted_list))): # data augmentation for single image
			if aug_method == 'concat':
				random.shuffle(noraml_list)
				aug_list = noraml_list.copy()
			else:
				random.shuffle(all_list)
				aug_list = all_list.copy()
			if aug_method in ('rotate'):
				try:
					imgs_info = get_imgs_info(data_root=data_root, id1=r, cat2label=cat2label)
					aug_id = r + '_aug_' + aug_method
					aug_info = eval(aug_method)(imgs_info)
					if aug_info is None:
						continue
					aug_info['aug_label'] = [CLASSES[id] for id in aug_info['aug_label']]
					save_xml(
						image_name=aug_id + '.png',
						bboxes=aug_info['aug_bboxes'],
						xml_save_dir=os.path.join(save_root, 'Annotations'),
						image=aug_info['aug_img'],
						labels=aug_info['aug_label'],
					)
					cv2.imwrite(os.path.join(os.path.join(save_root, 'JPEGImages'), aug_id + '.png'), aug_info['aug_img'])
					data_txt_dict[aug_method].write(aug_id + '\n')
				except Exception as e:
					print('-------------------------------------------------')
					print('aug_method: {}'.format(aug_method))
					print('aug_info: {}'.format(aug_info))
					print('error: {}'.format(e))
					print('-------------------------------------------------')

			comp = 0
			if aug_method in ('concat', 'mixup'):
				# for idx, a in enumerate(tqdm(aug_list, total=len(aug_list))): # data augmentation for double image
				for idx, a in enumerate(aug_list):  # data augmentation for double image
					if r == a:
						comp += 1
						continue
					if idx == 3 + comp:
						break
					try:
						imgs_info = get_imgs_info(data_root=data_root, id1=r, id2=a, cat2label=cat2label)
						aug_id = r + '-' + a + '_aug_' + aug_method
						aug_info = eval(aug_method)(imgs_info)
						if aug_info is None:
							comp += 1
							continue
						aug_info['aug_label'] = [CLASSES[id] for id in aug_info['aug_label']]
						save_xml(
							image_name = aug_id + '.png',
							bboxes = aug_info['aug_bboxes'],
							xml_save_dir = os.path.join(save_root, 'Annotations'),
							image = aug_info['aug_img'],
							labels = aug_info['aug_label'],
						)

						cv2.imwrite(os.path.join(os.path.join(save_root, 'JPEGImages'),aug_id+'.png'), aug_info['aug_img'])
						data_txt_dict[aug_method].write(aug_id+'\n')
					except Exception as e:
						print('-------------------------------------------------')
						print('aug_method: {}'.format(aug_method))
						print('aug_info: {}'.format(aug_info))
						print(e)
						print('-------------------------------------------------')
	for key in data_txt_dict.keys():
		data_txt_dict[key].close()

	tmp = 'cat '
	for key in data_txt_dict.keys():
		tmp = tmp + os.path.join(save_root, 'ImageSets', 'Main', '{}_aug.txt'.format(key)) + ' '
	tmp = tmp + ' > ' +  os.path.join(os.path.join(save_root, 'ImageSets', 'Main', 'all_data_aug.txt'))

	os.system(tmp)


if __name__ == '__main__':
	# test_rotate()
	running()