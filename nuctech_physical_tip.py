import numpy as np
import cv2
from scipy.optimize import curve_fit
import random

# 厚度值。注意，函数里实际用的是这个除以10的值
x = np.array([5, 8, 10, 13, 15, 18, 21, 26, 38, 51, 64, 77, 90, 115, 141], dtype=np.float32)

# 高能透明度值
yh = np.array([0.810960796, 0.741427843, 0.67868917, 0.619564475, 0.567539242, 0.522051294, 0.477446764, 0.404717447,
        0.272044267, 0.185148153, 0.126569571, 0.088004401, 0.061678573, 0.030710789, 0.015499954], dtype=np.float32)

# 低能透明度值
yl = np.array([0.778322552, 0.698381339, 0.626663936, 0.561146515, 0.504672072, 0.455313151, 0.408732979, 0.334365325,
               0.206173479, 0.128994952, 0.081820482, 0.052699843, 0.034646011, 0.01524296, 0.006826405], dtype=np.float32)

# 由上述厚度、高低能透明度得到的，默认拟合曲线
default_high_curve = np.array([ 0.93993725,  0.33892018,  0.01441783], dtype=np.float32)
default_low_curve = np.array([ 0.94183759,  0.41292329,  0.01025774], dtype=np.float32)

eps = np.finfo(float).eps

# 由厚度得到透明度
def map_thick2t(x, a, b, c):
    return a * np.exp(-b * x) + c

# 由透明度得到厚度
def map_t2thick(y, a, b, c):
    x = np.log((y - c) / (a + eps) + eps) / (-b + eps)
    x[x<0] = 0
    return x

# 由p值转t值，默认输入p值最大255
def p2t(p, baseline):
    Pim = p * 255.0
    return (Pim - baseline) / 0.95 / 65535.0

# 由t值转p值，默认输出p值最大255
def t2p(t, baseline):
    p = t * 65535.0 * 0.95 + baseline
    p /= 255.0
    p[p > 255.0] = 255.0
    return p

# 留个简单的tip函数作对比
def tip_simple(img8u, patch8u):
    return np.multiply(img8u.astype(np.float32), patch8u.astype(np.float32)) / 255.0

def tip_impl(img8u, patch8u, mode='high', baseline=1000, fit_curve=False):
    assert isinstance(img8u, np.ndarray)
    assert isinstance(patch8u, np.ndarray)
    assert img8u.shape == patch8u.shape
    im = img8u.astype(np.float32)
    p = patch8u.astype(np.float32)
    dim = im.ndim
    if dim == 3:
        im = im[:, :, 0]
    if p.ndim == 3:
        p = p[:, :, 0]

    if fit_curve:
        # 拟合曲线。x范围太大，除以10以免无法计算
        if mode == 'low':
            params, cov = curve_fit(map_thick2t, x / 10, yl)
        else:
            params, cov = curve_fit(map_thick2t, x / 10, yh)
    else:
        if mode == 'low':
            params = default_low_curve
        else:
            params = default_low_curve

    #根据基线，计算透明度
    Tim = p2t(im, baseline)
    Tp = p2t(p, baseline)
    #根据透明度，计算厚度
    Thick_im = map_t2thick(Tim, params[0], params[1], params[2])
    Thick_p = map_t2thick(Tp, params[0], params[1], params[2])
    Thick = Thick_im + Thick_p
    #根据合成厚度，反算透明度
    Ttip = map_thick2t(Thick, params[0], params[1], params[2])
    #根据透明度，再反算p值
    P = t2p(Ttip, baseline).astype(np.uint8)
    if dim ==3:
        P = np.tile(P[:, :, None], [1, 1, 3])
    return P

def random_tip_with_edge(img, patch):
    edge = cv2.Canny(img, 100, 200)
    mean_e = np.mean(edge)
    h, w = img.shape[:2]
    ph, pw = patch.shape[:2]
    cnt = 0
    while True:
        hc = random.randint(0, (h - ph))
        wc = random.randint(0, (w - pw))
        crop = edge[hc:hc + ph, wc:wc + pw]
        mean_v = np.mean(crop)
        cnt += 1
        if mean_v > mean_e or cnt > 20:
            break
    crop = img[hc:hc + ph, wc:wc + pw].copy()
    crop = tip_impl(crop, patch)

    res = img.copy()
    res[hc:hc + ph, wc:wc + pw] = crop
    return res


if __name__ == '__main__':
    import cv2
    im = cv2.imread('test.bmp')
    patch = im[0:128, 0+300:128+300].copy()
    out = random_tip_with_edge(im, patch)
    cv2.imwrite('tip.png', out)