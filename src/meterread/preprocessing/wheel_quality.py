"""Local image-quality measurements from observable RGB crops only."""
import cv2
import numpy as np

QUALITY_NAMES = ('mean', 'std', 'bright_fraction', 'dark_fraction', 'log_laplacian',
                 'gradient', 'contrast', 'bright_gradient', 'temporal_std', 'frame_brightness_std')


def wheel_quality(frames, n_digits=5, total_slots=6):
    images = np.asarray(frames)
    if images.ndim != 4 or images.shape[-1] != 3 or not len(images):
        raise ValueError('Expected nonempty frame x height x width x RGB')
    if not 1 <= n_digits <= total_slots:
        raise ValueError('Invalid wheel count')
    if images.dtype != np.uint8:
        raise ValueError('Expected uint8 RGB frames')
    gray = np.stack([cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in images]).astype('float32') / 255
    result = []
    for j in range(n_digits):
        left, right = round(j*gray.shape[2]/total_slots), round((j+1)*gray.shape[2]/total_slots)
        x = gray[:, :, left:right]
        if x.shape[-1] < 2:
            raise ValueError('Crop too narrow for wheel quality')
        gradient = np.stack([np.hypot(cv2.Sobel(v, cv2.CV_32F, 1, 0),
                                     cv2.Sobel(v, cv2.CV_32F, 0, 1)) for v in x])
        lap = np.mean([cv2.Laplacian(v, cv2.CV_32F).var() for v in x])
        bright = x > .93
        result.append([x.mean(), x.std(), bright.mean(), (x < .07).mean(),
                       np.log1p(1000*lap), gradient.mean(), np.quantile(x,.9)-np.quantile(x,.1),
                       float(gradient[bright].mean()) if bright.any() else 0.,
                       x.std(0).mean(), x.mean((1,2)).std()])
    return np.asarray(result, dtype='float32')
