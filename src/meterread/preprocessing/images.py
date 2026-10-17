"""RGB crop adapters and tensor conversion shared by data and inference."""
from pathlib import Path
import hashlib
import cv2
import numpy as np
import torch

def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): digest.update(block)
    return digest.hexdigest()


def validate_label(text,n_slots=6):
    text=str(text)
    if len(text) not in (5,6) or len(text)>n_slots or not text.isascii() or not text.isdigit():
        raise ValueError(f'Expected explicit 5- or 6-digit label, got {text!r}; no padding/truncation of labels')
    return text


def adapt_counter_crop(image,label,lr_hw,n_slots=6):
    """Only geometry is padded; the sixth prediction is unscored for 5-wheel GT."""
    label=validate_label(label,n_slots)
    return prepare_counter_crop(image, len(label), lr_hw, n_slots)


def prepare_counter_crop(image, n_digits, lr_hw=(24, 96), n_slots=6):
    """Pad image geometry using wheel count; no ground-truth reading is needed."""
    if n_digits not in (5, 6) or n_digits > n_slots:
        raise ValueError('n_digits must be 5 or 6 and fit the model slots')
    h,w=map(int,lr_hw)
    if h < 1 or w < n_slots:
        raise ValueError('Invalid target crop size')
    image=np.asarray(image,dtype=np.uint8)
    if image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise ValueError('Expected a nonempty RGB image')
    width=round(w*n_digits/n_slots)
    canvas=np.empty((h,w,3),dtype=np.uint8)
    canvas[:]=np.median(image.reshape(-1,3),axis=0).astype('uint8')
    canvas[:,:width]=cv2.resize(image,(width,h),interpolation=cv2.INTER_AREA)
    return canvas


def sample_label(sample,n_slots=6):
    explicit=sample.get('label_text',sample.get('text'))
    if explicit is not None: return validate_label(explicit,n_slots)
    digits=np.asarray(sample['digits']).reshape(-1)
    # A negative label is an explicitly masked unobserved slot, never a target 0.
    valid=digits[digits>=0]
    if np.any(digits[:len(valid)]<0): raise ValueError('Only trailing unobserved slots may be masked')
    return validate_label(''.join(str(int(x)) for x in valid),n_slots)


def to_tensor(frames,device):
    array=np.stack(frames).astype(np.float32)/255
    return torch.from_numpy(array.transpose(0,3,1,2).copy()).to(device)


def to_rgb(tensor):
    return (tensor.detach().cpu().permute(1,2,0).numpy().clip(0,1)*255+.5).astype(np.uint8)
