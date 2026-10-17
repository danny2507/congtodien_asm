"""Explicit geometry transforms for manually annotated Quanhui crops."""
import cv2
import numpy as np
from .images import adapt_counter_crop

def validate_geometry(record,shape):
    h,w=shape[:2];top=np.asarray(record['top'],dtype='float32');bottom=np.asarray(record['bottom'],dtype='float32')
    if top.shape!=(6,2) or bottom.shape!=(6,2):raise ValueError('Six boundary pairs required')
    for points in (top,bottom):
        if not np.isfinite(points).all() or (points<0).any() or (points[:,0]>=w).any() or (points[:,1]>=h).any():raise ValueError('Geometry outside original crop')
        if not (np.diff(points[:,0])>0).all():raise ValueError('Wheel boundaries must run left to right')
    if not (bottom[:,1]>top[:,1]).all():raise ValueError('Bottom must follow top')
    return top,bottom


def warp_quad(image,points,width,height):
    destination=np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]],dtype='float32')
    matrix=cv2.getPerspectiveTransform(np.asarray(points,dtype='float32'),destination)
    return cv2.warpPerspective(image,matrix,(width,height),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


def align_native(image,record,variant):
    top,bottom=validate_geometry(record,image.shape)
    if variant=='original':return image.copy()
    if variant=='tight_axis':
        points=np.concatenate([top,bottom]);x0,y0=np.floor(points.min(0)).astype(int);x1,y1=np.ceil(points.max(0)).astype(int)
        return image[y0:y1+1,x0:x1+1].copy()
    height=max(2,round(np.mean(np.linalg.norm(bottom-top,axis=1))))
    width=max(10,round((np.linalg.norm(top[-1]-top[0])+np.linalg.norm(bottom[-1]-bottom[0]))/2))
    if variant=='rectified':return warp_quad(image,[top[0],top[-1],bottom[-1],bottom[0]],width,height)
    if variant not in ('per_wheel','per_wheel_gray','per_wheel_5slot'):raise ValueError('Unknown alignment')
    slot_width=max(2,round(width/5));tiles=[]
    for k in range(5):tiles.append(warp_quad(image,[top[k],top[k+1],bottom[k+1],bottom[k]],slot_width,height))
    result=np.concatenate(tiles,axis=1)
    if variant=='per_wheel_gray':result=cv2.cvtColor(cv2.cvtColor(result,cv2.COLOR_RGB2GRAY),cv2.COLOR_GRAY2RGB)
    return result


def make_inputs(native,record,variant):
    aligned=align_native(native,record,variant)
    if variant=='per_wheel_5slot':
        return aligned,cv2.resize(aligned,(96,24),interpolation=cv2.INTER_AREA),cv2.resize(aligned,(192,48),interpolation=cv2.INTER_AREA)
    return aligned,adapt_counter_crop(aligned,'00000',(24,96)),adapt_counter_crop(aligned,'00000',(48,192))
