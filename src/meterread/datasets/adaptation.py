"""Five/six-wheel SR adaptation samples with explicit unobserved-slot masking."""
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from meterread.degrade.pipeline import Plan, Step, apply_plan
from .super_resolution import image_tensor

def task_sample(dataset,index,n_frames=3,level=None):
    row=dataset.sample(index,level=level,n_frames=n_frames)
    hr=row['hr'].copy();labels=np.asarray(row['digits']).copy()
    if index%2==0:
        width=hr.shape[1]*5//6;hr[:,width:]=np.median(hr[:,:width].reshape(-1,3),axis=0).astype('uint8')
        labels[-1]=-100
        plan=Plan(row['plan']['level'],[Step(**s) for s in row['plan']['steps']])
        frames=[cv2.resize(apply_plan(hr,plan,k),(96,24),interpolation=cv2.INTER_AREA) for k in range(n_frames)]
    else:frames=row['lr_frames']
    return {'hr':hr,'lr_frames':frames,'digits':labels,'sample_id':row['sample_id'],'level':row['level']}


class TaskDataset(Dataset):
    def __init__(self,data):self.data=data;self.epoch=0
    def __len__(self):return len(self.data)
    def __getitem__(self,index):
        row=task_sample(self.data,index)
        return {'hr':image_tensor(row['hr']),'lr':image_tensor(row['lr_frames'][self.epoch%3]),
                'digits':torch.from_numpy(row['digits']),'sample_id':row['sample_id']}
