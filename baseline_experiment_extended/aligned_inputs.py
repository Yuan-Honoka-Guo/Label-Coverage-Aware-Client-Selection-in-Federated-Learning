"""Read teammate's fixed inputs and verify the official images without copying them."""
import hashlib
import json
import pickle
from pathlib import Path
import sys
import numpy as np

EXPERIMENT_ROOT=Path(__file__).resolve().parent
REPO_ROOT=EXPERIMENT_ROOT.parent
TEAM_ROOT=REPO_ROOT/'label_coverage_experiment'

def team_data():
    if not (TEAM_ROOT/'flsim'/'data.py').is_file():
        raise FileNotFoundError(f'Missing teammate module: {TEAM_ROOT}/flsim/data.py')
    if str(TEAM_ROOT) not in sys.path: sys.path.insert(1,str(TEAM_ROOT))
    from flsim import data
    if Path(data.__file__).resolve()!= (TEAM_ROOT/'flsim'/'data.py').resolve():
        raise RuntimeError('Unexpected flsim.data import')
    return data

def load_fixed(dataset,split,mode):
    data=team_data()
    reference=data.validate_inputs(dataset)
    clients,arrays=data.load_split(dataset,split)
    avail=data.load_availability(dataset,split,mode)
    return clients,arrays,avail,reference

def load_verified_images(dataset,root):
    data=team_data()
    # Reuse either teammate's downloaded official layout or the original baseline layout.
    root=Path(root)
    if dataset=='cifar10':
        folder=root/'cifar-10-batches-py'
        if not folder.is_dir(): return data.load_images(dataset,root/'datasets')
        images,labels=[],[]
        for name in [f'data_batch_{i}' for i in range(1,6)]+['test_batch']:
            path=folder/name
            if hashlib.md5(path.read_bytes()).hexdigest()!=data.CIFAR_MD5[name]: raise ValueError(f'CIFAR MD5 mismatch: {path}')
            with path.open('rb') as f: batch=pickle.load(f,encoding='bytes')
            images.append(batch[b'data'].reshape(-1,3,32,32)); labels.append(np.asarray(batch[b'labels'],dtype=np.int64))
        x,y,tx,ty=np.concatenate(images[:5]),np.concatenate(labels[:5]),images[5],labels[5]
        ref=json.loads((TEAM_ROOT/'inputs'/dataset/'reference.json').read_text())
        if hashlib.sha256(y.astype('<i8').tobytes()).hexdigest()!=ref['_train_labels']: raise ValueError('CIFAR label order mismatch')
    else:
        folder=root/'fashion_mnist'/'raw'
        if not folder.is_dir(): return data.load_images(dataset,root/'datasets')
        x=data._read_idx(folder,'train-images-idx3-ubyte',(60000,28,28))[:,None]
        y=data._read_idx(folder,'train-labels-idx1-ubyte',(60000,))
        tx=data._read_idx(folder,'t10k-images-idx3-ubyte',(10000,28,28))[:,None]
        ty=data._read_idx(folder,'t10k-labels-idx1-ubyte',(10000,))
        ref=json.loads((TEAM_ROOT/'inputs'/dataset/'reference.json').read_text())
        for labels,key in [(y,'train_labels_sha256'),(ty,'test_labels_sha256')]:
            if data.fashion_hash({'labels':labels})!=ref['metadata'][key]: raise ValueError('FashionMNIST label order mismatch')
    return x,y.astype(np.int64),tx,ty.astype(np.int64)
