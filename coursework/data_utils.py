from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy import sparse

@dataclass
class InteractionDataset:
    train: list[list[int]]
    validation: list[list[int]]
    test: list[list[int]]
    n_users: int
    n_items: int
    source_name: str = "MovieLens 1M (prepared JSON)"

    @property
    def total_interactions(self):
        return sum(map(len, self.train)) + sum(map(len, self.validation)) + sum(map(len, self.test))

    def train_matrix(self):
        rows=[]; cols=[]
        for u, items in enumerate(self.train):
            rows.extend([u]*len(items)); cols.extend(items)
        vals=np.ones(len(rows), dtype=np.float32)
        return sparse.csr_matrix((vals,(rows,cols)), shape=(self.n_users,self.n_items))


def load_json_splits(folder: str | Path) -> InteractionDataset:
    folder=Path(folder)
    def load(name):
        with open(folder/name, 'r', encoding='utf-8') as f:
            return json.load(f)
    train=load('train_data.json'); val=load('validation_data.json'); test=load('test_data.json')
    if not (len(train)==len(val)==len(test)):
        raise ValueError('Число пользователей в train/validation/test различается')
    max_item=max(max(row) for split in (train,val,test) for row in split if row)
    n_items=max_item+1
    # Validation: no duplicates/overlap for same user.
    for u in range(len(train)):
        a,b,c=set(train[u]),set(val[u]),set(test[u])
        if len(a)!=len(train[u]) or len(b)!=len(val[u]) or len(c)!=len(test[u]):
            raise ValueError(f'Обнаружены дубликаты у пользователя {u}')
        if a&b or a&c or b&c:
            raise ValueError(f'Обнаружено пересечение разбиений у пользователя {u}')
    return InteractionDataset(train,val,test,len(train),n_items)
