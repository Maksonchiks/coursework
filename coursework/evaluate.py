from pathlib import Path
import argparse
from data_utils import load_json_splits
from recommenders import build_all_models
from evaluation import evaluate_models,save_metrics

p=argparse.ArgumentParser(); p.add_argument('--data',default='data'); p.add_argument('--users',type=int,default=300); p.add_argument('--negatives',type=int,default=100)
a=p.parse_args(); ds=load_json_splits(a.data)
print(f'{ds.source_name}: users={ds.n_users}, items={ds.n_items}, interactions={ds.total_interactions}')
mods=build_all_models(ds); met=evaluate_models(mods,ds,max_users=a.users,negatives_per_user=a.negatives)
print(met.to_string(index=False)); save_metrics(met,Path(__file__).parent/'results')
