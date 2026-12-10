import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
from catboost import CatBoostClassifier, Pool

from features import load_features, prepare
from metrics import NDCG


def train(args):
    prepare(args.data, args.cache)
    x, meta, ntrain = load_features(args.cache)
    models = Path(args.models)
    models.mkdir(parents=True, exist_ok=True)
    idx = np.arange(ntrain)
    if args.valid:
        idx = idx[meta.iloc[:ntrain].day.to_numpy() < 3]
    metric = NDCG(meta.iloc[idx])
    y = meta.iloc[idx].target.to_numpy()
    denominator = np.maximum(metric.idcg, 1)[metric.group]

    params = dict(
        objective='cross_entropy', metric='None', learning_rate=0.04,
        num_leaves=31, min_data_in_leaf=150, feature_fraction=0.85,
        bagging_fraction=0.85, bagging_freq=1, lambda_l2=10,
        max_bin=127, cat_smooth=50, cat_l2=20, min_data_per_group=200,
        num_threads=args.threads, seed=2026, force_col_wise=True, verbosity=-1,
    )
    label = y * (1 / denominator).astype('float32')
    model_lgb = lgb.train(params, lgb.Dataset(x.iloc[idx], label=label), num_boost_round=args.lgb_iterations)
    model_lgb.save_model(str(models / 'lightgbm.txt'))
    print('LightGBM saved', flush=True)

    cats = ['category', 'location_id']
    for col in cats:
        x[col] = x[col].astype('int32')
    pool = Pool(x.iloc[idx], y / denominator, group_id=metric.group, cat_features=cats)
    model_cat = CatBoostClassifier(
        iterations=args.cat_iterations, learning_rate=0.04, depth=6,
        l2_leaf_reg=30, loss_function='CrossEntropy', random_seed=2026,
        thread_count=args.threads, allow_writing_files=False, verbose=100,
    )
    valid_pool = None
    if args.valid:
        vi = np.flatnonzero((meta.day.to_numpy() >= 3) & (np.arange(len(meta)) < ntrain))
        valid_metric = NDCG(meta.iloc[vi])
        active = valid_metric.idcg[valid_metric.group] > 0
        norm = np.maximum(valid_metric.idcg, 1)[valid_metric.group]
        label = meta.iloc[vi].target.to_numpy() / norm
        valid_pool = Pool(
            x.iloc[vi[active]], label[active],
            group_id=valid_metric.group[active], cat_features=cats,
        )
        model_cat.set_params(eval_metric='NDCG:top=10;type=Base')
    model_cat.fit(pool, eval_set=valid_pool, use_best_model=False)
    model_cat.save_model(str(models / 'catboost.cbm'))

    if args.valid:
        from predict import blend, extra_score
        pred_cat = model_cat.predict(Pool(x.iloc[vi], cat_features=cats), prediction_type='RawFormulaVal')
        x, _, _ = load_features(args.cache)
        pred_lgb = model_lgb.predict(x.iloc[vi], num_threads=args.threads)
        score = blend(pred_cat, pred_lgb, extra_score(x)[vi], valid_metric.group)
        print('NDCG@10:', valid_metric(score))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data')
    p.add_argument('--cache', default='work')
    p.add_argument('--models', default='models')
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--cat-iterations', type=int, default=695)
    p.add_argument('--lgb-iterations', type=int, default=76)
    p.add_argument('--valid', action='store_true')
    train(p.parse_args())
