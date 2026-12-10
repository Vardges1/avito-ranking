import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from features import input_file, load_features, prepare


def extra_score(x):
    score = x.pctr_logit.fillna(-12).to_numpy().copy()
    score += 0.25 * x.idf_recall.fillna(0).to_numpy()
    score += 0.5 * x.stem_query_recall.fillna(0).to_numpy()
    score += 0.5 * x.tfidf_char.fillna(0).to_numpy()
    score += 5 * np.log1p(x.user_item_views_7d.fillna(0).to_numpy())
    score += -0.2 * x.user_price_distance.fillna(0).to_numpy()
    score += 0.05 * x.price_qmedian_logratio.fillna(0).to_numpy()
    return score


def blend(cat, lgb, extra, group):
    def rank(score):
        return pd.Series(score).groupby(group, sort=False).rank(pct=True).to_numpy()

    p = np.clip(lgb, 1e-8, 1 - 1e-8)
    lgb = np.log(p / (1 - p))
    # Full precision of the weights from validation.
    score = 0.07200000000000001 * rank(extra)
    score += 0.08000000000000002 * rank(lgb)
    score += 0.8480000000000001 * rank(cat)
    return score


def predict(args):
    prepare(args.data, args.cache)
    x, meta, ntrain = load_features(args.cache)
    group = pd.factorize(meta.iloc[ntrain:].search_id, sort=False)[0]
    auxiliary = extra_score(x)[ntrain:]
    test = x.iloc[ntrain:].copy()
    models = Path(args.models)

    model_lgb = lgb.Booster(model_file=str(models / 'lightgbm.txt'))
    pred_lgb = model_lgb.predict(test, num_threads=args.threads, validate_features=True)
    cats = ['category', 'location_id']
    for col in cats:
        test[col] = test[col].astype('int32')
    model_cat = CatBoostClassifier()
    model_cat.load_model(str(models / 'catboost.cbm'))
    pred_cat = model_cat.predict(
        Pool(test, cat_features=cats), prediction_type='RawFormulaVal', thread_count=args.threads,
    )
    score = blend(pred_cat, pred_lgb, auxiliary, group)

    keys = ['search_id', 'item_id']
    result = meta.iloc[ntrain:][keys].astype('string').copy()
    result['score'] = score
    sample = pd.read_csv(input_file(args.data, 'sample_submission'), dtype={k: 'string' for k in keys})
    result = sample[keys].merge(result, on=keys, how='left', sort=False, validate='one_to_one')
    if len(result) != len(test) or not np.isfinite(result.score).all():
        raise ValueError('Missing pairs or invalid scores')
    result.to_csv(args.output, index=False)
    print(args.output, len(result), 'rows')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data')
    p.add_argument('--cache', default='work')
    p.add_argument('--models', default='models')
    p.add_argument('--output', default='submission.csv')
    p.add_argument('--threads', type=int, default=8)
    predict(p.parse_args())
