import argparse
import gc
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

def input_file(data_dir, name):
    for suffix in ['.csv', '.csv.gz']:
        path = Path(data_dir) / (name + suffix)
        if path.exists():
            return path
    raise FileNotFoundError(f'{name}.csv or {name}.csv.gz not found in {data_dir}')

def read_data(data_dir):
    frames = []
    types = {c: 'category' for c in ['search_id', 'item_id', 'category', 'location_id', 'query', 'title']}
    types.update({c: 'float32' for c in ['pctr', 'price', 'item_age_days', 'user_views_7d', 'user_item_views_7d', 'user_logcat_views_7d', 'user_item_hours_since_view', 'user_logcat_view_share_7d', 'user_logcat_hours_since_view', 'user_logcat_median_view_price_7d', 'price_vs_user_logcat_median_7d', 'user_known', 'user_history_present']})
    types.update(day='int8', target='int8')
    for name in ['train', 'test']:
        data = pd.read_csv(input_file(data_dir, name), dtype=types)
        keys = ['search_id', 'item_id']
        if data[keys].isna().any().any() or data.duplicated(keys).any():
            raise ValueError(f'{name}: missing or duplicate search_id,item_id')
        order = np.lexsort((data.item_id.astype('string').to_numpy(), data.search_id.astype('string').to_numpy()))
        data = data.iloc[order].reset_index(drop=True)
        if name == 'train' and (not set(data.target.unique()).issubset({0, 1, 3})):
            raise ValueError('Expected training targets 0,1,3')
        if name == 'test' and 'target' in data:
            raise ValueError('test must not contain target')
        frames.append(data)
        print(name, len(data), 'rows', flush=True)
    return frames

def prepare(data_dir, cache):
    W = Path(cache)
    W.mkdir(parents=True, exist_ok=True)
    if all(((W / name).exists() for name in ['features.pkl', 'tfidf.pkl', 'meta.pkl', 'ntrain.npy'])):
        return
    train, test = read_data(data_dir)
    ntrain = len(train)
    d = pd.concat([train, test], ignore_index=True)
    del train, test
    gc.collect()
    print('loaded', d.shape)
    for c in ['search_id', 'item_id', 'category', 'location_id', 'query', 'title']:
        d[c] = d[c].astype('category')
    group = d.search_id.cat.codes.to_numpy()
    g = d.groupby('search_id', observed=True, sort=False)
    X = d.select_dtypes(include='number').drop(columns='target').copy()
    X['category'] = d.category.cat.codes.astype('int32')
    X['location_id'] = d.location_id.cat.codes.astype('int32')
    X['query_code'] = d['query'].cat.codes.astype('int32')
    X['item_code'] = d.item_id.cat.codes.astype('int32')
    X['weekday'] = d.day % 7
    X['item_creation_day'] = d.day - d.item_age_days
    X['group_size'] = g.pctr.transform('size')
    X['price_zero'] = (d.price == 0).astype('int8')
    X['price_round_100'] = (d.price % 100 == 0).astype('int8')
    X['price_round_1000'] = (d.price % 1000 == 0).astype('int8')
    for c in ['pctr', 'price', 'item_age_days', 'user_views_7d', 'user_item_views_7d', 'user_logcat_views_7d', 'user_item_hours_since_view', 'user_logcat_hours_since_view', 'user_logcat_median_view_price_7d']:
        X['log_' + c] = np.log1p(d[c].clip(lower=0))
    X['pctr_logit'] = np.log(d.pctr.clip(1e-06, 1 - 1e-06) / (1 - d.pctr.clip(1e-06, 1 - 1e-06)))
    for c in ['pctr', 'price', 'item_age_days', 'price_vs_user_logcat_median_7d', 'user_item_views_7d', 'user_item_hours_since_view']:
        rank = g[c].rank(method='average', pct=True)
        X[c + '_qrank'] = rank
        X[c + '_qmean_diff'] = d[c] - g[c].transform('mean')
        if c in ['pctr', 'price', 'item_age_days']:
            med = g[c].transform('median')
            X[c + '_qmedian_ratio'] = d[c] / (med + 1e-05)
            X[c + '_qmedian_logratio'] = np.log1p(d[c].clip(lower=0)) - np.log1p(med.clip(lower=0))
            X[c + '_qmax_ratio'] = d[c] / (g[c].transform('max') + 1e-05)
            X[c + '_qstd'] = g[c].transform('std')
            X[c + '_qspread'] = g[c].transform('max') - g[c].transform('min')
    X['pctr_share'] = d.pctr / (g.pctr.transform('sum') + 1e-06)
    X['pctr_qz'] = X.pctr_qmean_diff / (X.pctr_qstd + 1e-05)
    X['user_item_share'] = d.user_item_views_7d / (d.user_views_7d + 1)
    X['user_item_logcat_share'] = d.user_item_views_7d / (d.user_logcat_views_7d + 1)
    X['user_price_distance'] = d.price_vs_user_logcat_median_7d.abs()
    X['user_item_recent'] = np.exp(-d.user_item_hours_since_view / 24)
    X['user_logcat_recent'] = np.exp(-d.user_logcat_hours_since_view / 24)
    X['history_missing'] = d.user_known.isna().astype('int8')
    for c in ['item_id', 'query', 'title', 'location_id']:
        counts = d[c].value_counts()
        X[c + '_frequency'] = d[c].map(counts).astype('float32')
    for c in ['category', 'location_id']:
        cgroup = d.groupby(c, observed=True)
        X[c + '_price_logratio'] = np.log1p(d.price.clip(lower=0)) - np.log1p(cgroup.price.transform('median').clip(lower=0))
        X[c + '_pctr_ratio'] = d.pctr / (cgroup.pctr.transform('mean') + 1e-05)
    print('numeric features', X.shape)
    d[['search_id', 'item_id', 'day', 'target', 'query', 'category', 'pctr']].to_pickle(W / 'meta.pkl')
    np.save(W / 'ntrain.npy', np.array(ntrain))
    token_re = re.compile('[a-zа-я0-9]+')
    suffix_re = re.compile('(иями|ями|ами|ого|ему|ому|ыми|ими|ее|ие|ые|ое|ей|ий|ый|ой|ем|им|ым|ом|ов|ев|ам|ям|ах|ях|ую|юю|ая|яя|ою|ею|ость|ости|ы|и|а|я|у|ю|е|о|ь)$')

    def normalize(s):
        return str(s).lower().replace('ё', 'е')

    def stem(s):
        return suffix_re.sub('', s) if len(s) > 4 and re.search('[а-я]', s) else s
    queries = ['' if pd.isna(s) else normalize(s) for s in d['query'].cat.categories]
    titles = ['' if pd.isna(s) else normalize(s) for s in d.title.cat.categories]
    qtok = [set(token_re.findall(s)) for s in queries] + [set()]
    qstem = [set(map(stem, s)) for s in qtok]
    qnum = [set(re.findall('\\d+', s)) for s in queries] + [set()]
    df = Counter((t for s in titles for t in set(token_re.findall(s))))
    idf = {k: np.log((len(titles) + 1) / (v + 1)) for k, v in df.items()}
    qweight = np.array([sum((idf.get(w, 10) for w in ss)) for ss in qtok], dtype='float32')
    qcodes = d['query'].cat.codes.to_numpy()
    tcodes = d.title.cat.codes.to_numpy()
    names = ['word_overlap', 'query_word_recall', 'title_word_precision', 'word_jaccard', 'stem_overlap', 'stem_query_recall', 'stem_jaccard', 'number_overlap', 'query_number_recall', 'number_mismatch', 'idf_overlap', 'idf_recall', 'query_substring', 'title_substring', 'first_word_match']
    lex = np.zeros((len(d), len(names)), dtype='float32')
    print('tokenized', len(queries), len(titles))
    queries.append('')
    titles.append('')

    @lru_cache(maxsize=50000)
    def title_tokens(t):
        b = set(token_re.findall(titles[t]))
        return (b, set(map(stem, b)), set(re.findall('\\d+', titles[t])))
    for i, (q, t) in enumerate(zip(qcodes, tcodes)):
        a = qtok[q]
        b, sb, nb = title_tokens(int(t))
        overlap = a & b
        n = len(overlap)
        sa = qstem[q]
        sn = len(sa & sb)
        na = qnum[q]
        nn = len(na & nb)
        weight = sum((idf.get(w, 10) for w in overlap))
        qs, ts = (queries[q], titles[t])
        lex[i] = [n, n / max(len(a), 1), n / max(len(b), 1), n / max(len(a | b), 1), sn, sn / max(len(sa), 1), sn / max(len(sa | sb), 1), nn, nn / max(len(na), 1), len(na - nb), weight, weight / max(qweight[q], 1e-05), bool(qs) and qs in ts, bool(ts) and ts in qs, bool(qs and ts) and qs.split()[0] == ts.split()[0]]
        if i % 1000000 == 0:
            print('lexical rows', i)
    for j, c in enumerate(names):
        X[c] = lex[:, j]
    for prefix, codes, texts in [('query', qcodes, queries), ('title', tcodes, titles)]:
        X[prefix + '_length'] = np.array([len(s) for s in texts], dtype='float32')[codes]
        X[prefix + '_words'] = np.array([len(set(token_re.findall(s))) for s in texts], dtype='float32')[codes]
        X[prefix + '_missing'] = (codes < 0).astype('int8')
        X[prefix + '_hidden'] = np.array(['скрыто' in s for s in texts], dtype='int8')[codes]
    for c in ['word_jaccard', 'stem_query_recall', 'idf_recall', 'number_mismatch']:
        X[c + '_qrank'] = X.groupby(group)[c].rank(pct=True)
    title_tokens.cache_clear()
    del qtok, qstem, qnum, df, idf, lex
    gc.collect()
    print('lexical complete', X.shape)
    X.replace([np.inf, -np.inf], np.nan).astype('float32').to_pickle(W / 'features.pkl')
    del X, queries, titles, qcodes, tcodes
    gc.collect()
    build_tfidf(d, W)

def build_tfidf(d, W):
    d = d[['query', 'title']].copy()
    for c in d:
        d[c] = d[c].astype('category')
    queries = [str(s).lower().replace('ё', 'е') for s in d['query'].cat.categories] + ['']
    titles = [str(s).lower().replace('ё', 'е') for s in d.title.cat.categories] + ['']
    qcodes = d['query'].cat.codes.to_numpy()
    tcodes = d.title.cat.codes.to_numpy()
    gc.collect()
    meta = pd.read_pickle(W / 'meta.pkl')
    group = pd.factorize(meta.search_id, sort=False)[0]
    del meta
    gc.collect()
    F = pd.DataFrame(index=np.arange(len(group)))
    print('loaded text', len(titles))
    for analyzer, ngram, label, max_features in [('word', (1, 2), 'word', 180000), ('char_wb', (3, 3), 'char', 100000)]:
        vec = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram, min_df=3, max_df=0.9, max_features=max_features, dtype=np.float32, sublinear_tf=True)
        vec.fit(titles[:-1])
        print('fit', label, len(vec.vocabulary_))
        qmat = vec.transform(queries)
        sim = np.zeros(len(group), dtype='float32')
        for pos in range(0, len(group), 100000):
            end = min(pos + 100000, len(group))
            tm = vec.transform([titles[c] for c in tcodes[pos:end]])
            qm = qmat[qcodes[pos:end]]
            sim[pos:end] = np.asarray(tm.multiply(qm).sum(axis=1)).ravel()
            if pos % 1000000 == 0:
                print('similarity', label, pos)
        F['tfidf_' + label] = sim
        F['tfidf_' + label + '_qrank'] = F.groupby(group)['tfidf_' + label].rank(pct=True).astype('float32')
        del vec, qmat, tm, qm
        gc.collect()
        print('finished', label)
    F.to_pickle(W / 'tfidf.pkl')
    print('saved')

def load_features(cache):
    cache = Path(cache)
    x = pd.read_pickle(cache / 'features.pkl')
    tfidf = pd.read_pickle(cache / 'tfidf.pkl')
    if 'tfidf_word' not in x:
        x = pd.concat([x, tfidf], axis=1)
    x = x.drop(columns=['item_code', 'query_code', 'day', 'weekday'])
    for col in ['category', 'location_id']:
        x[col] = x[col].fillna(-1).astype('int32').astype('category')
    meta = pd.read_pickle(cache / 'meta.pkl')
    ntrain = int(np.load(cache / 'ntrain.npy'))
    return (x, meta, ntrain)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data')
    p.add_argument('--cache', default='work')
    args = p.parse_args()
    prepare(args.data, args.cache)
