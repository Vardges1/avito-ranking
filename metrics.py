import numpy as np
import pandas as pd


class NDCG:
    def __init__(self, data):
        self.y = data.target.to_numpy(dtype='float64')
        self.group = pd.factorize(data.search_id, sort=False)[0]
        self.item = pd.factorize(data.item_id, sort=True)[0]
        self.sizes = np.bincount(self.group)
        self.starts = np.r_[0, np.cumsum(self.sizes)[:-1]]
        order = np.lexsort((self.item, -self.y, self.group))
        self.idcg = self.dcg(order)

    def dcg(self, order):
        pos = np.arange(len(order)) - np.repeat(self.starts, self.sizes)
        take = pos < 10
        return np.bincount(
            self.group[order[take]],
            weights=self.y[order[take]] / np.log2(pos[take] + 2),
            minlength=len(self.sizes),
        )

    def __call__(self, score):
        order = np.lexsort((self.item, -np.asarray(score), self.group))
        active = self.idcg > 0
        return float((self.dcg(order)[active] / self.idcg[active]).mean())
