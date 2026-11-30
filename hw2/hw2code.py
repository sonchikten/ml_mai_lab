import numpy as np
from collections import Counter


def find_best_split(feature_vector, target_vector):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    feature_vector = np.asarray(feature_vector, dtype=float)
    target_vector = np.asarray(target_vector, dtype=float)
    n = len(feature_vector)

    order = np.argsort(feature_vector)
    x = feature_vector[order]
    y = target_vector[order]

    # обрабатываем константный признак
    mask = x[:-1] != x[1:]
    if not np.any(mask):
        return np.array([]), np.array([]), None, None

    thresholds = (x[:-1] + x[1:]) / 2
    thresholds = thresholds[mask]

    y_cum = np.cumsum(y)
    total_ones = y_cum[-1]

    # для порога между x[i-1] и x[i] слева i объектов (i от 1 до n-1)
    idx = np.arange(1, n)
    idx = idx[mask]                       

    n_left = idx.astype(float)
    n_right = (n - idx).astype(float)

    ones_left = y_cum[idx - 1]  
    ones_right = total_ones - ones_left

    p1_left = ones_left / n_left
    p1_right = ones_right / n_right

    H_left = 2.0 * p1_left * (1.0 - p1_left)
    H_right = 2.0 * p1_right * (1.0 - p1_right)

    ginis = -(n_left / n) * H_left - (n_right / n) * H_right

    # np.argmax при равных значениях вернёт первый (минимальный) порог
    # это соответствует требованию "при одинаковых приростах выбирать минимальный сплит".
    best_i = int(np.argmax(ginis))

    threshold_best = float(thresholds[best_i])
    gini_best = float(ginis[best_i])

    return thresholds, ginis, threshold_best, gini_best

class DecisionTree:
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        self.depth_ = max(self.depth_, depth)
        node["type"] = "terminal"
        node["class"] = Counter(sub_y).most_common(1)[0][0]

        min_split = 2 if self._min_samples_split is None else self._min_samples_split
        min_leaf = 1 if self._min_samples_leaf is None else self._min_samples_leaf

        is_pure = np.all(sub_y == sub_y[0])
        depth_limit = self._max_depth is not None and depth >= self._max_depth
        too_small = len(sub_y) < max(min_split, 2 * min_leaf)
        
        if is_pure or depth_limit or too_small:
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None
        
        for feature in range(sub_X.shape[1]):
            feature_type = self._feature_types[feature]
            categories_map = None
            ranks = None
            
            if feature_type == "real":
                feature_vector = sub_X[:, feature]
            elif feature_type == "categorical":
                categories, codes = np.unique(sub_X[:, feature], return_inverse=True)
                counts = np.bincount(codes) #сколько объектов в каждой категории
                positives = np.bincount(codes, weights=sub_y) #сколько объектов класса 1 в каждой категории
                rates = np.divide(positives, counts, out=np.zeros_like(positives, dtype=float), where=counts != 0)
                
                order = np.argsort(rates, kind="stable")
                ranks = np.empty_like(order)
                ranks[order] = np.arange(len(order))
                
                feature_vector = ranks[codes]
                categories_map = categories
            else:
                raise ValueError("Unknown feature type")

            thresholds, ginis, threshold, gini = find_best_split(feature_vector, sub_y)
            
            if len(thresholds) == 0:
                continue

            if min_leaf > 1:
                left_sizes = np.searchsorted(np.sort(feature_vector), thresholds, side='left')
                right_sizes = len(sub_y) - left_sizes
                valid_mask = (left_sizes >= min_leaf) & (right_sizes >= min_leaf)
                
                if not valid_mask.any():
                    continue
                
                valid_thresholds = thresholds[valid_mask]
                valid_ginis = ginis[valid_mask]
                best_idx = np.argmax(valid_ginis)
                threshold = valid_thresholds[best_idx]
                gini = valid_ginis[best_idx]

            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = feature_vector < threshold

                if feature_type == "real":
                    threshold_best = threshold
                elif feature_type == "categorical":
                    threshold_best = list(categories_map[ranks < threshold])

        if feature_best is None:
            return
        
        if split.sum() == 0 or (~split).sum() == 0:
            return
        if split.sum() < min_leaf or (~split).sum() < min_leaf:
            return

        node["type"] = "nonterminal"
        node["feature_split"] = feature_best
        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self._feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best

        node["left_child"], node["right_child"] = {}, {}
        
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[np.logical_not(split)], sub_y[np.logical_not(split)], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]

        feature = node["feature_split"]
        feature_type = self._feature_types[feature]

        if feature_type == "real":
            if x[feature] < node["threshold"]:
                return self._predict_node(x, node["left_child"])
            else:
                return self._predict_node(x, node["right_child"])

        elif feature_type == "categorical":
            if x[feature] in node["categories_split"]:
                return self._predict_node(x, node["left_child"])
            else:
                return self._predict_node(x, node["right_child"])

        else:
            raise ValueError("Unknown feature type")

    def fit(self, X, y):
        self.depth_ = 0                                
        self._fit_node(X, y, self._tree, 0)
        return self  

    def predict(self, X):
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)
