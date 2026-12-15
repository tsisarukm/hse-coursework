from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeRegressor
import matplotlib.pyplot as plt

from typing import Optional, Tuple

def score(clf, x, y):
    return roc_auc_score(y == 1, clf.predict_proba(x)[:, 1])


class Boosting:

    def __init__(
        self,
        base_model_class = DecisionTreeRegressor,
        base_model_params: Optional[dict] = None,
        n_estimators: int = 10,
        learning_rate: float = 0.1,
        early_stopping_rounds: int | None = 0,
        eval_set: Tuple[np.ndarray] | None = None,
        subsample: float | int = 1.0,
        bagging_temperature: float | int = 1.0,
        bootstrap_type: str | None = "Bernoulli",
        goss: bool | None = False,
        goss_k: float | int = 0.2,
        rsm: float | int = 1.0,
        quantization_type: str | None = None,
        nbins: int = 255
    ):

        self.base_model_class = base_model_class
        self.base_model_params: dict = {} if base_model_params is None else base_model_params

        self.n_estimators: int = n_estimators

        self.models: list[tuple] = []
        self.gammas: list = []

        self.learning_rate: float = learning_rate

        self.history = defaultdict(list) # {"train_roc_auc": [], "train_loss": [], ...}

        self.sigmoid = lambda x: 1 / (1 + np.exp(-x))
        self.loss_fn = lambda y, z: -np.log(self.sigmoid(y * z)).mean()
        self.loss_derivative = lambda y, z: -y * self.sigmoid(-y * z)  

        self.early_stopping_rounds: Optional[int] = early_stopping_rounds
        self.eval_set: Optional[Tuple[np.ndarray, np.ndarray]] = eval_set

        self.subsample = subsample
        self.bagging_temperature = bagging_temperature
        self.bootstrap_type = bootstrap_type

        self.goss = goss
        self.goss_k = goss_k

        self.rsm = rsm
        self.quantization_type = quantization_type
        self.nbins = nbins

        self.best_iteration = None
    
    def _quantize_features(self, X):

        if self.quantization_type is None:
            return X

        if hasattr(X, "toarray"):
            X = X.toarray()

        X_quantized = X.copy()
        for i in range(X.shape[1]):
            col = X[:, i]
            if self.quantization_type == "Uniform":
                bins = np.linspace(col.min(), col.max(), self.nbins + 1)
                X_quantized[:, i] = np.digitize(col, bins) - 1
            elif self.quantization_type == "Quantile":
                bins = np.percentile(col, np.linspace(0, 100, self.nbins + 1))
                X_quantized[:, i] = np.digitize(col, bins) - 1
        return X_quantized

    def _select_features(self, X):
        n_features = X.shape[1]
        
        if 0 < self.rsm < 1:
            n_select = int(n_features * self.rsm)
        else:
            n_select = min(n_features, int(self.rsm)) 
        
        if n_select < n_features:
            selected_features = np.random.choice(n_features, size=n_select, replace=False)
            selected_features = np.sort(selected_features)  
            X_sub = X[:, selected_features]
        else:
            selected_features = np.arange(n_features)
            X_sub = X
        
        return X_sub, selected_features

    def _get_bootstrap_indices(self, X, y, gradients):
        n_samples = len(y)

        if self.goss:

            grad_abs = np.abs(gradients)
            threshold = np.percentile(grad_abs, 100 * (1 - self.goss_k))
            large_grad_indices = np.where(grad_abs >= threshold)[0]
            small_grad_indices = np.where(grad_abs < threshold)[0]

            n_small = int(len(small_grad_indices) * self.subsample)
            
            if n_small == 0:
                selected_indices = large_grad_indices
            else:
                small_sampled_indices = np.random.choice(small_grad_indices, size=n_small, replace=False)
                selected_indices = np.concatenate([large_grad_indices, small_sampled_indices])

                adjustment_factor = len(small_grad_indices) / n_small
                gradients[small_sampled_indices] *= adjustment_factor

            return selected_indices

        elif self.bootstrap_type == "Bernoulli":
            mask = np.random.rand(n_samples) < self.subsample
            return np.where(mask)[0]
        elif self.bootstrap_type == "Bayesian":
            weights = (-np.log(np.random.uniform(size=n_samples))) ** self.bagging_temperature
            return np.random.choice(np.arange(n_samples), size=int(self.subsample * n_samples), p=weights / weights.sum())
        else:
            return np.arange(n_samples)


    def partial_fit(self, X, y, z):
        
        X = self._quantize_features(X)
        X_sub, selected_features = self._select_features(X)

        y_transformed = 2 * y - 1
        s = -self.loss_derivative(y_transformed, z)

        bootstrap_indices = self._get_bootstrap_indices(X_sub, y_transformed, s)
        X_bootstrap, y_bootstrap, z_bootstrap = (X_sub[bootstrap_indices], y_transformed[bootstrap_indices], z[bootstrap_indices])
        s_bootstrap = s[bootstrap_indices]

        model = self.base_model_class(**self.base_model_params)
        model.fit(X_bootstrap, s_bootstrap)

        z_new = model.predict(X_sub)  

        gamma = self.find_optimal_gamma(y_transformed, z, z_new)

        self.models.append((model, selected_features))
        self.gammas.append(gamma)

        return z_new, gamma

    def fit(self, X_train, y_train, X_val=None, y_val=None, plot=False):

        train_predictions = np.zeros(y_train.shape[0])
        val_predictions = np.zeros(y_val.shape[0]) if X_val is not None else None

        y_train_transformed = 2 * y_train - 1
        y_val_transformed = 2 * y_val - 1 if y_val is not None else None

        best_val_loss = float('inf')
        no_improvement_rounds = 0

        for i in range(self.n_estimators):
            
            new_predictions, gamma = self.partial_fit(X_train, y_train_transformed, train_predictions)

            train_predictions += self.learning_rate * gamma * new_predictions

            train_loss = self.loss_fn(y_train_transformed, train_predictions)
            self.history["train_loss"].append(train_loss)

            if X_val is not None and y_val is not None:
                X_val_q = self._quantize_features(X_val)
                val_preds_total = np.zeros_like(y_val, dtype=float)

                for (m, feats), g in zip(self.models, self.gammas):
                    val_preds_total += self.learning_rate * g * m.predict(X_val_q[:, feats])
                
                val_loss = self.loss_fn(y_val_transformed, val_preds_total)
                self.history["val_loss"].append(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    self.best_iteration = i + 1  # Save the best iteration
                    no_improvement_rounds = 0
                else:
                    no_improvement_rounds += 1

                if (self.early_stopping_rounds is not None and no_improvement_rounds >= self.early_stopping_rounds):
                    print(f"Early stopping on iteration {i + 1}")
                    break

        if plot:
            self.plot_history()

    def predict_proba(self, X):

        X_q = self._quantize_features(X)
        
        predictions = np.zeros(X.shape[0])
        for (model, feats), gamma in zip(self.models, self.gammas):
            predictions += self.learning_rate * gamma * model.predict(X_q[:, feats])
        
        proba_1 = self.sigmoid(predictions)
        proba_0 = 1 - proba_1
        return np.vstack([proba_0, proba_1]).T

    def find_optimal_gamma(self, y, old_predictions, new_predictions) -> float:

        gammas = np.linspace(start=0, stop=1, num=100)
        losses = [self.loss_fn(y, old_predictions + gamma * new_predictions) for gamma in gammas]

        return gammas[np.argmin(losses)]

    def score(self, X, y):
        y_transformed = 2 * y - 1
        return score(self, X, y_transformed)

    def plot_history(self):
        if "train_loss" in self.history:
            plt.plot(self.history["train_loss"], label="Train Loss")
        if "val_loss" in self.history:
            plt.plot(self.history["val_loss"], label="Validation Loss")

        plt.xlabel("Iterations")
        plt.ylabel("Loss")
        plt.legend()
        plt.title("Training and Validation Loss")
        plt.show()

    @property
    def feature_importances_(self):
        total_importances = np.zeros(self.models[0].feature_importances_.shape)

        for model in self.models:
            total_importances += model.feature_importances_

        average_importances = total_importances / len(self.models)
        normalized_importances = average_importances / average_importances.sum()

        return normalized_importances
