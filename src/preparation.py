"""Préparation des données House Prices (pensée pour un Random Forest).

Règle d'or : tout ce qui est calculé (médianes, modes, seuils de rareté,
colonnes finales) est APPRIS sur le train dans fit(), puis appliqué tel quel
dans transform() au test interne et au test.csv de Kaggle.
"""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# --- 1. Manquants catégoriels STRUCTURELS (data_description.txt : NA = « pas de ... »)
# colonne -> colonne numérique "ancre" : si l'ancre vaut 0, l'objet n'existe pas -> « Missing »
# ancre None : NA signifie toujours « absent » (pas de ruelle, pas de clôture...)
STRUCTURAL = {
    "Alley": None, "Fence": None, "MiscFeature": None,
    "PoolQC": "PoolArea", "FireplaceQu": "Fireplaces",
    "GarageType": "GarageArea", "GarageFinish": "GarageArea",
    "GarageQual": "GarageArea", "GarageCond": "GarageArea",
    "BsmtQual": "TotalBsmtSF", "BsmtCond": "TotalBsmtSF", "BsmtExposure": "TotalBsmtSF",
    "BsmtFinType1": "TotalBsmtSF", "BsmtFinType2": "TotalBsmtSF",
}

# --- 2. Variables ORDINALES : mapping explicite, du moins bon au meilleur
QUAL = {"Missing": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
FIN = {"Missing": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6}
ORDINALS = {
    **{c: QUAL for c in ["ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC",
                         "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC"]},
    "BsmtExposure": {"Missing": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4},
    "BsmtFinType1": FIN,
    "BsmtFinType2": FIN,
    "GarageFinish": {"Missing": 0, "Unf": 1, "RFn": 2, "Fin": 3},
    "Functional": {"Sal": 0, "Sev": 1, "Maj2": 2, "Maj1": 3, "Mod": 4, "Min2": 5, "Min1": 6, "Typ": 7},
    "LotShape": {"IR3": 0, "IR2": 1, "IR1": 2, "Reg": 3},
    "LandSlope": {"Sev": 0, "Mod": 1, "Gtl": 2},
    "PavedDrive": {"N": 0, "P": 1, "Y": 2},
    "CentralAir": {"N": 0, "Y": 1},
}

# --- 3. Années -> durées (âge au moment de la vente)
YEAR_COLS = {"HouseAge": "YearBuilt", "RemodAge": "YearRemodAdd", "GarageAge": "GarageYrBlt"}

# sous-sol absent : surfaces et nombres = 0
BSMT_NUM = ["BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF", "BsmtFullBath", "BsmtHalfBath"]


class Preparation(BaseEstimator, TransformerMixin):
    """fit() apprend sur le train ; transform() rejoue tout sur n'importe quelles données."""

    def __init__(self, rare_threshold=0.01, quasi_constant=0.995):
        self.rare_threshold = rare_threshold
        self.quasi_constant = quasi_constant

    #  utilitaires
    def _base(self, X):
        X = X.copy()
        if "Id" in X.columns:
            X = X.drop(columns="Id")
        X["MSSubClass"] = X["MSSubClass"].astype(str)   # code de logement, pas une quantité
        # pandas lit la modalité texte "None" de MasVnrType comme NaN : on la restaure
        X["MasVnrType"] = X["MasVnrType"].fillna("None")
        return X

    def _structural_fill(self, X):
        """NaN structurels -> 'Missing' ; vrais manquants -> mode appris sur le train."""
        for col, anchor in STRUCTURAL.items():
            if anchor is None:
                structural = pd.Series(True, index=X.index)
            elif anchor == "TotalBsmtSF":      # sous-sol absent : surface 0, ou ligne entièrement vide
                structural = X[anchor].isna() | (X[anchor] == 0)
            else:                              # ancre NaN => information perdue (vrai manquant)
                structural = X[anchor] == 0
            miss = X[col].isna()
            X.loc[miss & structural, col] = "Missing"
            X.loc[miss & ~structural, col] = self.modes_[col]
        return X

    #  apprentissage
    def fit(self, X, y=None):
        X = self._base(X)
        num_cols = X.select_dtypes(include="number").columns
        cat_cols = X.select_dtypes(exclude="number").columns

        # Paramètres d'imputation appris pour TOUTES les colonnes (pas seulement celles
        # qui ont des trous dans le train) : indispensable pour test.csv
        self.modes_ = {c: X[c].mode(dropna=True)[0] for c in cat_cols}
        self.medians_ = X[num_cols].median()
        self.lotfront_by_nb_ = X.groupby("Neighborhood")["LotFrontage"].median()

        # variables quasi constantes (filtre)
        top = {c: X[c].value_counts(normalize=True, dropna=False).iloc[0] for c in X.columns}
        self.dropped_constant_ = [c for c, p in top.items() if p >= self.quasi_constant]

        # modalités fréquentes des nominales (seuil calculé sur le train, après
        # remplissage des manquants structurels)
        Xs = self._structural_fill(X.copy())
        self.nominal_cols_ = [c for c in cat_cols
                              if c not in ORDINALS and c not in self.dropped_constant_]
        self.frequent_ = {}
        for c in self.nominal_cols_:
            freq = Xs[c].fillna(self.modes_[c]).value_counts(normalize=True)
            self.frequent_[c] = set(freq[freq >= self.rare_threshold].index)

        # colonnes finales (après one-hot) apprises sur le train
        self.columns_ = list(self._dummies(self._clean(X)).columns)
        return self

    #  transformation
    def _clean(self, X):
        """X doit déjà être passé par _base()."""
        X = self._structural_fill(X.copy())

        # indicateurs de manquant (avant imputation)
        X["LotFrontage_na"] = X["LotFrontage"].isna().astype(int)
        X["GarageYrBlt_na"] = X["GarageYrBlt"].isna().astype(int)

        # LotFrontage : médiane du quartier (apprise sur le train), sinon médiane globale
        nb_med = X["Neighborhood"].map(self.lotfront_by_nb_)
        X["LotFrontage"] = X["LotFrontage"].fillna(nb_med).fillna(self.medians_["LotFrontage"])

        # absence = 0 (placage de maçonnerie, sous-sol)
        X["MasVnrArea"] = X["MasVnrArea"].fillna(0)
        for c in BSMT_NUM:
            X[c] = X[c].fillna(0)

        # années -> durées (jamais négatives ; garage absent -> 0 + indicateur _na)
        for new, old in YEAR_COLS.items():
            X[new] = (X["YrSold"] - X[old]).fillna(0).clip(lower=0)
        X = X.drop(columns=list(YEAR_COLS.values()))

        # imputation restante : modes / médianes du TRAIN
        for c, m in self.modes_.items():
            if c in X.columns:
                X[c] = X[c].fillna(m)
        for c, m in self.medians_.items():
            if c in X.columns:
                X[c] = X[c].fillna(m)

        # ordinales -> nombres (mapping explicite)
        for c, mapping in ORDINALS.items():
            X[c] = X[c].map(mapping).fillna(0).astype(int)

        # quasi constantes supprimées
        X = X.drop(columns=[c for c in self.dropped_constant_ if c in X.columns])

        # modalités rares ou inconnues -> « Rare »
        for c in self.nominal_cols_:
            X[c] = X[c].where(X[c].isin(self.frequent_[c]), "Rare")
        return X

    @staticmethod
    def _dummies(X):
        return pd.get_dummies(X, dtype=int)

    def transform(self, X):
        Xt = self._dummies(self._clean(self._base(X)))
        return Xt.reindex(columns=self.columns_, fill_value=0)
