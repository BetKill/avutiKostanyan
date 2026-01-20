import logging

import pandas as pd
import lightgbm as lgb

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from scipy.sparse import hstack


# =========================
# Логирование
# =========================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# =========================
# Утилиты
# =========================

def build_text(df: pd.DataFrame) -> pd.Series:
    """Объединение текстовых полей в одну строку."""
    return (
        df["query_text"].fillna("") + " "
        + df["Title"].fillna("") + " "
        + df["DescriptionRu"].fillna("")
    )


def freq_encode(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    column: str
) -> None:
    """Frequency encoding для категориального признака."""
    freq = train_df[column].value_counts()
    train_df[f"{column}_freq"] = train_df[column].map(freq)
    test_df[f"{column}_freq"] = test_df[column].map(freq)


# =========================
# Основной pipeline
# =========================

def main() -> None:
    logger.info("Загрузка данных")

    train = pd.read_parquet("data/train_df.pq")
    test = pd.read_parquet("data/test_df.pq")

    target = train["item_contact"]

    # ---------------------
    # Текстовые признаки
    # ---------------------

    logger.info("Формирование текстовых признаков")

    train["text"] = build_text(train)
    test["text"] = build_text(test)

    tfidf = TfidfVectorizer(
        max_features=50_000,
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.9
    )

    logger.info("TF-IDF: fit_transform train")
    x_text_train = tfidf.fit_transform(train["text"])

    logger.info("TF-IDF: transform test")
    x_text_test = tfidf.transform(test["text"])

    # ---------------------
    # Frequency Encoding
    # ---------------------

    logger.info("Frequency encoding категориальных признаков")

    freq_columns = [
        "query_id",
        "item_id",
        "seller_id",
        "serp_query_cat",
        "item_cat_id",
        "serp_query_loc",
        "item_loc",
    ]

    for col in freq_columns:
        freq_encode(train, test, col)

    # ---------------------
    # Числовые признаки
    # ---------------------

    numeric_columns = (
        [
            "price",
            "item_query_click_conv",
        ]
        + [f"{col}_freq" for col in freq_columns]
    )

    train[numeric_columns] = train[numeric_columns].fillna(0)
    test[numeric_columns] = test[numeric_columns].fillna(0)

    # ---------------------
    # Feature matrix
    # ---------------------

    logger.info("Формирование финальной матрицы признаков")

    x_train = hstack([
        x_text_train,
        train[numeric_columns].values
    ])

    x_test = hstack([
        x_text_test,
        test[numeric_columns].values
    ])

    # ---------------------
    # Валидация
    # ---------------------

    logger.info("Train / validation split")

    x_tr, x_val, y_tr, y_val = train_test_split(
        x_train,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target
    )

    logger.info("Обучение модели (валидация)")

    model = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )

    model.fit(x_tr, y_tr)

    logger.info("Оценка ROC-AUC на валидации")

    val_pred = model.predict_proba(x_val)[:, 1]
    roc_auc = roc_auc_score(y_val, val_pred)

    logger.info("Validation ROC-AUC: %.5f", roc_auc)

    # ---------------------
    # Обучение на всём train
    # ---------------------

    logger.info("Переобучение модели на всём train")

    model.fit(x_train, target)

    # ---------------------
    # Предсказания
    # ---------------------

    logger.info("Предсказания для test")

    test["item_contact"] = model.predict_proba(x_test)[:, 1]

    # ---------------------
    # Сохранение результата
    # ---------------------

    logger.info("Сохранение solution.csv")

    test[["query_id", "item_id", "item_contact"]].to_csv(
        "solution.csv",
        index=False
    )

    logger.info("Готово. Файл solution.csv сохранён")


if __name__ == "__main__":
    main()
