import os
import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "..", "dataset", "spotify_dataset.csv")


NUMERIC_COLS = [
    "Streams",
    "Artist Followers",
    "Popularity",
    "Danceability",
    "Energy",
    "Loudness",
    "Speechiness",
    "Acousticness",
    "Liveness",
    "Tempo",
    "Duration (ms)",
    "Valence"
]


IMPORTANT_COLS = [
    "Song Name",
    "Artist",
    "Genre",
    "Streams",
    "Popularity",
    "Danceability",
    "Energy",
    "Acousticness",
    "Tempo",
    "Valence",
    "Chord"
]


def load_dataset():
    df = pd.read_csv(DATASET_PATH)
    return df


def format_numeric_data(df):
    df = df.copy()

    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace(",", "", regex=False)
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def handle_missing_value(df, method="drop"):
    df = df.copy()

    if method == "mean":
        for col in NUMERIC_COLS:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].mean())

        df = df.dropna(subset=["Song Name", "Artist", "Genre", "Chord"])

    else:
        df = df.dropna(subset=IMPORTANT_COLS)

    return df


def remove_duplicate(df):
    return df.drop_duplicates()


def remove_outliers_iqr(df):
    df_clean = df.copy()

    outlier_cols = [
        "Streams",
        "Popularity",
        "Danceability",
        "Energy",
        "Acousticness",
        "Tempo",
        "Valence"
    ]

    for col in outlier_cols:
        if col in df_clean.columns:
            q1 = df_clean[col].quantile(0.25)
            q3 = df_clean[col].quantile(0.75)
            iqr = q3 - q1

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            df_clean = df_clean[
                (df_clean[col] >= lower) &
                (df_clean[col] <= upper)
            ]

    return df_clean


def normalize_data(df):
    df = df.copy()

    scale_cols = [
        "Streams",
        "Popularity",
        "Danceability",
        "Energy",
        "Acousticness",
        "Tempo",
        "Valence"
    ]

    existing_cols = [col for col in scale_cols if col in df.columns]

    scaler = MinMaxScaler()
    df[existing_cols] = scaler.fit_transform(df[existing_cols])

    return df


def parse_genre(genre):
    genre = str(genre)
    genre = genre.replace("[", "").replace("]", "").replace("'", "")
    return [g.strip() for g in genre.split(",") if g.strip() != ""]


def categorize_low_medium_high(x, low_label, medium_label, high_label):
    if x >= 0.66:
        return high_label
    elif x >= 0.33:
        return medium_label
    return low_label


def feature_engineering(df):
    df = df.copy()

    df["Genre_List"] = df["Genre"].apply(parse_genre)

    df["Popularity_Category"] = df["Popularity"].apply(
        lambda x: categorize_low_medium_high(
            x,
            "Low Popularity",
            "Medium Popularity",
            "High Popularity"
        )
    )

    df["Energy_Category"] = df["Energy"].apply(
        lambda x: categorize_low_medium_high(
            x,
            "Low Energy",
            "Medium Energy",
            "High Energy"
        )
    )

    df["Danceability_Category"] = df["Danceability"].apply(
        lambda x: categorize_low_medium_high(
            x,
            "Low Danceability",
            "Moderate Danceability",
            "Danceable"
        )
    )

    df["Acousticness_Category"] = df["Acousticness"].apply(
        lambda x: categorize_low_medium_high(
            x,
            "Low Acousticness",
            "Medium Acousticness",
            "High Acousticness"
        )
    )

    df["Tempo_Category"] = df["Tempo"].apply(
        lambda x: categorize_low_medium_high(
            x,
            "Slow Tempo",
            "Medium Tempo",
            "Fast Tempo"
        )
    )

    df["Mood_Category"] = df["Valence"].apply(
        lambda x: categorize_low_medium_high(
            x,
            "Sad Mood",
            "Neutral Mood",
            "Happy Mood"
        )
    )

    df["Streams_Category"] = df["Streams"].apply(
        lambda x: categorize_low_medium_high(
            x,
            "Low Streams",
            "Medium Streams",
            "High Streams"
        )
    )

    return df


def create_transactions(df):
    transactions = []

    for _, row in df.iterrows():
        items = []

        items.extend(row["Genre_List"])

        items.append(row["Popularity_Category"])
        items.append(row["Energy_Category"])
        items.append(row["Danceability_Category"])
        items.append(row["Acousticness_Category"])
        items.append(row["Tempo_Category"])
        items.append(row["Mood_Category"])
        items.append(row["Streams_Category"])
        items.append("Chord_" + str(row["Chord"]))

        transactions.append(items)

    return transactions


def run_apriori(
    missing_method="drop",
    outlier_method="keep",
    min_support=0.05,
    min_confidence=0.5,
    min_zhang=0.0
):
    df_raw = load_dataset()
    total_raw = len(df_raw)

    df = format_numeric_data(df_raw)
    df = handle_missing_value(df, method=missing_method)
    df = remove_duplicate(df)

    total_after_cleaning = len(df)

    if outlier_method == "remove":
        df = remove_outliers_iqr(df)

    total_after_outlier = len(df)

    df = normalize_data(df)
    df = feature_engineering(df)

    transactions = create_transactions(df)

    te = TransactionEncoder()
    encoded = te.fit(transactions).transform(transactions)
    df_encoded = pd.DataFrame(encoded, columns=te.columns_)

    frequent_itemsets = apriori(
        df_encoded,
        min_support=min_support,
        use_colnames=True
    )

    if frequent_itemsets.empty:
        return {
            "summary": {
                "total_raw": total_raw,
                "total_after_cleaning": total_after_cleaning,
                "total_after_outlier": total_after_outlier,
                "total_removed": total_raw - total_after_outlier,
                "frequent_itemsets": 0,
                "total_rules": 0,
                "avg_support": 0,
                "avg_confidence": 0,
                "avg_lift": 0,
                "avg_leverage": 0,
                "avg_conviction": 0,
                "avg_zhangs_metric": 0,
            },
            "rules": [],
            "recommendation_items": []
        }

    rules = association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=min_confidence
    )

    if rules.empty:
        rules_view = pd.DataFrame()
    else:
        if "zhangs_metric" in rules.columns:
            rules = rules[rules["zhangs_metric"] >= min_zhang]

        rules = rules.sort_values(by=["lift", "confidence"], ascending=False)

        rules["antecedents"] = rules["antecedents"].apply(lambda x: ", ".join(list(x)))
        rules["consequents"] = rules["consequents"].apply(lambda x: ", ".join(list(x)))

        selected_cols = [
            "antecedents",
            "consequents",
            "support",
            "confidence",
            "lift",
            "leverage",
            "conviction"
        ]

        if "zhangs_metric" in rules.columns:
            selected_cols.append("zhangs_metric")

        rules_view = rules[selected_cols].replace([np.inf, -np.inf], 9999)

    if rules_view.empty:
        rules_records = []
    else:
        rules_records = rules_view.head(50).to_dict("records")

    recommendation_items = []

    if not rules_view.empty:
        unique_antecedents = set()

        for item in rules_view["antecedents"].head(100):
            for part in str(item).split(","):
                clean_item = part.strip()
                if clean_item:
                    unique_antecedents.add(clean_item)

        recommendation_items = sorted(list(unique_antecedents))[:50]

    summary = {
        "total_raw": total_raw,
        "total_after_cleaning": total_after_cleaning,
        "total_after_outlier": total_after_outlier,
        "total_removed": total_raw - total_after_outlier,
        "frequent_itemsets": len(frequent_itemsets),
        "total_rules": len(rules_view),
        "avg_support": float(rules_view["support"].mean()) if not rules_view.empty else 0,
        "avg_confidence": float(rules_view["confidence"].mean()) if not rules_view.empty else 0,
        "avg_lift": float(rules_view["lift"].mean()) if not rules_view.empty else 0,
        "avg_leverage": float(rules_view["leverage"].mean()) if not rules_view.empty else 0,
        "avg_conviction": float(rules_view["conviction"].mean()) if not rules_view.empty else 0,
        "avg_zhangs_metric": float(rules_view["zhangs_metric"].mean()) if "zhangs_metric" in rules_view.columns and not rules_view.empty else 0,
    }

    return {
        "summary": summary,
        "rules": rules_records,
        "recommendation_items": recommendation_items
    }


def get_recommendations(rules, selected_item):
    if not selected_item:
        return []

    recommendations = []

    for rule in rules:
        antecedent = str(rule["antecedents"])

        if selected_item.lower() in antecedent.lower():
            recommendations.append({
                "input": selected_item,
                "recommendation": rule["consequents"],
                "confidence": rule["confidence"],
                "lift": rule["lift"],
                "support": rule["support"]
            })

    return recommendations[:10]