import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import TruncatedSVD
from scipy import sparse

# Optional WoE
try:
    from xverse.transformer import WOE
    WOE_AVAILABLE = True
except ImportError:
    WOE_AVAILABLE = False


def load_data(path):
    """Load raw CSV file."""
    return pd.read_csv(path)


def create_aggregate_features(df):
    """Create customer-level aggregate transaction features."""
    df['Amount'] = df['Amount'].astype(float)

    agg = df.groupby('CustomerId')['Amount'].agg(
        total_amount='sum',
        avg_amount='mean',
        count='count',
        std_amount='std'
    ).reset_index()

    return df.merge(agg, on='CustomerId', how='left')


def extract_datetime_features(df):
    """Split datetime column into hour, day, month, year."""
    datetime_col = 'TransactionStartTime'
    if datetime_col not in df.columns:
        raise KeyError(f"{datetime_col} not found in dataframe!")

    df[datetime_col] = pd.to_datetime(df[datetime_col])
    df['transaction_hour'] = df[datetime_col].dt.hour
    df['transaction_day'] = df[datetime_col].dt.day
    df['transaction_month'] = df[datetime_col].dt.month
    df['transaction_year'] = df[datetime_col].dt.year
    return df


def preprocess_data(df):
    """Main processing pipeline."""

    # Aggregate & datetime features
    df = create_aggregate_features(df)
    df = extract_datetime_features(df)

    # Separate categorical and numerical features
    categorical_features = df.select_dtypes(include=['object']).columns.tolist()
    numerical_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    if 'default' in numerical_features:
        numerical_features.remove('default')

    # Pipelines
    numerical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=True))
    ])

    full_pipeline = ColumnTransformer([
        ('num', numerical_pipeline, numerical_features),
        ('cat', categorical_pipeline, categorical_features)
    ])

    print("Running full feature pipeline...")
    processed_data = full_pipeline.fit_transform(df)

    # Apply WoE if available
    if WOE_AVAILABLE and 'default' in df.columns:
        print("Applying WoE transformation...")
        woe = WOE()
        processed_df = woe.fit_transform(df, df['default'])
    else:
        processed_df = processed_data  # Keep sparse to save memory

    return processed_df


def reduce_dimensions(sparse_matrix, n_components=500):
    """Reduce high-dimensional sparse matrix using TruncatedSVD."""
    print(f"Reducing dimensionality to {n_components} features...")
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    X_reduced = svd.fit_transform(sparse_matrix)  # dense but smaller
    return X_reduced


def main():
    df = load_data("data/raw/data.csv")
    processed_df = preprocess_data(df)

    # Reduce dimensions to prevent memory issues
    X_reduced = reduce_dimensions(processed_df, n_components=500)

    # Save as CSV
    pd.DataFrame(X_reduced).to_csv("data/processed/processed_data.csv", index=False)
    print("Feature engineering completed. Saved to data/processed/processed_data.csv")


if __name__ == "__main__":
    main()
