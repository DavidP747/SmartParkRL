import pandas as pd

def load_cleaned_parking_data(filepath):
    df = pd.read_csv(filepath)
    df.dropna(inplace=True)
    
    # Normalise spaces
    def categorize_spaces(x):
        x = int(x)
        if x < 200: return "Low"
        elif x <= 500: return "Medium"
        else: return "High"

    df['spaces_category'] = df['spaces'].apply(categorize_spaces)

    # Convert price to float
    df['price_numeric'] = df['price'].str.extract(r'(\d+\.\d+|\d+)').astype(float)

    return df
