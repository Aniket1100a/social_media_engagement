def region_performance(df):
    return (
        df.groupby("region")["likes"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )
