def top_hashtags(df, n=10):
    return (
        df.groupby("hashtag")["likes"]
        .mean()
        .sort_values(ascending=False)
        .head(n)
    )
