def platform_summary(df):
    return (
        df.groupby("platform")[["views", "likes", "shares", "comments", "engagement_score"]]
        .mean()
        .reset_index()
    )
