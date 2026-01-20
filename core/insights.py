def generate_insights(df):
    top_platform = df.groupby("platform")["likes"].mean().idxmax()
    top_hashtag = df.groupby("hashtag")["likes"].mean().idxmax()
    avg_engagement = df["engagement_score"].mean()

    return {
        "top_platform": top_platform,
        "top_hashtag": top_hashtag,
        "avg_engagement": round(avg_engagement, 4)
    }
