def add_engagement_features(df):
    df['engagement_score'] = (
        df['likes'] + df['shares'] + df['comments']
    ) / df['views']

    df['like_rate'] = df['likes'] / df['views']
    df['share_rate'] = df['shares'] / df['views']
    df['comment_rate'] = df['comments'] / df['views']

    return df
