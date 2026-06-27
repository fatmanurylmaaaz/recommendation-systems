import pandas as pd


# Veri setlerini oku
movies = pd.read_csv(
    r"datasets\ml-latest-small\movies.csv"
)

ratings = pd.read_csv(
    r"datasets\ml-latest-small\ratings.csv"
)

# Film ve puan verilerini birleştir
df = pd.merge(movies, ratings, on="movieId")

# Her film için ortalama puan ve toplam oy sayısını hesapla
movie_stats = df.groupby("title").agg(
    average_rating=("rating", "mean"),
    rating_count=("rating", "count")
).reset_index()

# Az oy alan filmleri elemek için minimum oy sayısı belirle
minimum_rating_count = 100

popular_movies = movie_stats[
    movie_stats["rating_count"] >= minimum_rating_count
]

# Popüler filmleri sırala
popular_movies = popular_movies.sort_values(
    by=["average_rating", "rating_count"],
    ascending=False
)

# İlk 10 filmi göster
top_10_movies = popular_movies.head(10)

print("En popüler 10 film:\n")

for index, row in top_10_movies.iterrows():
    print(
        f"{row['title']} | "
        f"Ortalama Puan: {row['average_rating']:.2f} | "
        f"Oy Sayısı: {row['rating_count']}"
    )