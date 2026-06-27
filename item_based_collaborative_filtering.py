import pandas as pd
from sklearn.metrics import pairwise_distances


# Veri setlerini oku
movies = pd.read_csv(
    r"datasets\ml-latest-small\movies.csv"
)

ratings = pd.read_csv(
    r"datasets\ml-latest-small\ratings.csv"
)

# Film ve puan verilerini birleştir
df = pd.merge(movies, ratings, on="movieId")

# Gerekli sütunları al
df = df[["userId", "title", "rating"]]

# Film-kullanıcı puan matrisini oluştur
pivot_table = df.pivot_table(
    index="title",
    columns="userId",
    values="rating",
    fill_value=0
)

# Filmler arası uzaklık/benzerlik matrisini oluştur
distance_matrix = pairwise_distances(
    pivot_table,
    metric="correlation"
)

# Film isimlerini listeye çevir
movie_titles = list(pivot_table.index)

# Benzer filmleri aranacak film
movie_title = "Godfather, The (1972)"

# Filmin indeksini bul
movie_index = movie_titles.index(movie_title)

# En yakın 5 filmi bul
similar_movie_indices = distance_matrix[movie_index].argsort()[1:6]

print(f'"{movie_title}" filmine benzer filmler:\n')

for index in similar_movie_indices:
    print(movie_titles[index])