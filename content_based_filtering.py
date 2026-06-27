import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


# Veri setini oku
data = pd.read_csv(
    r"datasets\archive\movies_metadata.csv",
    low_memory=False
)

# Gerekli sütunları al
df = data[["id", "title", "overview"]].copy()

# Boş açıklamaları doldur
df["overview"] = df["overview"].fillna("")

# TF-IDF vektörlerini oluştur
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(df["overview"])

# Film açıklamaları arasındaki benzerliği hesapla
similarity_matrix = linear_kernel(tfidf_matrix, tfidf_matrix)

# Film isimleri ile indeksleri eşleştir
movie_indices = pd.Series(df.index, index=df["title"]).drop_duplicates()

# Benzer filmleri aranacak film
movie_title = "Toy Story"

# Filmin indeksini bul
movie_index = movie_indices[movie_title]

# Benzerlik skorlarını al
similar_movies = list(enumerate(similarity_matrix[movie_index]))

# Benzerlik skorlarına göre sırala
similar_movies = sorted(
    similar_movies,
    key=lambda x: x[1],
    reverse=True
)

# İlk film kendisi olduğu için atla ve ilk 5 öneriyi al
top_movies = similar_movies[1:6]

# Film indekslerini çıkar
recommended_indices = [movie[0] for movie in top_movies]

# Önerilen filmleri yazdır
recommended_movies = df["title"].iloc[recommended_indices]

print(f'"{movie_title}" filmine önerilen benzer filmler:\n')

for movie in recommended_movies:
    print(movie)