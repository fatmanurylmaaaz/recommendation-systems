import numpy as np

# LightFM'in bazı sürümlerinde NumPy uyumluluğu için gerekli
np.object = object

from lightfm import LightFM
from lightfm.datasets import fetch_movielens
from lightfm.evaluation import precision_at_k


def recommend_movies(model, data, user_ids, top_n=3):
    """
    Belirtilen kullanıcılar için önerilen filmleri gösterir.
    """

    user_count, item_count = data["train"].shape

    for user_id in user_ids:

        # Kullanıcının daha önce etkileşimde bulunduğu filmler
        watched_movies = data["item_labels"][
            data["train"].tocsr()[user_id].indices
        ]

        # Tüm filmler için tahmini skorları hesapla
        scores = model.predict(
            user_id,
            np.arange(item_count)
        )

        # Skorlara göre filmleri sırala
        recommended_movies = data["item_labels"][
            np.argsort(-scores)
        ]

        print(f"User: {user_id}")
        print("Favorite Movies:")

        for movie in watched_movies[:top_n]:
            print(f"     {movie}")

        print("Recommended Movies:")

        for movie in recommended_movies[:top_n]:
            print(f"     {movie}")

        print()


# MovieLens veri setini yükle
data = fetch_movielens()

# WARP kayıp fonksiyonu kullanan hibrit öneri modeli oluştur
model = LightFM(loss="warp")

# Modeli eğit
model.fit(
    data["train"],
    item_features=data["item_features"]
)

# Precision@5 performans metriğini hesapla
precision = precision_at_k(
    model,
    data["test"],
    k=5
).mean()

print(f"Precision@5: {precision:.4f}\n")

# Örnek kullanıcılar için öneriler üret
recommend_movies(
    model,
    data,
    user_ids=[1, 100, 500],
    top_n=3
)