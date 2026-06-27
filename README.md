# Recommendation Systems

This project demonstrates four different recommendation system approaches implemented in Python using movie datasets.

![Recommendation System Types](images/recommendation_system_types.png)

## Implemented Recommendation Techniques

### 1. Popularity-Based Filtering

Popularity-based recommendation systems suggest items according to overall user trends and popularity.

**Approach:**

* Calculate average movie ratings.
* Calculate rating counts.
* Filter movies with insufficient ratings.
* Recommend highly rated and frequently rated movies.

**Dataset**

* MovieLens Latest Small

**File:**

```text
popularity_based_filtering.py
```

---

### 2. Content-Based Filtering

Content-based recommendation systems recommend items based on their content characteristics.

In this project, movie overviews are converted into numerical vectors using TF-IDF and similarity scores are calculated.

**Techniques Used**

* TF-IDF Vectorization
* Cosine Similarity (Linear Kernel)

**Dataset**

* Movies Metadata Dataset

**File**

```text
content_based_filtering.py
```

---

### 3. Item-Based Collaborative Filtering

Collaborative filtering assumes that users with similar preferences tend to like similar items.

This implementation uses movie ratings provided by MovieLens users.

**Techniques Used**

* Pivot Tables
* Correlation Distance
* Pairwise Distances

**Dataset**

* MovieLens Latest Small

**File**

```text
item_based_collaborative_filtering.py
```

---

### 4. Hybrid Recommendation System

Hybrid recommendation systems combine collaborative and content-based methods to overcome the limitations of individual approaches.

This implementation uses the LightFM library.

**Techniques Used**

* Matrix Factorization
* WARP Loss
* Precision@K Evaluation

**Dataset**

* MovieLens 100K (loaded using LightFM fetch_movielens())

**File**

```text
hybrid_recommendation_system.py
```

---

## Project Structure

```text
recommendation-systems/
│
├── images/
│   └── recommendation_system_types.png
│
├── datasets/
│   ├── archive/
│   │   └── movies_metadata.csv
│   │
│   └── ml-latest-small/
│       ├── links.csv
│       ├── movies.csv
│       ├── ratings.csv
│       ├── tags.csv
│       └── README.txt
│
├── popularity_based_filtering.py
├── content_based_filtering.py
├── item_based_collaborative_filtering.py
├── hybrid_recommendation_system.py
│
├── requirements.txt
└── README.md
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/fatmanurylmaaaz/recommendation-systems.git
cd recommendation-systems
```

Install dependencies:

```bash
pip install -r requirements.txt
```
---

## Usage

Run any recommendation algorithm:

```bash
python popularity_based_filtering.py
```

```bash
python content_based_filtering.py
```

```bash
python item_based_collaborative_filtering.py
```

```bash
python hybrid_recommendation_system.py
```

---

## Datasets

### MovieLens Latest Small

Used for:

* Popularity-Based Filtering
* Item-Based Collaborative Filtering

Dataset Source:
https://grouplens.org/datasets/movielens/

---

### Movies Metadata Dataset

Used for:

* Content-Based Filtering

Dataset Source:
https://www.kaggle.com/datasets/fajim123/movies-metadata

---

## References

### Recommendation Systems

Wikipedia:
https://en.wikipedia.org/wiki/Recommender_system

Netflix Recommendation System:
https://help.netflix.com/tr/node/100639

---

### TF-IDF

TF-IDF Explanation:
https://www.turhost.com/blog/tf-idf-nedir/

Detailed TF-IDF Documentation:
https://rpubs.com/suatatan/tfidf

---

### LightFM

Official Documentation:
https://making.lyst.com/lightfm/docs/

---

### Sparse Matrix

Sparse Matrix Explanation:
https://bayramadali.wordpress.com/seyrek-matris-sparse-matrix/

---

## Author

Developed as part of a personal study project on recommendation system algorithms and their practical implementation in Python.

The project includes implementations of:

- Popularity-Based Filtering
- Content-Based Filtering
- Item-Based Collaborative Filtering
- Hybrid Recommendation Systems (LightFM)
