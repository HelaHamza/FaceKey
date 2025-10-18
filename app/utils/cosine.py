import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def cosine_similarity_score(embedding, known_embeddings):
    """Retourne un tableau de similarités cosinus"""
    return cosine_similarity([embedding], known_embeddings)[0]
