import cv2
import torch
import numpy as np
import time
from facenet_pytorch import MTCNN, InceptionResnetV1  # Importation du modèle MTCNN et ArcFace
from app.database.connection import users_collection  # ← Corrigé: mongodb au lieu de connection
from app.utils.cosine import cosine_similarity_score

# Initialisation des modèles
detector = MTCNN(keep_all=False, device='cpu')
model = InceptionResnetV1(pretrained='vggface2').eval()

def capture_face():
    """Capture une image depuis la webcam"""
    import time
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        raise Exception("❌ Impossible d'ouvrir la webcam")
    
    print("📸 Initialisation de la caméra (5 secondes)...")
    
    # Attendre 5 secondes et capturer plusieurs frames
    start_time = time.time()
    while (time.time() - start_time) < 5:
        ret, frame = cap.read()
        time.sleep(0.1)
    
    print("✅ Caméra prête !")
    print("📸 Capture dans 3 secondes... Regardez la caméra !")
    
    # Compte à rebours
    for i in range(3, 0, -1):
        print(f"{i}...")
        time.sleep(1)
    
    print("📸 CAPTURE !")
    
    # Capture finale
    ret, frame = cap.read()
    cap.release()
    
    if not ret or frame is None:
        raise Exception("❌ Impossible de capturer l'image")
    
    # Vérifier que l'image n'est pas complètement noire
    if frame.mean() < 10:
        raise Exception("❌ Image trop sombre, vérifiez votre caméra")
    
    # Sauvegarder pour debug
    #cv2.imwrite("/tmp/captured_face.jpg", frame)
    #print(f"✅ Image capturée ! Dimensions: {frame.shape}")
    #print("💡 Vous pouvez voir l'image capturée : /tmp/captured_face.jpg")
    
    return frame


def extract_embedding(image):
    """Extrait l'embedding d'un visage avec MTCNN + ArcFace"""
    # Détection du visage avec MTCNN
    face = detector(image)
    
    if face is None:
        print("❌ Aucun visage détecté dans l'image")
        return None
    
    print("✅ Visage détecté, extraction de l'embedding...")
    
    # Extraction de l'embedding avec ArcFace (InceptionResnetV1)
    with torch.no_grad():
        embedding = model(face.unsqueeze(0))
    
    print("✅ Embedding extrait avec succès !")
    return embedding.squeeze().numpy()

def save_user(username: str, embedding):
    """Sauvegarde un nouvel utilisateur dans MongoDB"""
    try:
        users_collection.insert_one({
            "username": username,
            "embedding": embedding.tolist()
        })
        print(f"✅ Utilisateur '{username}' sauvegardé dans la base de données")
    except Exception as e:
        print(f"❌ Erreur lors de la sauvegarde: {e}")
        raise

def find_all_users():
    """Retourne tous les utilisateurs connus"""
    users = list(users_collection.find())
    print(f"📊 {len(users)} utilisateur(s) trouvé(s) dans la base de données")
    return users

def recognize_face(embedding):
    """Compare un embedding à ceux stockés"""
    known_users = find_all_users()
    
    if not known_users:
        return {
            "error": "Aucun utilisateur enregistré.",
            "status": "no_users"
        }

    known_embeddings = np.array([u["embedding"] for u in known_users])
    known_names = [u["username"] for u in known_users]

    # Calcul des similarités avec tous les utilisateurs connus
    similarities = cosine_similarity_score(embedding, known_embeddings)
    best_match = np.argmax(similarities)
    best_score = similarities[best_match]

    print(f"🔍 Meilleure correspondance: {known_names[best_match]} (score: {best_score:.2f})")

    # Seuil de décision
    if best_score > 0.6:
        return {
            "recognized_user": known_names[best_match], 
            "similarity": float(best_score),
            "status": "success"
        }
    else:
        return {
            "recognized_user": "Inconnu", 
            "similarity": float(best_score),
            "status": "unknown"
        }