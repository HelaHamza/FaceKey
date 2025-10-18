from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import os
from dotenv import load_dotenv
from pymongo import MongoClient

# Charger les variables d'environnement
load_dotenv()

# Import du router
from app.controllers.user_controller import router as user_router

app = FastAPI(title="Facial Recognition API (MTCNN + ArcFace + MVC)")

# Configuration MongoDB
MONGODB_URI = os.getenv("MONGODB_URI")
client = MongoClient(MONGODB_URI)
db = client["facial_recognition_db"]

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routes
app.include_router(user_router)

@app.get("/")
async def root():
    return {"message": "Bienvenue dans le système de reconnaissance faciale (MVC)"}

@app.get("/health")
async def health_check():
    """Vérifier l'état de l'API et de MongoDB"""
    try:
        # Test de connexion MongoDB
        client.admin.command('ping')
        return {
            "status": "healthy",
            "database": "connected",
            "message": "✅ MongoDB connecté avec succès"
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "database": "disconnected",
            "error": str(e)
        }

@app.get("/test")
async def get_test_page():
    """Page de test de l'API"""
    file_path = os.path.join(os.path.dirname(__file__), "..", "test_face.html")
    return FileResponse(file_path)

# Événements de démarrage et d'arrêt
@app.on_event("startup")
async def startup_event():
    """Exécuté au démarrage de l'application"""
    try:
        client.admin.command('ping')
        print("✅ Connexion MongoDB réussie !")
    except Exception as e:
        print(f"❌ Erreur MongoDB : {e}")

@app.on_event("shutdown")
async def shutdown_event():
    """Exécuté à l'arrêt de l'application"""
    client.close()
    print("👋 Connexion MongoDB fermée")