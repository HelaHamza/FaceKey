from fastapi import APIRouter, HTTPException
from app.services.face_service import (
    capture_face, 
    extract_embedding, 
    save_user, 
    recognize_face
)

router = APIRouter(prefix="/user", tags=["User"])

@router.post("/register/{username}")
async def register_user(username: str):
    """
    Enregistre un nouvel utilisateur avec reconnaissance faciale
    
    Args:
        username: Nom d'utilisateur unique
    
    Returns:
        Message de confirmation
    """
    try:
        # Capture du visage
        image = capture_face()
        
        # Extraction de l'embedding
        embedding = extract_embedding(image)
        
        if embedding is None:
            raise HTTPException(
                status_code=400, 
                detail="Aucun visage détecté. Veuillez réessayer."
            )
        
        # Sauvegarde dans la base de données
        save_user(username, embedding)
        
        return {
            "message": f"Utilisateur {username} enregistré avec succès",
            "status": "success"
        }
    
    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Erreur lors de l'enregistrement: {str(e)}"
        )

@router.get("/recognize")
async def recognize_user():
    """
    Reconnaît un utilisateur par son visage
    
    Returns:
        Nom de l'utilisateur reconnu et score de similarité
    """
    try:
        # Capture du visage
        image = capture_face()
        
        # Extraction de l'embedding
        embedding = extract_embedding(image)
        
        if embedding is None:
            raise HTTPException(
                status_code=400, 
                detail="Aucun visage détecté. Veuillez réessayer."
            )
        
        # Reconnaissance
        result = recognize_face(embedding)
        
        return result
    
    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Erreur lors de la reconnaissance: {str(e)}"
        )