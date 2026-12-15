from pathlib import Path
from huggingface_hub import upload_folder

# hf auth login => se connecter avec le token Hugging Face
# hf auth whoami => vérifier l'utilisateur connecté

model_path = Path(__file__).resolve().parent.parent / "results" / "model"

upload_folder(
    folder_path=str(model_path),
    repo_id="Neomac21/atandtberta",
    repo_type="model",
)

print("Modèle publié sur Hugging Face !")