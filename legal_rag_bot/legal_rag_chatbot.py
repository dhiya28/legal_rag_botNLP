# legal_rag_chatbot.py
"""
RAG chatbot juridique - Droit du travail (version locale, gratuite)
- Utilise un index FAISS + meta.pkl déjà construits
- Embeddings : paraphrase-multilingual-MiniLM-L12-v2
- Génération : google/flan-t5-small (Hugging Face, local)
"""

from pathlib import Path
import pickle
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer
from transformers import pipeline


# Dossiers
BASE_DIR = Path(__file__).resolve().parent
INDEX_DIR = BASE_DIR / "index"


# --------- Chargement des ressources (index, modèles) ---------

def _load_index_and_metadata():
    index_path = INDEX_DIR / "faiss.index"
    meta_path = INDEX_DIR / "meta.pkl"

    if not index_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Index ou métadonnées introuvables dans {INDEX_DIR}. "
            f"Fichiers attendus : 'faiss.index' et 'meta.pkl'."
        )

    index = faiss.read_index(str(index_path))
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)

    return index, meta


# On met en cache global pour ne pas recharger à chaque appel
_index, _meta = _load_index_and_metadata()

_embed_model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

_generator = pipeline(
    "text2text-generation",
    model="google/flan-t5-small",
)


# --------- Fonctions RAG ---------

def _retrieve_passages(query: str, top_k: int = 5):
    """
    Retourne les top_k passages les plus proches de la requête.
    """
    query_emb = _embed_model.encode([query]).astype("float32")
    faiss.normalize_L2(query_emb)

    scores, ids = _index.search(query_emb, top_k)
    scores = scores[0]
    ids = ids[0]

    results = []
    for score, idx in zip(scores, ids):
        if idx == -1:
            continue
        chunk_meta = _meta[idx]
        results.append(
            {
                "score": float(score),
                "text": chunk_meta["text"],
                "source": chunk_meta.get("source", "N/A"),
                "path": chunk_meta.get("path", ""),
                "chunk_id": chunk_meta.get("chunk_id", idx),
            }
        )
    return results


def _build_context_block(passages, max_chars: int = 4000):
    """
    Construit un bloc de contexte texte à partir des passages récupérés.
    """
    parts = []
    for i, p in enumerate(passages, 1):
        parts.append(
            f"[PASSAGE {i}] (source: {p['source']}, score={p['score']:.2f})\n{p['text']}\n"
        )
    ctx = "\n\n".join(parts)
    return ctx[:max_chars]  # on limite pour le petit modèle T5


def _generate_answer(question: str, passages):
    """
    Génère la réponse juridique à partir des passages + question en utilisant flan-t5.
    """
    context_block = _build_context_block(passages)

    prompt = (
        "Tu es un assistant juridique spécialisé en droit du travail français. "
        "Ton rôle est de répondre à la question de l'utilisateur de manière juridique, "
        "et NON de simplement traduire ou reformuler la question.\n\n"
        "Tu dois :\n"
        "- t'appuyer UNIQUEMENT sur le contexte fourni,\n"
        "- donner une réponse structurée et compréhensible,\n"
        "- citer les sources (nom du document, type de texte, etc.),\n"
        "- préciser si tu n'as pas assez d'informations.\n\n"
        "Contexte juridique (extraits) :\n"
        f"{context_block}\n\n"
        "Question de l'utilisateur :\n"
        f"{question}\n\n"
        "Réponse juridique (ne traduis pas la question, répond-y clairement) :"
    )

    out = _generator(
        prompt,
        max_new_tokens=256,
        do_sample=False,
    )[0]["generated_text"]

    return out.strip()


# --------- Fonction principale appelée par Streamlit ---------

SIMILARITY_THRESHOLD = 0.45


def ask_legal_bot(question: str):
    """
    Fonction principale utilisée par l'app Streamlit.

    Retourne soit :
      - une string (message d'erreur / hors périmètre)
      - soit (answer, passages)
    """
    question = (question or "").strip()
    if not question:
        return "Merci d'entrer une question."

    passages = _retrieve_passages(question, top_k=5)
    if not passages:
        return "Je ne dispose pas d'informations suffisantes dans mon corpus pour répondre avec fiabilité."

    best_score = max(p["score"] for p in passages)
    if best_score < SIMILARITY_THRESHOLD:
        return "Je ne dispose pas d'informations suffisamment pertinentes dans mon corpus pour répondre de manière fiable (hors périmètre)."

    answer = _generate_answer(question, passages)
    return answer, passages


if __name__ == "__main__":
    # Petit test en ligne de commande
    q = "Quel est le délai de préavis en cas de démission en CDI ?"
    res = ask_legal_bot(q)
    print("Question:", q)
    print("Résultat:", res)
