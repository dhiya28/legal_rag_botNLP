# app.py
import streamlit as st

# 🔁 Change this import to match where ask_legal_bot is defined.
# Example:
#   from legal_rag_chatbot import ask_legal_bot
#   from notebook_export import ask_legal_bot
from legal_rag_chatbot import ask_legal_bot


def main():
    st.set_page_config(
        page_title="Chatbot juridique – Droit du travail",
        page_icon="⚖️",
        layout="wide",
    )

    st.title("⚖️ Chatbot juridique – Droit du travail (RAG)")

    st.markdown(
        """
        Ce chatbot répond à des questions **simples** en droit du travail français  
        en s'appuyant sur un pipeline **RAG** (documents légaux + recherche de passages).

        > ℹ️ Projet pédagogique – ne remplace pas un avis d'avocat ou de juriste.
        """
    )

    question = st.text_area(
        "Pose ta question :",
        placeholder="Ex : Mon employeur peut-il installer des caméras qui filment en permanence mon poste de travail ?",
        height=120,
    )

    if st.button("Poser la question"):
        if not question.strip():
            st.warning("Merci d'entrer une question.")
            return

        with st.spinner("Analyse de la question et recherche dans le corpus..."):
            result = ask_legal_bot(question.strip())

        # Ton ask_legal_bot renvoie soit une string, soit (answer, passages)
        if isinstance(result, tuple) and len(result) == 2:
            answer, passages = result

            st.subheader("🧾 Réponse du chatbot")
            st.write(answer)

            # Affichage des passages utilisés (si dispo)
            if passages:
                with st.expander("🔎 Passages utilisés (explicabilité)"):
                    for p in passages:
                        source = p.get("source", "N/A")
                        score = p.get("score", None)
                        text = p.get("text", "")

                        if isinstance(score, (int, float)):
                            score_txt = f"{score:.2f}"
                        else:
                            score_txt = "N/A"

                        st.markdown(
                            f"**Source :** `{source}` – score: `{score_txt}`  \n"
                            f"**Extrait :** {text[:700]}{'...' if len(text) > 700 else ''}"
                        )
        else:
            # Cas où ask_legal_bot renvoie juste une string
            st.subheader("🧾 Réponse du chatbot")
            st.write(result)


if __name__ == "__main__":
    main()
