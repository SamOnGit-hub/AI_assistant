from pypdf import PdfReader
import json
from openai import OpenAI
import os
from dotenv import load_dotenv
import numpy as np




load_dotenv()

client = OpenAI(
    api_key= os.getenv("OPENAI_API_KEY")
)

class RAG():
    """Handles PDF loading, embedding generation, retrieval, and context building."""

    def load_pdf(self):
    
        text = ""

        reader = PdfReader("rich-dad-poor-dad.pdf")


        for pagers in reader.pages:
            text += pagers.extract_text()

        return text

    def chunks(self, text):
        

        chunks = [text[i:i+500]
                for i in range(0, len(text), 500)]


        with open("chunks_of_dad.json","w", encoding="utf-8")as file:
            json.dump(chunks, file, indent=4)

        return chunks
    
    def create_embedding(self, chunk):

        response = client.embeddings.create(
            model = "text-embedding-3-small",
            input = chunk
        )


        embedding = response.data[0].embedding

        return embedding
    
    def embed_all_chunks(self, chunks):
        
        all_embd = []
        
        for chunk in chunks:
            embedding = self.create_embedding(chunk)
            all_embd.append({
                "text": chunk,
                "embedding": embedding
                })
        return all_embd
    
    def save_embedding(self, all_embd):
        with open("rich-dad-poor-dad.json", "w")as file:
            json.dump(all_embd, file)


    def query_embd(self, query):
        query_embedding = self.create_embedding(query)
        return query_embedding


    def cosine_similarity(self, a, b):
        a = np.array(a)
        b = np.array(b)

        return np.dot(a,b)/(
             np.linalg.norm(a) * np.linalg.norm(b)
        )


    def similarity(self, query_embd, all_embd):
        """Return chunks ranked by cosine similarity."""

        result = []

        for item in all_embd:
            score = self.cosine_similarity(
                query_embd,
                item["embedding"]
            )
            result.append({
                "text" : item["text"],
                "score": score
            })

        result.sort(
            key=lambda x: x["score"],
            reverse=True)

        return result
    


    def load_embedding(self):
        if os.path.exists("rich-dad-poor-dad.json"):

            with open("rich-dad-poor-dad.json", "r")as file:
                return json.load(file)
        else:
            print("Embedding file not found")


            
    def build_context(self, result):
        context = ""
        for item in result[:3]:
            context += item["text"]+ "\n\n"

        return(context)
    




# rag = RAG()
# text = rag.load_pdf()
# chunks = rag.chunks(text)
# all_embd = rag.embed_all_chunks(chunks)
# rag.save_embedding(all_embd)

# print(len(all_embd))
# print(all_embd[:3])

# print(len(all_embd))
# print(all_embd[0]["text"][:100])
# print(all_embd[0]["embedding"])