from openai import OpenAI
from tavily import TavilyClient
import os 
from dotenv import load_dotenv
import json
from rag import RAG


load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

Tavily_Client = TavilyClient(api_key=TAVILY_API_KEY)
client = OpenAI(api_key=OPENAI_API_KEY)

def search_tool(query):

    print("searching....")

    response = Tavily_Client.search(
        query=query,
        max_results= 3
        )


    return response["results"]


class LLmservice():

    def summarize(self, query, results, memory_text, facts_text, context):

        summary = ""

        for result in results:
            summary += f" title: {result['title']}\n content: {result['content']}\n url:{result['url']}\n"
            
    
        prompt = f"""
        You are an AI assistant.

        Use information in this order:

        1. User Facts
        2. Conversation History
        3. PDF Context

        If the answer cannot be found in any of them,
        say:
        "I do not know."

        Rules:
        - Maximum 150 words. This is a hard limit.
        - Write in plain prose, no bullet points, no headers, no bold text.
        - Do not cite sources inline (no "[Medium]", "[IBM]", etc.) — just answer naturally.
        - Be direct and concise.

        pdf context 
        {context}

        user's facts 
        {facts_text}

        Conversation History:
        {memory_text}

        question:
        {query}

        Search result:
        {summary}
    """
        return prompt
    

    
    def generate(self, prompt):

        responses = client.responses.create(
            model = "gpt-5",
            input = prompt,
            max_output_tokens = 1000,
            reasoning = {"effort": "low"}
        )
        return responses.output_text



class ResearchAgent():

    def __init__(self):

        self.llm = LLmservice()
        self.rag = RAG()

        # Load precomputed embeddings to avoid regenerating them every run
        self.all_embd = self.rag.load_embedding()
        if self.all_embd is None:
            raise FileNotFoundError(
                    "Embedding file not found. Generate embeddings first."
    ) 

        self.facts_file = "facts.json"

        if os.path.exists(self.facts_file):
            with open(self.facts_file, "r")as file:
                self.facts = json.load(file)
        else:
            self.facts = {

    }
            
        self.memory_file = "memory.json" 

        if os.path.exists(self.memory_file):
            with open(self.memory_file,"r")as file:
                self.memory = json.load(file)

        else:
            self.memory = []



    def run(self, query):

        # TODO: Replace rule-based fact extraction with automatic fact extraction using an LLM
        if query.lower().startswith("remember"):
            fact = query.replace("remember", "").strip()
            if "=" not in fact:
                return "Use format: Remember the key = value"
            key, value = fact.split("=")
            self.facts[key.strip()] = value.strip()


        # Save persistent user facts.
        with open(self.facts_file, "w")as file:
            json.dump(self.facts, file, indent=4)


        self.memory.append({
            "role": "user",
            "content": query
        }    
    )
        facts_text = ""

        for key, value in self.facts.items():
            facts_text += f"{key}:{value}\n"
        

        memory_text = ''

        for msg in self.memory[-6:]:

            memory_text += f"{msg['role']}: {msg['content']}\n" 


        query_embd = self.rag.query_embd(query)

        # cosine similarity between books embedding and query embedding 
        rag_results = self.rag.similarity(
            query_embd,
            self.all_embd
        )

        # Build the context that will sent to llm
        context = self.rag.build_context(rag_results)


        # Search the newest news by using tavily
        results = search_tool(query)

        
        prompt = self.llm.summarize(query, results, memory_text, facts_text,context)


        answer = self.llm.generate(prompt)
        

        self.memory.append(
            {
            "role": "assistant",
            "content": answer
        }
        )


        # Save Fact Memory from user's
        with open(self.memory_file, "w")as file:

            json.dump(self.memory, file , indent=4)

        return answer

agent = ResearchAgent()
while True:
    query = input("Enter your qeury = ")

    if query == "exit":
        break 
    answer = agent.run(query)

    print(answer)
    print(len(answer.split()))



 

    

