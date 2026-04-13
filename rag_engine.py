import os
import logging
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from huggingface_hub import hf_hub_download, list_repo_files
from llama_cpp import Llama

# Sozlamalarni yuklash
load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGEngine:
    def __init__(self):
        self.data_dir = os.getenv("DATA_DIR", "./data")
        self.db_dir = os.getenv("DB_DIR", "./chroma_db")
        self.repo_id = os.getenv("MODEL_REPO_ID", "Qwen/Qwen2.5-7B-Instruct-GGUF")
        self.embed_model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        self.threads = int(os.getenv("THREADS", 4))
        
        self.embeddings = HuggingFaceEmbeddings(model_name=self.embed_model_name)
        self.vector_db = None
        self.llm = None

    def initialize_db(self):
        """PDF larni o'qib, DB ni ishga tushiradi."""
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
            logger.warning(f"{self.data_dir} papkasi yaratildi. Ichiga PDF joylang.")
            return False

        # Agar baza allaqachon mavjud bo'lsa, yuklab olamiz
        if os.path.exists(self.db_dir) and os.listdir(self.db_dir):
            logger.info("Mavjud Chroma DB yuklanmoqda...")
            self.vector_db = Chroma(persist_directory=self.db_dir, embedding_function=self.embeddings)
            return True

        logger.info("Yangi ma'lumotlar o'qilmoqda...")
        loader = PyPDFDirectoryLoader(self.data_dir)
        documents = loader.load()
        
        if not documents:
            logger.error("Hujjatlar topilmadi!")
            return False

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = text_splitter.split_documents(documents)
        
        self.vector_db = Chroma.from_documents(
            documents=chunks, 
            embedding=self.embeddings, 
            persist_directory=self.db_dir
        )
        self.vector_db.persist()
        logger.info("Vektor baza muvaffaqiyatli yaratildi.")
        return True

    def initialize_llm(self):
        """Qwen modelini yuklaydi."""
        logger.info("Model fayllari tekshirilmoqda...")
        barcha_fayllar = list_repo_files(self.repo_id)
        kerakli_fayllar = [f for f in barcha_fayllar if "q4_k_m" in f.lower() and f.endswith(".gguf")]
        kerakli_fayllar.sort()

        if not kerakli_fayllar:
            raise ValueError("Model fayllari topilmadi!")

        yuklangan_yollar = []
        for fayl in kerakli_fayllar:
            path = hf_hub_download(repo_id=self.repo_id, filename=fayl)
            yuklangan_yollar.append(path)

        asosiy_model = yuklangan_yollar[0]
        logger.info(f"LLM ishga tushirilmoqda... Threadlar soni: {self.threads}")
        self.llm = Llama(
            model_path=asosiy_model,
            n_ctx=2048,
            n_threads=self.threads,
            verbose=False
        )

    def ask(self, query: str) -> str:
        """Savolga javob beradi."""
        if not self.vector_db or not self.llm:
            return "Tizim to'liq ishga tushmagan."

        docs = self.vector_db.similarity_search(query, k=3)
        if not docs:
            return "Bazada savolingizga doir ma'lumot topilmadi."

        kontekst = "\n\n".join([doc.page_content for doc in docs])
        
        prompt = f"""<|im_start|>system
Siz kompaniyaning yordamchi sun'iy intellektisiz. Faqat berilgan matnga asoslanib qisqa va aniq javob bering. Matnda yo'q narsani o'ylab topmang.<|im_end|>
<|im_start|>user
Matn: {kontekst}
Savol: {query}<|im_end|>
<|im_start|>assistant
"""
        output = self.llm(
            prompt,
            max_tokens=250,
            temperature=0.1,
            stop=["<|im_end|>"]
        )
        return output['choices'][0]['text'].strip()