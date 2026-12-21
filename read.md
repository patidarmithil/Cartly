**# Overall Project Plan: AI-Powered Shopping Assistant**



**## 1. Project objective**



**Build a conversational shopping assistant that helps users search, compare, and discover products from a large Amazon product dataset using natural language.**



**Users should be able to chat naturally, refine their requirements, ask follow-up questions, and receive personalized product recommendations.**



**Example:**



**> "Find me black running shoes under ₹3,000."**



**> "Show me something better for daily running."**



**> "Which of these has the best rating?"**



**The assistant should remember the conversation and understand follow-up queries without requiring the user to repeat their requirements.**



**## 2. Overall architecture**



**1\\. React Chat Interface**



**User messages, product cards, conversation history**



**2\\. FastAPI Backend**



**Authentication, chat management, routing and API**



**3\\. Laya — Decision Model**



**Intent classification, structured decisions and routing**



**4\\. Product Retrieval and Recommendation**



**SQL filters + embeddings + vector search + ranking**



**5\\. Qwen3-1.7B — Language Model**



**Conversation, reasoning, product comparison and explanations**



**6\\. Stream the Response to the User**



**The models have different responsibilities:**



**| Component             | Responsibility                                                                             |**

**| --------------------- | ------------------------------------------------------------------------------------------ |**

**| Laya                  | Quickly classifies user intent and helps select the appropriate action                     |**

**| Qwen3-1.7B            | Understands conversational context, handles complex questions and explains recommendations |**

**| Embedding model       | Converts product information and user queries into vectors                                 |**

**| PostgreSQL            | Stores products, user preferences and chat history                                         |**

**| FAISS or pgvector     | Finds semantically similar products                                                        |**

**| Recommendation engine | Ranks products using relevance, price, ratings and user preferences                        |**



**Important: Laya is not a replacement for Qwen, and neither model replaces the actual search and recommendation engine.**



**## 3. Models we plan to use**



**\[Qwen IA - Suite de modelos de lenguaje de Alibaba Cloud](https://images.openai.com/static-rsc-4/wDD9nK6dE97GsQ5vEzRgKYoxUuxEtIY-N12SfyVm4syJFQV4zhNtaHPPwnYKpzJJMrWcA\_zCmUVkSYiz21ZlAOspMgo0BNypfB9mjPG5sgkcBkIJ4e74-3-Nw3b9r9X8Z7lnKRFC3orEXKdA\_8TjL4dYbsfomT7PiBz26UH2dHc?purpose=inline)**



**Qwen3-1.7B**



**Primary LLM**



**- Open-weight language model.**

**- Use a 4-bit quantized version to reduce memory requirements.**

**- Run locally using a compatible inference runtime such as `llama.cpp`.**

**- Generate short, useful conversational responses.**

**- Fine-tune later with LoRA only if testing shows it is necessary.**



**Model: \[Hugging Face repository](https://huggingface.co/Qwen/Qwen3-1.7B)**



**\[Laya Decision Engine for Microsoft Azure | Microsoft Marketplace](https://images.openai.com/static-rsc-4/bVb\_4F6s57N7feeg5Acgy\_9NRJQg\_xQ9HlDmzRbHYWQ01b32RM4gIEyix6BJo1zo3WiSpZq-rM56AxcAuE5DIuRr8LMsaB34AAUMsr6ewudF6eU5oMWS82aHoYWVsR2PLfXVcGxGpj-TRKJmG1DLDwev4VhECPMgDD-b5LDgDs4?purpose=inline)**



**Laya**



**Decision model**



**- Classifies queries into search, filtering, sorting, product questions and general chat.**

**- Produces structured decisions rather than lengthy natural-language responses.**

**- Can optionally be tested for product suitability scoring.**

**- Must be benchmarked on our actual queries before relying on it.**



**Model: \[Hugging Face repository](https://huggingface.co/Infin8-AI/laya)**



**We will use Hugging Face primarily to obtain the model weights. We will not depend on Jev's hosted service or Hugging Face's paid inference API for the core application.**



**## 4. Product data pipeline**



**The Amazon dataset is the foundation of the shopping assistant.**



**Amazon Product Dataset**



**Data Cleaning and EDA**



**Feature Engineering and Metadata Extraction**



**Generate Product Embeddings**



**Store Products and Vectors**



**Search, Retrieve and Rank Relevant Products**



**The search system will combine:**



**- Exact filtering: category, brand, price and other structured attributes.**

**- Semantic search: finds products relevant to the meaning of a query.**

**- Recommendation ranking: combines relevance, ratings, price, popularity and user preferences.**



**We will retrieve a manageable set of candidates first, then rank them. We will not run an LLM over the entire dataset.**



**## 5. Deployment strategy: Oracle + Hugging Face**



**Hugging Face**



**Store and download Qwen, Laya and the embedding model. Model downloads happen during setup, not for every user request.**



**Oracle Cloud Infrastructure**



**Host the application and run local inference on an Ampere A1 ARM VM, targeting the Always Free allocation.**



**Local model communication**



**FastAPI calls the locally running models and retrieval services. User requests do not need to go through Hugging Face inference APIs.**



**Our initial target is 2 OCPU and 12 GB RAM, subject to actual Oracle account eligibility and availability.**



**The intention is to keep inference costs at ₹0 within the Always Free allocation. This is not a guarantee of unlimited capacity or permanent availability. We must verify the current account's eligible resources, storage, networking and billing before deployment.**



**## 6. Expected performance**



**Our initial estimates are planning targets, not verified measurements on the actual VM.**



**| Metric                        | Initial planning estimate                      |**

**| ----------------------------- | ---------------------------------------------- |**

**| Qwen generation speed         | Approximately 8–15 tokens/sec                  |**

**| Time to first token           | Approximately 1–3 seconds in a favorable setup |**

**| Short streamed response       | Approximately 5–15 seconds overall             |**

**| Initial capacity target       | 500–1,500 chat requests/day                    |**

**| Optimized capacity hypothesis | 2,000–4,000 requests/day                       |**



**Actual performance depends on CPU availability, model runtime, input context, output length, concurrency and retrieval overhead.**



**We will benchmark one, two and four concurrent requests before making any capacity claims. We will also avoid sending every message to Qwen: actions such as sorting products or showing more results can be handled directly by the backend.**



**## 7. Conversation and API workflow**



**Example:**



**Find running shoes under ₹3,000.**



**Laya**



**Identifies a product search with a budget constraint.**



**Search engine**



**Filters products by category and price, retrieves relevant candidates and ranks them.**



**Qwen**



**Explains the most relevant options in natural language.**



**Show me only Nike, and sort them by rating.**



**Backend**



**Retains the previous search context, applies the Nike filter and sorts the results. Qwen may not be needed for this action.**



**Conversation history will be stored against a conversation ID. Relevant messages, previous product results and user constraints will be passed into later turns so that follow-up questions work naturally.**



**## 8. Implementation roadmap**



**1. Phase 1 — Infrastructure and benchmarks**



&#x20;  **Provision the eligible Oracle VM, download Qwen3-1.7B, run quantized inference and measure latency, RAM and tokens/sec.**

**2. Phase 2 — Add Laya**



&#x20;  **Run Laya locally and evaluate its intent classification, routing accuracy and resource consumption alongside Qwen.**

**3. Phase 3 — Chat API**



&#x20;  **Build FastAPI endpoints, streaming responses, conversation IDs, history storage and a basic React chat interface.**

**4. Phase 4 — Product dataset**



&#x20;  **Clean the Amazon data, extract features, generate embeddings and implement structured and semantic search.**

**5. Phase 5 — Recommendation engine**



&#x20;  **Combine retrieval, filters, product scoring, ranking and conversational follow-up actions.**

**6. Phase 6 — Evaluation and optimization**



&#x20;  **Test latency, concurrent users, daily throughput, intent accuracy and recommendation quality. Optimize prompts and caching.**

**7. Phase 7 — Fine-tuning, if required**



&#x20;  **Build domain-specific examples and use LoRA fine-tuning only if the base model plus retrieval does not meet our evaluation targets.**



**## Final technology stack**



**| Layer               | Planned technology                        |**

**| ------------------- | ----------------------------------------- |**

**| Frontend            | React                                     |**

**| Backend             | Python + FastAPI                          |**

**| Decision model      | Laya                                      |**

**| Language model      | Qwen3-1.7B, 4-bit quantized               |**

**| Inference runtime   | `llama.cpp` or compatible runtime         |**

**| Embeddings          | Lightweight sentence-transformer model    |**

**| Database            | PostgreSQL                                |**

**| Vector search       | pgvector or FAISS                         |**

**| Model repository    | Hugging Face                              |**

**| Hosting             | Oracle Always Free Ampere A1, if eligible |**

**| Conversation memory | PostgreSQL                                |**

**| Fine-tuning         | LoRA, later if needed                     |**



**The core principle: use Laya for fast decisions, Qwen for language and conversation, and a dedicated retrieval/ranking system for product discovery. Keep inference self-hosted to avoid per-request model API charges, and validate the actual server's capacity before promising a number of daily users or requests.\&#x20;**

