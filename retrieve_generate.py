from embed_store import vectorstore
from langchain_google_genai import ChatGoogleGenerativeAI
# 1. Настраиваем LLM (например, DeepSeek-R1 или Qwen2.5)
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite", # быстрая и умная модель с бесплатным тарифом
    google_api_key=""
)

# 2. Создаем "поисковик" top-3
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 3. Задаем вопрос
question = "О чем говорится в документе?" # Замените на свой вопрос

# 4. Ищем релевантные чанки
retrieved_docs = retriever.invoke(question)
context = "\n\n".join([doc.page_content for doc in retrieved_docs])

# 5. Формируем промпт для LLM
prompt = f"""Ты - личный ассистент по продаже/аренде квартиры в России. Ответь на вопрос, используя только следующий контекст:
{context}
Отвечай только на основе фактов, правдиво и ничего не выдумывая. Если ответа на вопрос нет - отвечай "Я не могу ответить
 на этот вопрос, т.к. в исходной документации не содержится информации по данному вопросу."
Вопрос: {question}
"""
answer = llm.invoke(prompt)
print("Ответ:", answer.content[0]['text'])