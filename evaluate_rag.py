import os
import json
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from retrieve_generate import hybrid_retriever, answer_question

load_dotenv()
google_api_key = os.getenv("GOOGLE_API_KEY")

# LLM для роли судьи (Evaluation Judge)
judge_llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=google_api_key,
    temperature=0.0
)

# Набор тестовых кейсов (Вопрос + Эталонный ответ / ключи)
# Вы можете дополнить этот список вопросами по вашей документации в папке dataset
TEST_DATASET = [
    {
        "question": "Что сказано в документации по поводу приемки-передачи помещения?",
        "expected_keywords": ["акт", "приемка", "передача", "помещение"]
    },
    {
        "question": "Каковы сроки и условия оплаты по договору?",
        "expected_keywords": ["оплата", "срок", "рублей"]
    }
]


def evaluate_retrieval(question: str, retrieved_docs) -> dict:
    """Метрика 1: Context Relevance (Релевантность найденного контекста)."""
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])
    if not context.strip():
        return {"score": 0.0, "reason": "Контекст не найден"}

    prompt = f"""Оцени по шкале от 0.0 до 1.0, насколько следующий контекст релевантен для ответа на вопрос.
Вопрос: {question}
Контекст: {context}

Верни строго JSON в формате: {{"score": <float>, "reason": "<краткое обоснование>"}}
"""
    try:
        res = judge_llm.invoke(prompt)
        text = res.content.replace("```json", "").replace("```", "").strip()
        return json.loads(text)
    except Exception as e:
        return {"score": 0.5, "reason": f"Ошибка оценки: {str(e)}"}


def evaluate_faithfulness(question: str, context: str, answer: str) -> dict:
    """Метрика 2: Faithfulness (Отсутствие галлюцинаций / опора только на контекст)."""
    prompt = f"""Оцени по шкале от 0.0 до 1.0, опирается ли ответ ИСКЛЮЧИТЕЛЬНО на предоставленный контекст, без выдумок и галлюцинаций.
Вопрос: {question}
Контекст: {context}
Ответ: {answer}

Верни строго JSON в формате: {{"score": <float>, "reason": "<краткое обоснование>"}}
"""
    try:
        res = judge_llm.invoke(prompt)
        text = res.content.replace("```json", "").replace("```", "").strip()
        return json.loads(text)
    except Exception as e:
        return {"score": 0.5, "reason": f"Ошибка оценки: {str(e)}"}


def evaluate_answer_relevance(question: str, answer: str) -> dict:
    """Метрика 3: Answer Relevance (Релевантность ответа поставленному вопросу)."""
    prompt = f"""Оцени по шкале от 0.0 до 1.0, насколько полно и точно ответ решает заданный вопрос.
Вопрос: {question}
Ответ: {answer}

Верни строго JSON в формате: {{"score": <float>, "reason": "<краткое обоснование>"}}
"""
    try:
        res = judge_llm.invoke(prompt)
        text = res.content.replace("```json", "").replace("```", "").strip()
        return json.loads(text)
    except Exception as e:
        return {"score": 0.5, "reason": f"Ошибка оценки: {str(e)}"}


def run_evaluation():
    print("=" * 60)
    print("ЗАПУСК ОЦЕНКИ КАЧЕСТВА RAG-АССИСТЕНТА (EVALUATION)")
    print("=" * 60)

    if not google_api_key:
        print("Ошибка: GOOGLE_API_KEY не найден в переменных окружения.")
        return

    total_tests = len(TEST_DATASET)
    if total_tests == 0:
        print("Тестовый датасет пуст. Добавьте примеры в TEST_DATASET.")
        return

    scores_retrieval = []
    scores_faithfulness = []
    scores_relevance = []

    for idx, test in enumerate(TEST_DATASET, 1):
        q = test["question"]
        print(f"\n[Тест {idx}/{total_tests}] Вопрос: {q}")

        # 1. Поиск документов
        retrieved_docs = hybrid_retriever.invoke(q)
        context = "\n\n".join([doc.page_content for doc in retrieved_docs])

        # 2. Генерация ответа
        ans = answer_question(q)
        print(f"Ответ LLM: {ans[:200]}...")

        # 3. Оценка метрик
        ret_eval = evaluate_retrieval(q, retrieved_docs)
        faith_eval = evaluate_faithfulness(q, context, ans)
        rel_eval = evaluate_answer_relevance(q, ans)

        print(f"  - Context Relevance: {ret_eval.get('score')} ({ret_eval.get('reason')})")
        print(f"  - Faithfulness:      {faith_eval.get('score')} ({faith_eval.get('reason')})")
        print(f"  - Answer Relevance:  {rel_eval.get('score')} ({rel_eval.get('reason')})")

        scores_retrieval.append(ret_eval.get("score", 0))
        scores_faithfulness.append(faith_eval.get("score", 0))
        scores_relevance.append(rel_eval.get("score", 0))

    print("\n" + "=" * 60)
    print("ИТОГОВЫЕ СРЕДНИЕ МЕТРИКИ КАЧЕСТВА:")
    print(f"  * Средняя релевантность поиска (Context Relevance): {sum(scores_retrieval)/total_tests:.2f}")
    print(f"  * Средняя достоверность (Faithfulness):            {sum(scores_faithfulness)/total_tests:.2f}")
    print(f"  * Средняя релевантность ответа (Answer Relevance):   {sum(scores_relevance)/total_tests:.2f}")
    print("=" * 60)


if __name__ == "__main__":
    run_evaluation()
